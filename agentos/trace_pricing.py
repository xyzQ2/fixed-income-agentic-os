"""Official daily FINRA TRACE corporate bond pricing & bond detail via SandBase API.

Features:
- Permanent disk caching under `data/snapshots/sandbase_trace/` (zero redundant API calls).
- Hard daily quota guard (`max_daily_calls=85`, well below the 100/day free tier).
- Filters non-trade placeholder rows (`price <= 1.0` or malformed yields).
- Interpolates exact matched-maturity UST yields from `ust_curve_daily` to compute daily
  realized G-spreads (`g_spread_bp`) on every valid TRACE trading day.
- Provides two real-data empirical engines:
    1. `trace_tmt_refi_event_study(store)`: Daily FINRA TRACE `-20d / +20d / +60d` cash-bond
       price, ex-HYG return, and G-spread event study around SEC 8-K Item 2.03 TMT refinancings.
    2. `trace_single_name_curve_backtest(store)`: Daily FINRA TRACE realized G-spread slope,
       volatility, and CS01-neutral curve-trade P&L backtest across performing HY/IG curve pairs.
"""
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from . import credit_desk as CD

SANDBASE_HIST_URL = "https://api.sandbase.ai/v1/api/finra/bond-price-history"
SANDBASE_DETAIL_URL = "https://api.sandbase.ai/v1/api/finra/bond-detail"
SNAP_DIR = Path(__file__).resolve().parent.parent / "data" / "snapshots" / "sandbase_trace"

SCHEMA = """
CREATE TABLE IF NOT EXISTS trace_bond_hist(
    cusip TEXT,
    trade_date TEXT,
    symbol TEXT,
    price REAL,
    yield_pct REAL,
    ust_yield_pct REAL,
    g_spread_bp REAL,
    product_type TEXT,
    source TEXT,
    PRIMARY KEY(cusip, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_trace_hist_cusip_dt ON trace_bond_hist(cusip, trade_date);
CREATE TABLE IF NOT EXISTS trace_bond_detail(
    cusip TEXT PRIMARY KEY,
    symbol TEXT,
    issuer TEXT,
    coupon REAL,
    maturity TEXT,
    security_type TEXT,
    sub_product TEXT,
    callable INTEGER,
    rating_sp TEXT,
    rating_moodys TEXT,
    raw_json TEXT,
    fetched_at TEXT
);
"""

UST_TENOR_YEARS = {
    "y1m": 1 / 12, "y3m": 0.25, "y6m": 0.5, "y1": 1.0, "y2": 2.0,
    "y3": 3.0, "y5": 5.0, "y7": 7.0, "y10": 10.0, "y20": 20.0, "y30": 30.0,
}


def ensure_schema(store):
    store.executescript(SCHEMA)


def _api_key():
    key = os.environ.get("SANDBASE_API_KEY", "").strip()
    if not key:
        env_p = Path(__file__).resolve().parent.parent / ".env"
        if env_p.exists():
            for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().startswith("SANDBASE_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    return key


def _quota_file():
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    return SNAP_DIR / f"_quota_{time.strftime('%Y-%m-%d')}.json"


def _quota_used():
    qf = _quota_file()
    if not qf.exists():
        return 0
    try:
        return int(json.loads(qf.read_text()).get("calls", 0))
    except Exception:
        return 0


def _bump_quota():
    qf = _quota_file()
    used = _quota_used() + 1
    qf.write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "calls": used, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    return used


def _sandbase_post(url, payload, max_daily_calls=85, timeout=35):
    key = _api_key()
    if not key:
        raise RuntimeError("SANDBASE_API_KEY not set in environment or .env")
    used = _quota_used()
    if used >= max_daily_calls:
        raise RuntimeError(f"SandBase daily quota safety cap reached ({used}/{max_daily_calls})")
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    _bump_quota()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_bond_history_cached(cusip, start_date="2021-01-01", end_date="2026-12-31",
                              offline=False, max_daily_calls=85):
    """Fetch official daily FINRA TRACE history for a 9-char CUSIP, permanently disk-cached."""
    cusip = str(cusip).strip().upper()
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = SNAP_DIR / f"hist_{cusip}.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8")), True
    if offline:
        return None, False
    try:
        raw = _sandbase_post(
            SANDBASE_HIST_URL,
            {"cusip_or_symbol": cusip, "start_date": start_date, "end_date": end_date},
            max_daily_calls=max_daily_calls,
        )
        cache_p.write_text(json.dumps(raw), encoding="utf-8")
        return raw, False
    except urllib.error.HTTPError as e:
        err_doc = {"error": f"HTTP {e.code}", "cusip": cusip, "outputs": [{"data": {"points": []}}]}
        if e.code in (400, 404, 422):
            cache_p.write_text(json.dumps(err_doc), encoding="utf-8")
        return err_doc, False
    except Exception as e:
        return {"error": str(e), "cusip": cusip, "outputs": [{"data": {"points": []}}]}, False


def fetch_bond_detail_cached(cusip, offline=False, max_daily_calls=85):
    """Fetch FINRA Bond Detail (coupon, maturity, security type, callability, ratings), disk-cached."""
    cusip = str(cusip).strip().upper()
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = SNAP_DIR / f"detail_{cusip}.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8")), True
    if offline:
        return None, False
    try:
        raw = _sandbase_post(SANDBASE_DETAIL_URL, {"cusip_or_symbol": cusip}, max_daily_calls=max_daily_calls)
        cache_p.write_text(json.dumps(raw), encoding="utf-8")
        return raw, False
    except urllib.error.HTTPError as e:
        err_doc = {"error": f"HTTP {e.code}", "cusip": cusip}
        if e.code in (400, 404, 422):
            cache_p.write_text(json.dumps(err_doc), encoding="utf-8")
        return err_doc, False
    except Exception as e:
        return {"error": str(e), "cusip": cusip}, False


FRED_UST_TENORS = {
    "DGS1MO": 1 / 12, "DGS3MO": 0.25, "DGS6MO": 0.5, "DGS1": 1.0, "DGS2": 2.0,
    "DGS3": 3.0, "DGS5": 5.0, "DGS7": 7.0, "DGS10": 10.0, "DGS20": 20.0, "DGS30": 30.0,
}


def _load_ust_curve_map(store):
    """Return {date: [(tenor_yr, rate_pct), ...]} combining FRED DGS* (1962-2026) and ust_curve_daily."""
    by_dt = {}
    if store.has_table("series"):
        sids = tuple(FRED_UST_TENORS.keys())
        ph = ",".join("?" for _ in sids)
        for r in store.q(f"SELECT date, sid, value FROM series WHERE sid IN ({ph}) AND date >= '2020-01-01'", sids):
            v = r.get("value")
            if v is not None and np.isfinite(float(v)):
                by_dt.setdefault(r["date"], {})[FRED_UST_TENORS[r["sid"]]] = float(v)
    if store.has_table("ust_curve_daily"):
        for r in store.q("SELECT date, tenor_yr, rate FROM ust_curve_daily WHERE date >= '2020-01-01'"):
            if r.get("tenor_yr") is not None and r.get("rate") is not None:
                by_dt.setdefault(r["date"], {})[float(r["tenor_yr"])] = float(r["rate"])
    return {dt: sorted(tmap.items()) for dt, tmap in by_dt.items() if tmap}


def _interp_ust(ust_map, sorted_dates, dt_str, ttm_years):
    if not ust_map or ttm_years is None or ttm_years <= 0:
        return None
    pts = ust_map.get(dt_str)
    if pts is None and sorted_dates:
        idx = int(np.searchsorted(sorted_dates, dt_str, side="right")) - 1
        if 0 <= idx < len(sorted_dates):
            pts = ust_map[sorted_dates[idx]]
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return float(np.interp(float(ttm_years), xs, ys))


def _maturity_map(store):
    """Lookup best-known maturity date per CUSIP from trace_bond_detail, nport_hold, and etf_hold."""
    mat = {}
    if store.has_table("nport_hold"):
        for r in store.q("SELECT cusip, max(maturity) m FROM nport_hold WHERE maturity IS NOT NULL AND maturity != '' GROUP BY cusip"):
            if r["cusip"] and r["m"]:
                mat[r["cusip"].strip().upper()] = str(r["m"])[:10]
    if store.has_table("etf_hold"):
        for r in store.q("SELECT cusip, max(maturity) m FROM etf_hold WHERE maturity IS NOT NULL AND maturity != '' GROUP BY cusip"):
            if r["cusip"] and r["m"]:
                mat.setdefault(r["cusip"].strip().upper(), str(r["m"])[:10])
    if store.has_table("trace_bond_detail"):
        for r in store.q("SELECT cusip, maturity FROM trace_bond_detail WHERE maturity IS NOT NULL AND maturity != ''"):
            mat[r["cusip"].strip().upper()] = str(r["maturity"])[:10]
    return mat


def _coupon_map(store):
    """Lookup exact contractual coupon rate (% of par) per CUSIP from nport_hold, etf_hold, and trace_bond_detail."""
    cpn = {}
    if store.has_table("nport_hold"):
        for r in store.q("SELECT cusip, max(coupon) c FROM nport_hold WHERE coupon IS NOT NULL AND coupon > 0 AND coupon < 30 GROUP BY cusip"):
            if r["cusip"] and r["c"] is not None:
                cpn[r["cusip"].strip().upper()] = float(r["c"])
    if store.has_table("etf_hold"):
        for r in store.q("SELECT cusip, max(coupon) c FROM etf_hold WHERE coupon IS NOT NULL AND coupon > 0 AND coupon < 30 GROUP BY cusip"):
            if r["cusip"] and r["c"] is not None:
                cpn.setdefault(r["cusip"].strip().upper(), float(r["c"]))
    if store.has_table("trace_bond_detail"):
        for r in store.q("SELECT cusip, coupon FROM trace_bond_detail WHERE coupon IS NOT NULL AND coupon > 0 AND coupon < 30"):
            cpn[r["cusip"].strip().upper()] = float(r["coupon"])
    return cpn


def _funding_series(store):
    """Return strictly lagged PIT daily overnight funding rate (% per annum: SOFR fallback DFF)."""
    if not store.has_table("series"):
        return pd.Series(dtype=float)
    sofr_r = store.q("SELECT date, value FROM series WHERE sid='SOFR' AND date >= '2020-01-01' ORDER BY date")
    dff_r = store.q("SELECT date, value FROM series WHERE sid='DFF' AND date >= '2020-01-01' ORDER BY date")
    s_sofr = pd.Series({r["date"]: float(r["value"]) for r in sofr_r}, dtype=float) if sofr_r else pd.Series(dtype=float)
    s_dff = pd.Series({r["date"]: float(r["value"]) for r in dff_r}, dtype=float) if dff_r else pd.Series(dtype=float)
    comb = s_sofr.combine_first(s_dff).sort_index()
    if comb.empty:
        return comb
    comb.index = pd.to_datetime(comb.index)
    # Shift 1 observation so funding on date t uses strictly prior-day rate
    return comb.shift(1).ffill()


def _bond_excess_returns(j, px_col, yld_col, cpn_pct, fund_s, fallback_yld=6.0):
    """Compute exact funded excess total return per print interval on real TRACE closes:
      r_excess = (P_t / P_{t-1} - 1) + (coupon_pct / P_{t-1}) * (dt_days / 365) - (sofr_{t-1}/100) * (dt_days / 365)
    Uses actual contractual coupon (avoiding YTM pull-to-par double-counting) and deducts lagged SOFR/DFF funding.
    """
    dts = pd.to_datetime(j.index)
    dt_days = pd.Series(dts, index=j.index).diff().dt.days.clip(lower=1, upper=45)
    p_prev = j[px_col].shift(1)
    px_ret = j[px_col] / p_prev - 1.0
    if cpn_pct is not None and cpn_pct > 0:
        # Exact current yield: $coupon per $100 par divided by prior clean price
        cpn_carry = (float(cpn_pct) / p_prev) * (dt_days / 365.0)
    else:
        # Fallback only if contractual coupon unavailable (unit tests): use conservative par-equivalent coupon
        y_prev = j[yld_col].shift(1).fillna(fallback_yld).clip(lower=0.0, upper=12.0)
        cpn_carry = (y_prev / 100.0) * (dt_days / 365.0)
    if fund_s is not None and not fund_s.empty:
        idx_f = fund_s.index.searchsorted(dts, side="right") - 1
        rates = np.where(idx_f >= 0, fund_s.values[np.clip(idx_f, 0, len(fund_s) - 1)], 0.0)
        r_fund = pd.Series(rates, index=j.index) / 100.0 * (dt_days / 365.0)
    else:
        r_fund = 0.0
    return px_ret + cpn_carry - r_fund


def _parse_detail_row(cusip, raw):
    data = (raw.get("outputs") or [{}])[0].get("data") if isinstance(raw, dict) else None
    if not isinstance(data, dict) or not data:
        return None
    # Handle nested or flat SandBase FINRA bond-detail payloads gracefully
    b = data.get("bond") if isinstance(data.get("bond"), dict) else data
    sym = b.get("symbol") or data.get("symbol")
    iss = b.get("issuer_name") or b.get("issuer") or b.get("company_name") or b.get("description")
    cpn = b.get("coupon_rate") or b.get("coupon")
    try:
        cpn = float(cpn) if cpn is not None else None
    except Exception:
        cpn = None
    mat = b.get("maturity_date") or b.get("maturity")
    if mat:
        mat = str(mat)[:10]
    sec_type = b.get("security_type") or b.get("bond_type") or b.get("debt_type") or b.get("seniority") or b.get("product_type")
    sub_prod = b.get("product_sub_type") or b.get("sub_product_type") or b.get("sub_product") or b.get("asset_class")
    call_raw = b.get("callable") if "callable" in b else b.get("is_callable")
    callable_i = None if call_raw is None else (1 if str(call_raw).lower() in ("true", "1", "y", "yes") else 0)
    r_sp = b.get("sp_rating") or b.get("standard_and_poors_rating") or (b.get("ratings") or {}).get("sp")
    r_md = b.get("moodys_rating") or (b.get("ratings") or {}).get("moodys")
    return (
        cusip, sym, iss, cpn, mat,
        str(sec_type) if sec_type is not None else None,
        str(sub_prod) if sub_prod is not None else None,
        callable_i,
        str(r_sp) if r_sp is not None else None,
        str(r_md) if r_md is not None else None,
        json.dumps(data)[:4000],
        time.strftime("%Y-%m-%dT%H:%M:%S"),
    )


def ingest_cusips(store, cusips, detail_cusips=(), start_date="2021-01-01", end_date="2026-12-31",
                  offline=False, max_daily_calls=85):
    """Ingest daily FINRA TRACE prices & yields (+ optional bond detail) into SQLite with full caching."""
    ensure_schema(store)
    det_rows = []
    api_calls_made = 0
    cache_hits = 0

    for c in detail_cusips:
        c = str(c).strip().upper()
        raw, hit = fetch_bond_detail_cached(c, offline=offline, max_daily_calls=max_daily_calls)
        if hit:
            cache_hits += 1
        elif raw is not None:
            api_calls_made += 1
        if raw and "error" not in raw:
            row = _parse_detail_row(c, raw)
            if row:
                det_rows.append(row)
    if det_rows:
        store.x("INSERT OR REPLACE INTO trace_bond_detail VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", det_rows, many=True)

    ust_map = _load_ust_curve_map(store)
    sorted_ust_dates = sorted(ust_map.keys())
    mat_map = _maturity_map(store)

    hist_rows = []
    loaded_cusips = 0
    empty_cusips = 0
    for c in cusips:
        c = str(c).strip().upper()
        raw, hit = fetch_bond_history_cached(
            c, start_date=start_date, end_date=end_date, offline=offline, max_daily_calls=max_daily_calls,
        )
        if hit:
            cache_hits += 1
        elif raw is not None:
            api_calls_made += 1
        if not raw:
            continue
        data = (raw.get("outputs") or [{}])[0].get("data") or {}
        pts = data.get("points") or []
        sym = data.get("symbol")
        src = data.get("source") or "sandbase_finra_trace"
        mat_s = mat_map.get(c)
        mat_dt = pd.Timestamp(mat_s) if mat_s else None

        valid_for_c = 0
        for p in pts:
            td = p.get("trade_date")
            px = p.get("price")
            if not td or px is None:
                continue
            try:
                px_f = float(px)
            except Exception:
                continue
            if not (1.0 < px_f < 250.0):
                continue
            yld = p.get("yield")
            yld_f = None
            if yld is not None:
                try:
                    yv = float(yld)
                    if 0.0 < yv < 60.0:
                        yld_f = yv
                except Exception:
                    yld_f = None
            ust_y = None
            gsp = None
            if yld_f is not None and mat_dt is not None:
                ttm = (mat_dt - pd.Timestamp(td)).days / 365.25
                if ttm > 0.15:
                    ust_y = _interp_ust(ust_map, sorted_ust_dates, td, ttm)
                    if ust_y is not None:
                        gsp = round((yld_f - ust_y) * 100.0, 2)
                        if not (-100.0 <= gsp <= 5000.0):
                            gsp = None
            hist_rows.append((c, td, sym, round(px_f, 4), round(yld_f, 4) if yld_f is not None else None,
                              round(ust_y, 4) if ust_y is not None else None, gsp, p.get("product_type"), src))
            valid_for_c += 1
        if valid_for_c > 0:
            loaded_cusips += 1
        else:
            empty_cusips += 1

    if hist_rows:
        store.x("INSERT OR REPLACE INTO trace_bond_hist VALUES(?,?,?,?,?,?,?,?,?)", hist_rows, many=True)

    return {
        "cusips_requested": len(cusips),
        "cusips_loaded": loaded_cusips,
        "cusips_empty": empty_cusips,
        "detail_rows_saved": len(det_rows),
        "trace_rows_saved": len(hist_rows),
        "api_calls_made": api_calls_made,
        "cache_hits": cache_hits,
        "quota_used_today": _quota_used(),
    }


def _nearest_obs(df_c, target_dt, lo_days, hi_days, pick="closest"):
    """Find a real TRACE observation within [target_dt + lo_days, target_dt + hi_days] calendar days."""
    d_lo = target_dt + pd.Timedelta(days=lo_days)
    d_hi = target_dt + pd.Timedelta(days=hi_days)
    sub = df_c.loc[(df_c.index >= d_lo) & (df_c.index <= d_hi)]
    if sub.empty:
        return None
    if pick == "last":
        return sub.iloc[-1]
    if pick == "first":
        return sub.iloc[0]
    idx = int(np.argmin(np.abs((sub.index - target_dt).days)))
    return sub.iloc[idx]


def trace_tmt_refi_event_study(store):
    """Daily official FINRA TRACE cash-bond event study around real SEC 8-K Item 2.03 TMT refinancings.

    Measures matched-CUSIP daily TRACE price changes (pts), % returns, HYG-excess returns, and
    G-spread changes (bp, negative = spread tightening) across pre-20d, post-20d, and post-60d
    windows around real refinancing filings, split strictly by PIT pre-filing LTM FCF (`filed <= dt`).
    """
    from . import fundamentals as FN

    if not store.has_table("trace_bond_hist") or not store.has_table("refi_events") or not store.has_table("issuer_ref"):
        return {"events_analyzed": 0, "by_cohort": {}, "statistical_tests": {}}

    rows = store.q(
        "SELECT i.cik, t.cusip, t.trade_date, t.price, t.yield_pct, t.g_spread_bp "
        "FROM trace_bond_hist t JOIN issuer_ref i ON substr(t.cusip,1,6)=i.cusip6 "
        "WHERE i.cik IS NOT NULL AND t.price > 1.0 ORDER BY t.cusip, t.trade_date"
    )
    if not rows:
        return {"events_analyzed": 0, "by_cohort": {}, "statistical_tests": {}}

    by_cik = {}
    all_cusips = set()
    all_dates = []
    for r in rows:
        all_cusips.add(r["cusip"])
        all_dates.append(r["trade_date"])
        by_cik.setdefault(int(r["cik"]), {}).setdefault(r["cusip"], []).append(
            (pd.Timestamp(r["trade_date"]), float(r["price"]), r["yield_pct"], r["g_spread_bp"])
        )
    panel = {}
    for cik, cmap in by_cik.items():
        panel[cik] = {}
        for c, recs in cmap.items():
            df = pd.DataFrame(recs, columns=["dt", "price", "yield_pct", "g_spread_bp"]).set_index("dt").sort_index()
            panel[cik][c] = df

    hyg_rows = store.q("SELECT date, adj_close FROM etf_price_hist WHERE fund='HYG' ORDER BY date")
    hyg = pd.Series({pd.Timestamp(x["date"]): float(x["adj_close"]) for x in hyg_rows}).sort_index() if hyg_rows else pd.Series(dtype=float)
    cpn_map = _coupon_map(store)

    def _hyg_ret(d0, d1):
        if hyg.empty or d0 < hyg.index[0] - pd.Timedelta(days=5) or d1 > hyg.index[-1] + pd.Timedelta(days=5):
            return None
        p0 = min(max(0, hyg.index.searchsorted(d0)), len(hyg) - 1)
        p1 = min(max(0, hyg.index.searchsorted(d1)), len(hyg) - 1)
        return float(hyg.iloc[p1] / hyg.iloc[p0] - 1.0) * 100.0 if hyg.iloc[p0] > 0 else None

    evs = store.q("SELECT cik, ticker, issuer, filed FROM refi_events WHERE kind='debt_issuance_refi' ORDER BY filed ASC")
    results = []
    last_by_cik = {}
    for e in evs:
        cik = int(e["cik"])
        if cik not in panel:
            continue
        dt = pd.Timestamp(e["filed"])
        if cik in last_by_cik and (dt - last_by_cik[cik]).days < 60:
            continue

        pre20_pts, post20_pts, post60_pts = [], [], []
        post20_ex_hyg, post60_ex_hyg = [], []
        pre20_gsp, post20_gsp, post60_gsp = [], [], []

        for c, df_c in panel[cik].items():
            # Strictly pre-filing / filing-day close [-10, 0]: zero post-filing bleed into pre-event anchor
            ev_obs = _nearest_obs(df_c, dt, -10, 0, pick="last")
            p20_obs = _nearest_obs(df_c, dt, 18, 42, pick="closest")
            if ev_obs is None or p20_obs is None:
                continue
            d_ev, p_ev = ev_obs.name, float(ev_obs["price"])
            d_20, p_20 = p20_obs.name, float(p20_obs["price"])
            if p_ev <= 20.0:
                continue
            cpn = cpn_map.get(c.strip().upper())
            # Bond total return (price + coupon accrual) vs dividend-reinvested HYG adj_close
            acc20 = (float(cpn) / p_ev) * ((d_20 - d_ev).days / 365.0) * 100.0 if cpn else 0.0
            post20_pts.append(p_20 - p_ev)
            hr20 = _hyg_ret(d_ev, d_20)
            if hr20 is not None:
                post20_ex_hyg.append((p_20 / p_ev - 1.0) * 100.0 + acc20 - hr20)
            if pd.notna(ev_obs["g_spread_bp"]) and pd.notna(p20_obs["g_spread_bp"]):
                post20_gsp.append(float(p20_obs["g_spread_bp"]) - float(ev_obs["g_spread_bp"]))

            m20_obs = _nearest_obs(df_c, dt, -42, -18, pick="closest")
            if m20_obs is not None and float(m20_obs["price"]) > 20.0:
                pre20_pts.append(p_ev - float(m20_obs["price"]))
                if pd.notna(ev_obs["g_spread_bp"]) and pd.notna(m20_obs["g_spread_bp"]):
                    pre20_gsp.append(float(ev_obs["g_spread_bp"]) - float(m20_obs["g_spread_bp"]))

            p60_obs = _nearest_obs(df_c, dt, 55, 105, pick="closest")
            if p60_obs is not None and float(p60_obs["price"]) > 20.0:
                d_60, p_60 = p60_obs.name, float(p60_obs["price"])
                acc60 = (float(cpn) / p_ev) * ((d_60 - d_ev).days / 365.0) * 100.0 if cpn else 0.0
                post60_pts.append(p_60 - p_ev)
                hr60 = _hyg_ret(d_ev, d_60)
                if hr60 is not None:
                    post60_ex_hyg.append((p_60 / p_ev - 1.0) * 100.0 + acc60 - hr60)
                if pd.notna(ev_obs["g_spread_bp"]) and pd.notna(p60_obs["g_spread_bp"]):
                    post60_gsp.append(float(p60_obs["g_spread_bp"]) - float(ev_obs["g_spread_bp"]))

        if not post20_pts:
            continue
        fn = FN.fundamentals_as_of(store, cik, as_of=e["filed"]) or {}
        fcf = fn.get("ltm_fcf_mm")
        lev = fn.get("net_leverage")
        if fcf is None:
            continue
        if fcf <= 0:
            cohort = "negative_fcf_tmt"
        elif lev is None:
            cohort = "unclassified_lev_tmt"
        elif lev >= 2.0:
            cohort = "positive_fcf_leveraged_tmt"
        else:
            cohort = "low_leverage_tmt"

        last_by_cik[cik] = dt
        results.append({
            "ticker": e["ticker"], "cik": cik, "filed": e["filed"], "cohort": cohort,
            "pit_fcf_mm": fcf, "pit_net_lev": lev,
            "pre_20d_pts": round(float(np.median(pre20_pts)), 2) if pre20_pts else None,
            "post_20d_pts": round(float(np.median(post20_pts)), 2),
            "post_60d_pts": round(float(np.median(post60_pts)), 2) if post60_pts else None,
            "post_20d_ex_hyg_pct": round(float(np.median(post20_ex_hyg)), 2) if post20_ex_hyg else None,
            "post_60d_ex_hyg_pct": round(float(np.median(post60_ex_hyg)), 2) if post60_ex_hyg else None,
            "pre_20d_gsp_chg_bp": round(float(np.median(pre20_gsp)), 1) if pre20_gsp else None,
            "post_20d_gsp_chg_bp": round(float(np.median(post20_gsp)), 1) if post20_gsp else None,
            "post_60d_gsp_chg_bp": round(float(np.median(post60_gsp)), 1) if post60_gsp else None,
        })

    by_cohort = {}
    for c in ("positive_fcf_leveraged_tmt", "negative_fcf_tmt", "low_leverage_tmt", "unclassified_lev_tmt"):
        sub = [x for x in results if x["cohort"] == c]
        if not sub:
            continue
        p60 = [x["post_60d_pts"] for x in sub if x["post_60d_pts"] is not None]
        ex60 = [x["post_60d_ex_hyg_pct"] for x in sub if x["post_60d_ex_hyg_pct"] is not None]
        g_pre = [x["pre_20d_gsp_chg_bp"] for x in sub if x["pre_20d_gsp_chg_bp"] is not None]
        g_20 = [x["post_20d_gsp_chg_bp"] for x in sub if x["post_20d_gsp_chg_bp"] is not None]
        g_60 = [x["post_60d_gsp_chg_bp"] for x in sub if x["post_60d_gsp_chg_bp"] is not None]
        by_cohort[c] = {
            "n_events": len(sub),
            "n_60d": len(p60),
            "mean_post_20d_pts": round(float(np.mean([x["post_20d_pts"] for x in sub])), 2),
            "mean_post_60d_pts": round(float(np.mean(p60)), 2) if p60 else None,
            "median_post_60d_pts": round(float(np.median(p60)), 2) if p60 else None,
            "mean_post_60d_ex_hyg_pct": round(float(np.mean(ex60)), 2) if ex60 else None,
            "median_post_60d_ex_hyg_pct": round(float(np.median(ex60)), 2) if ex60 else None,
            "mean_pre_20d_gsp_bp": round(float(np.mean(g_pre)), 1) if g_pre else None,
            "mean_post_20d_gsp_bp": round(float(np.mean(g_20)), 1) if g_20 else None,
            "mean_post_60d_gsp_bp": round(float(np.mean(g_60)), 1) if g_60 else None,
            "median_post_60d_gsp_bp": round(float(np.median(g_60)), 1) if g_60 else None,
            "pct_gsp_tightened_60d": round(float(np.mean([v < 0 for v in g_60])), 3) if g_60 else None,
        }

    pos_sub = [x for x in results if x["cohort"] == "positive_fcf_leveraged_tmt"]
    neg_sub = [x for x in results if x["cohort"] == "negative_fcf_tmt"]
    return {
        "source": "FINRA_TRACE_daily_closing_prices_and_yields",
        "trace_cusips_covered": len(all_cusips),
        "trace_date_span": f"{min(all_dates)} .. {max(all_dates)}" if all_dates else None,
        "events_analyzed": len(results),
        "by_cohort": by_cohort,
        "statistical_tests": {
            "pos_vs_neg_60d_pts": CD._two_sample_tests([x["post_60d_pts"] for x in pos_sub], [x["post_60d_pts"] for x in neg_sub]),
            "pos_vs_neg_60d_ex_hyg_pct": CD._two_sample_tests([x["post_60d_ex_hyg_pct"] for x in pos_sub], [x["post_60d_ex_hyg_pct"] for x in neg_sub]),
            "pos_vs_neg_60d_gsp_bp": CD._two_sample_tests([x["post_60d_gsp_chg_bp"] for x in pos_sub], [x["post_60d_gsp_chg_bp"] for x in neg_sub]),
        },
        "recent_events": results[-15:],
    }


def trace_single_name_curve_backtest(store, pairs, round_trip_tc_bp=40.0):
    """Real daily FINRA TRACE backtest of CS01-neutral corporate credit curve trades.

    Each pair dict specifies `{ticker, cls, segment, direction, front_cusip, back_cusip, cs01_ratio}`.
    Uses actual daily FINRA TRACE closing prices + coupon/yield carry (`yield_pct / 252`) on matched
    trading days (never synthetic interpolation) to measure realized G-spread curve behavior, daily
    total return, annualized Sharpe (net of entry/exit bid-ask hurdle), and max drawdown.
    """
    if not store.has_table("trace_bond_hist") or not pairs:
        return {"pairs_tested": 0, "results": []}

    cpn_map = _coupon_map(store)
    fund_s = _funding_series(store)
    out = []
    steep_daily = {}
    for p in pairs:
        fc, bc = p["front_cusip"].strip().upper(), p["back_cusip"].strip().upper()
        f_rows = store.q("SELECT trade_date, price, yield_pct, g_spread_bp FROM trace_bond_hist WHERE cusip=? AND price > 1.0 ORDER BY trade_date", (fc,))
        b_rows = store.q("SELECT trade_date, price, yield_pct, g_spread_bp FROM trace_bond_hist WHERE cusip=? AND price > 1.0 ORDER BY trade_date", (bc,))
        if len(f_rows) < 30 or len(b_rows) < 30:
            continue
        df_f = pd.DataFrame(f_rows).set_index("trade_date")
        df_b = pd.DataFrame(b_rows).set_index("trade_date")
        j = df_f.join(df_b, lsuffix="_f", rsuffix="_b", how="inner")
        if len(j) < 30:
            continue

        cs01 = float(p.get("cs01_ratio", 1.5))
        is_steep = "steepener" in str(p.get("direction", "")).lower()
        # Self-financing excess total return on each bond: price return + contractual coupon carry - lagged SOFR/DFF funding
        rf = _bond_excess_returns(j, "price_f", "yield_pct_f", cpn_map.get(fc), fund_s)
        rb = _bond_excess_returns(j, "price_b", "yield_pct_b", cpn_map.get(bc), fund_s)
        # CS01-neutral self-financing return per $1 of GROSS notional = (cs01 * rf - rb) / (1 + cs01) for steepener
        gross_denom = 1.0 + cs01
        raw_ret = ((cs01 * rf - rb) / gross_denom) if is_steep else ((rb - cs01 * rf) / gross_denom)
        raw_ret = raw_ret.dropna()
        # Deduct amortized round-trip cash bid-ask cost across actual elapsed calendar span (1x round-trip/yr)
        dts_r = pd.to_datetime(raw_ret.index)
        dt_days_r = pd.Series(dts_r, index=raw_ret.index).diff().dt.days.fillna(1).clip(lower=1, upper=45)
        net_ret = raw_ret - (float(round_trip_tc_bp) / 10000.0) * (dt_days_r / 365.0)
        if len(net_ret) < 25 or float(net_ret.std()) <= 1e-12:
            continue
        if is_steep:
            steep_daily[p["ticker"]] = net_ret
        span_yr = max(0.1, (dts_r[-1] - dts_r[0]).days / 365.25)
        obs_per_yr = len(net_ret) / span_yr
        ann_ret = float(net_ret.mean() * obs_per_yr * 100.0)
        ann_vol = float(net_ret.std() * math.sqrt(obs_per_yr) * 100.0)
        sh = float(net_ret.mean() / net_ret.std() * math.sqrt(obs_per_yr))
        eq = net_ret.cumsum() * 10000.0
        mdd_bp = float((eq - eq.cummax()).min())
        slope_s = (j["g_spread_bp_b"] - j["g_spread_bp_f"]).dropna()
        out.append({
            "ticker": p["ticker"],
            "cls": p.get("cls"),
            "segment": p.get("segment"),
            "direction": p.get("direction"),
            "front_cusip": fc,
            "back_cusip": bc,
            "cs01_ratio": round(cs01, 2),
            "common_trace_days": int(len(j)),
            "start": str(j.index[0]),
            "end": str(j.index[-1]),
            "mean_slope_bp": round(float(slope_s.mean()), 1) if len(slope_s) else None,
            "latest_slope_bp": round(float(slope_s.iloc[-1]), 1) if len(slope_s) else None,
            "slope_std_bp": round(float(slope_s.std()), 1) if len(slope_s) > 1 else None,
            "net_ann_ret_pct_on_gross": round(ann_ret, 2),
            "ann_vol_pct_on_gross": round(ann_vol, 2),
            "net_sharpe_on_gross": round(sh, 2),
            "mdd_bp_on_gross": round(mdd_bp, 1),
        })

    out.sort(key=lambda x: x["net_sharpe_on_gross"], reverse=True)
    basket = None
    if len(steep_daily) >= 2:
        bdf = pd.DataFrame(steep_daily).sort_index()
        # Equal-weighted active daily basket across all trading steepener pairs (real TRACE days only)
        bs = bdf.mean(axis=1).dropna()
        if len(bs) >= 60 and float(bs.std()) > 1e-12:
            from . import research as R
            sh_b = float(bs.mean() / bs.std() * math.sqrt(252.0))
            eq_b = bs.cumsum() * 10000.0
            mdd_b = float((eq_b - eq_b.cummax()).min())
            # Also test severe 100 bp/yr total carry/borrow/TC friction on top of raw returns (+60 bp/yr extra)
            bs_stress = bs - (60.0 / 10000.0 / 252.0)
            sh_stress = float(bs_stress.mean() / bs_stress.std() * math.sqrt(252.0))
            basket = {
                "n_steepener_pairs": len(steep_daily),
                "days": int(len(bs)),
                "start": str(bs.index[0]),
                "end": str(bs.index[-1]),
                "net_ann_ret_pct_on_gross": round(float(bs.mean() * 252.0 * 100.0), 2),
                "ann_vol_pct_on_gross": round(float(bs.std() * math.sqrt(252.0) * 100.0), 2),
                "net_sharpe_on_gross": round(sh_b, 2),
                "hac_t": R.newey_west_t(bs * 10000.0, max_lag=5),
                "mdd_bp_on_gross": round(mdd_b, 1),
                "stressed_100bp_friction_sharpe": round(sh_stress, 2),
            }
    return {
        "source": "FINRA_TRACE_daily_closing_prices_and_yields",
        "pairs_tested": len(out),
        "positive_pairs": sum(1 for x in out if x["net_sharpe_on_gross"] > 0),
        "mean_net_sharpe": round(float(np.mean([x["net_sharpe_on_gross"] for x in out])), 2) if out else None,
        "steepener_basket_2021_2026": basket,
        "results": out,
    }


def default_curve_pairs(store):
    """Return canonical performing HY/IG single-name curve pairs with TRACE history available."""
    return [
        {"ticker": "HPP", "cls": "HY", "segment": "1s3s", "direction": "steepener (long front / short back)", "front_cusip": "44409MAA4", "back_cusip": "44409MAC0", "cs01_ratio": 2.61},
        {"ticker": "LGIH", "cls": "HY", "segment": "2s5s", "direction": "steepener (long front / short back)", "front_cusip": "50187TAH9", "back_cusip": "50187TAK2", "cs01_ratio": 2.55},
        {"ticker": "POST", "cls": "HY", "segment": "5s7s", "direction": "flattener (long back / short front)", "front_cusip": "737446AR5", "back_cusip": "737446AY0", "cs01_ratio": 1.61},
        {"ticker": "M", "cls": "HY", "segment": "5s7s", "direction": "flattener (long back / short front)", "front_cusip": "55617LAS1", "back_cusip": "55617LAL6", "cs01_ratio": 1.20},
        {"ticker": "EIX", "cls": "IG", "segment": "2s5s", "direction": "steepener (long front / short back)", "front_cusip": "281020AY3", "back_cusip": "281020BB2", "cs01_ratio": 3.42},
        {"ticker": "CHTR", "cls": "HY", "segment": "2s5s", "direction": "steepener (long front / short back)", "front_cusip": "1248EPCB7", "back_cusip": "1248EPCK7", "cs01_ratio": 1.45},
        {"ticker": "SIRI", "cls": "HY", "segment": "1s3s", "direction": "steepener (long front / short back)", "front_cusip": "82967NBA5", "back_cusip": "82967NBC1", "cs01_ratio": 2.10},
        {"ticker": "IRM", "cls": "HY", "segment": "1s3s", "direction": "steepener (long front / short back)", "front_cusip": "46284VAE1", "back_cusip": "46284VAF8", "cs01_ratio": 1.85},
        {"ticker": "LAMR", "cls": "HY", "segment": "1s3s", "direction": "steepener (long front / short back)", "front_cusip": "513075BR1", "back_cusip": "513075BT7", "cs01_ratio": 1.90},
        {"ticker": "GTN", "cls": "HY", "segment": "3s5s", "direction": "steepener (long front / short back)", "front_cusip": "389375AL0", "back_cusip": "389286AA3", "cs01_ratio": 1.30},
        {"ticker": "OUT", "cls": "HY", "segment": "2s5s", "direction": "steepener (long front / short back)", "front_cusip": "69007TAE4", "back_cusip": "69007TAC8", "cs01_ratio": 1.35},
    ]


def trace_dynamic_tenor_rolled_curve_backtest(store, issuers=None, round_trip_tc_bp=40.0,
                                              front_ttm=(0.75, 4.0), back_ttm=(4.5, 10.0),
                                              min_ttm_gap=1.5, distress_gsp_cap=1000.0,
                                              distress_px_floor=70.0):
    """Zero-survivorship, dynamically tenor-rolled daily FINRA TRACE corporate credit curve backtest.

    Rebuilds front-end steepener pairs (long front [0.75y-4.0y], short back [4.5y-10.0y]) at the start
    of EVERY calendar month strictly point-in-time from each issuer's complete 2020-2026 bond ladder
    (including matured 2022-2026 bonds and distressed/LME issuers such as LUMN):
      - Zero tenor drift: automatically rolls into the next rung as bonds approach maturity.
      - Explicit roll friction: charges `round_trip_tc_bp` (40 bp) on gross notional whenever either
        leg rolls to a new CUSIP, plus 1x entry cost.
      - Dynamic CS01 weighting: approximates modified duration at month start via semi-annual par
        duration `D_mod(y_t, TTM_t)` and sizes CS01-neutrally per $1 of gross notional.
      - Reports BOTH the unfiltered 2020-11-30 universe (incl. LME/distressed LUMN) AND a strictly PIT
        performing-gated version (sitting flat in cash for any month where prior-day bond spread >=
        `distress_gsp_cap` or price < `distress_px_floor`).
    """
    if not store.has_table("trace_bond_hist"):
        return {"issuers_tested": 0, "results": []}

    if issuers is None:
        issuers = [
            {"ticker": "CHTR", "cusip6": "1248EP", "cls": "HY"},
            {"ticker": "SIRI", "cusip6": "82967N", "cls": "HY"},
            {"ticker": "IRM",  "cusip6": "46284V", "cls": "HY"},
            {"ticker": "OUT",  "cusip6": "69007T", "cls": "HY"},
            {"ticker": "LUMN", "cusip6": "156700", "cls": "HY"},
        ]

    mat_map = _maturity_map(store)
    cpn_map = _coupon_map(store)
    fund_s = _funding_series(store)
    from . import research as R

    def _par_mod_dur(yld_pct, ttm_yr):
        y = max(0.01, min(0.25, float(yld_pct or 6.0) / 100.0))
        t = max(0.25, float(ttm_yr))
        return (1.0 - (1.0 + y / 2.0) ** (-2.0 * t)) / y

    all_daily_unfilt = {}
    all_daily_pit_perf = {}
    issuer_rows = []

    for iss in issuers:
        tk, c6 = iss["ticker"], iss["cusip6"]
        rows = store.q(
            "SELECT cusip, trade_date, price, yield_pct, g_spread_bp FROM trace_bond_hist "
            "WHERE substr(cusip,1,6)=? AND price > 1.0 ORDER BY cusip, trade_date", (c6,)
        )
        if not rows:
            continue
        by_c = {}
        all_dts = set()
        for r in rows:
            c = r["cusip"].strip().upper()
            if c not in mat_map:
                continue
            by_c.setdefault(c, []).append((r["trade_date"], float(r["price"]), r["yield_pct"], r["g_spread_bp"]))
            all_dts.add(r["trade_date"])
        if len(by_c) < 2 or len(all_dts) < 60:
            continue

        dfs = {
            c: pd.DataFrame(recs, columns=["dt", "price", "yield_pct", "g_spread_bp"]).set_index("dt").sort_index()
            for c, recs in by_c.items()
        }
        dates = sorted(all_dts)
        # Monthly schedule on first available TRACE trading day of each YYYY-MM
        months = {}
        for d in dates:
            ym = d[:7]
            if ym not in months:
                months[ym] = d
        ym_list = sorted(months.keys())

        def _run_mode(pit_distress_gate=False):
            prev_pair = None
            prev_last_row = None
            rolls = 0
            months_active = 0
            months_gated_out = 0
            daily_rets = {}
            used_cusips = set()
            front_ttms, back_ttms, slopes = [], [], []

            for idx_m, ym in enumerate(ym_list):
                m_start = months[ym]
                m_end = months[ym_list[idx_m + 1]] if idx_m + 1 < len(ym_list) else "9999-12-31"
                dt_ts = pd.Timestamp(m_start)

                # Strictly PIT candidate bonds: must have >= 1 TRACE print in the 21 calendar days prior to m_start
                lo_look = str((dt_ts - pd.Timedelta(days=21)).date())
                cands = []
                for c, df_c in dfs.items():
                    pre = df_c.loc[(df_c.index >= lo_look) & (df_c.index < m_start)]
                    if pre.empty:
                        continue
                    last_row = pre.iloc[-1]
                    ttm = (pd.Timestamp(mat_map[c]) - dt_ts).days / 365.25
                    if ttm < front_ttm[0] or ttm > back_ttm[1] + 1.5:
                        continue
                    cands.append({
                        "cusip": c, "ttm": ttm,
                        "px": float(last_row["price"]),
                        "yld": float(last_row["yield_pct"]) if pd.notna(last_row["yield_pct"]) else 6.0,
                        "gsp": float(last_row["g_spread_bp"]) if pd.notna(last_row["g_spread_bp"]) else None,
                    })
                fronts = [x for x in cands if front_ttm[0] <= x["ttm"] <= front_ttm[1]]
                backs = [x for x in cands if back_ttm[0] <= x["ttm"] <= back_ttm[1]]
                if not fronts or not backs:
                    prev_pair = None
                    prev_last_row = None
                    continue
                # Pick front closest to 2.0y and back closest to 6.0y with >= min_ttm_gap
                fronts.sort(key=lambda x: abs(x["ttm"] - 2.0))
                backs.sort(key=lambda x: abs(x["ttm"] - 6.0))
                chosen = None
                for f_c in fronts:
                    for b_c in backs:
                        if f_c["cusip"] != b_c["cusip"] and (b_c["ttm"] - f_c["ttm"]) >= min_ttm_gap:
                            chosen = (f_c, b_c)
                            break
                    if chosen:
                        break
                if not chosen:
                    prev_pair = None
                    prev_last_row = None
                    continue

                f_c, b_c = chosen
                if pit_distress_gate:
                    f_dist = (f_c["px"] < distress_px_floor) or (f_c["gsp"] is not None and f_c["gsp"] >= distress_gsp_cap)
                    b_dist = (b_c["px"] < distress_px_floor) or (b_c["gsp"] is not None and b_c["gsp"] >= distress_gsp_cap)
                    if f_dist or b_dist:
                        months_gated_out += 1
                        prev_pair = None
                        prev_last_row = None
                        continue

                df_f = dfs[f_c["cusip"]].loc[(dfs[f_c["cusip"]].index >= m_start) & (dfs[f_c["cusip"]].index < m_end)]
                df_b = dfs[b_c["cusip"]].loc[(dfs[b_c["cusip"]].index >= m_start) & (dfs[b_c["cusip"]].index < m_end)]
                j = df_f.join(df_b, lsuffix="_f", rsuffix="_b", how="inner")
                pair_id = (f_c["cusip"], b_c["cusip"])
                # Preserve continuous month-boundary return when the pair did NOT roll across month end
                if pair_id == prev_pair and prev_last_row is not None and not j.empty:
                    j_calc = pd.concat([prev_last_row, j])
                    j_calc = j_calc[~j_calc.index.duplicated(keep="last")]
                else:
                    j_calc = j
                if len(j_calc) < 2:
                    continue

                d_f = _par_mod_dur(f_c["yld"], f_c["ttm"])
                d_b = _par_mod_dur(b_c["yld"], b_c["ttm"])
                cs01 = min(4.0, max(1.0, d_b / max(0.5, d_f)))
                # Exact contractual coupon current yield minus lagged SOFR/DFF financing on both legs (zero pull-to-par double-counting)
                rf = _bond_excess_returns(j_calc, "price_f", "yield_pct_f", cpn_map.get(f_c["cusip"]), fund_s, fallback_yld=f_c["yld"])
                rb = _bond_excess_returns(j_calc, "price_b", "yield_pct_b", cpn_map.get(b_c["cusip"]), fund_s, fallback_yld=b_c["yld"])
                # Self-financing CS01-neutral steepener per $1 of GROSS notional
                r_m = ((cs01 * rf - rb) / (1.0 + cs01)).dropna()
                if r_m.empty:
                    continue

                # Charge explicit roll TC on gross notional whenever either CUSIP changes
                if prev_pair is None:
                    r_m.iloc[0] -= (float(round_trip_tc_bp) / 2.0) / 10000.0  # one-way entry cost
                elif pair_id != prev_pair:
                    w_f = cs01 / (1.0 + cs01)
                    w_b = 1.0 / (1.0 + cs01)
                    changed_wt = (w_f if pair_id[0] != prev_pair[0] else 0.0) + (w_b if pair_id[1] != prev_pair[1] else 0.0)
                    r_m.iloc[0] -= (changed_wt * float(round_trip_tc_bp)) / 10000.0
                    rolls += 1
                prev_pair = pair_id
                prev_last_row = j.iloc[[-1]]
                months_active += 1
                used_cusips.update(pair_id)
                front_ttms.append(f_c["ttm"]); back_ttms.append(b_c["ttm"])
                if f_c["gsp"] is not None and b_c["gsp"] is not None:
                    slopes.append(b_c["gsp"] - f_c["gsp"])
                for dt_k, rv in r_m.items():
                    daily_rets[dt_k] = float(rv)

            s_ret = pd.Series(daily_rets).sort_index()
            return s_ret, rolls, months_active, months_gated_out, len(used_cusips), front_ttms, back_ttms, slopes

        s_u, rolls_u, ma_u, _, nc_u, ft_u, bt_u, sl_u = _run_mode(pit_distress_gate=False)
        s_g, rolls_g, ma_g, mg_g, nc_g, ft_g, bt_g, sl_g = _run_mode(pit_distress_gate=True)
        if len(s_u) < 40:
            continue
        all_daily_unfilt[tk] = s_u
        if len(s_g) >= 40:
            all_daily_pit_perf[tk] = s_g

        def _stat(s_r):
            if len(s_r) < 30 or float(s_r.std()) <= 1e-12:
                return {"days": int(len(s_r)), "net_sharpe": None}
            sh = float(s_r.mean() / s_r.std() * math.sqrt(252.0))
            eq = s_r.cumsum() * 10000.0
            return {
                "days": int(len(s_r)), "start": str(s_r.index[0]), "end": str(s_r.index[-1]),
                "net_ann_ret_pct": round(float(s_r.mean() * 252.0 * 100.0), 2),
                "ann_vol_pct": round(float(s_r.std() * math.sqrt(252.0) * 100.0), 2),
                "net_sharpe": round(sh, 2),
                "hac_t": R.newey_west_t(s_r * 10000.0, max_lag=5),
                "mdd_bp": round(float((eq - eq.cummax()).min()), 1),
            }

        issuer_rows.append({
            "ticker": tk, "cls": iss["cls"], "ladder_cusips_avail": len(dfs),
            "unique_cusips_traded": nc_u, "rolls_executed": rolls_u,
            "months_active_unfiltered": ma_u, "months_gated_distress": mg_g,
            "mean_front_ttm_yr": round(float(np.mean(ft_u)), 2) if ft_u else None,
            "mean_back_ttm_yr": round(float(np.mean(bt_u)), 2) if bt_u else None,
            "mean_slope_bp": round(float(np.mean(sl_u)), 1) if sl_u else None,
            "unfiltered": _stat(s_u),
            "pit_performing_gated": _stat(s_g),
        })

    def _basket(dmap, n_trials_dsr=168):
        if len(dmap) < 2:
            return None
        bdf = pd.DataFrame(dmap).sort_index()
        bs = bdf.mean(axis=1).dropna()
        if len(bs) < 60 or float(bs.std()) <= 1e-12:
            return None
        bs.index = pd.to_datetime(bs.index)
        sh = float(bs.mean() / bs.std() * math.sqrt(252.0))
        simple_t = float(bs.mean() / (bs.std() / math.sqrt(len(bs))))
        ac1 = float(bs.autocorr(1)) if len(bs) > 5 else 0.0
        eq = bs.cumsum() * 10000.0
        # Weekly & monthly aggregation to remove daily TRACE bid-ask bounce
        wk = bs.resample("W-FRI").sum().dropna()
        wk = wk[wk != 0]
        wk_sr = float(wk.mean() / wk.std() * math.sqrt(52.0)) if len(wk) > 10 and float(wk.std()) > 1e-12 else None
        wk_t = float(wk.mean() / (wk.std() / math.sqrt(len(wk)))) if len(wk) > 10 and float(wk.std()) > 1e-12 else None
        mo = bs.resample("ME").sum().dropna()
        mo_sr = float(mo.mean() / mo.std() * math.sqrt(12.0)) if len(mo) > 6 and float(mo.std()) > 1e-12 else None
        mo_t = float(mo.mean() / (mo.std() / math.sqrt(len(mo)))) if len(mo) > 6 and float(mo.std()) > 1e-12 else None
        # Also test +50 bp/yr short-bond repo/borrow drag on top of roll TC
        bs_bor = bs - (50.0 / 10000.0 / 252.0)
        sh_bor = float(bs_bor.mean() / bs_bor.std() * math.sqrt(252.0))
        eq_bor = bs_bor.cumsum() * 10000.0
        return {
            "n_issuers": len(dmap), "days": int(len(bs)), "start": str(bs.index[0].date()), "end": str(bs.index[-1].date()),
            "net_ann_ret_pct_on_gross": round(float(bs.mean() * 252.0 * 100.0), 2),
            "ann_vol_pct_on_gross": round(float(bs.std() * math.sqrt(252.0) * 100.0), 2),
            "net_sharpe_on_gross": round(sh, 2),
            "simple_t": round(simple_t, 2),
            "hac_t": R.newey_west_t(bs * 10000.0, max_lag=5),
            "hac_lag": 5,
            "daily_ac1": round(ac1, 3),
            "weekly_sharpe": round(wk_sr, 2) if wk_sr is not None else None,
            "weekly_t": round(wk_t, 2) if wk_t is not None else None,
            "monthly_sharpe": round(mo_sr, 2) if mo_sr is not None else None,
            "monthly_t": round(mo_t, 2) if mo_t is not None else None,
            "dsr_168": R.deflated_sharpe(bs * 10000.0, 1, n_trials=n_trials_dsr),
            "dsr_168_plus_50bp_borrow": R.deflated_sharpe(bs_bor * 10000.0, 1, n_trials=n_trials_dsr),
            "mdd_bp_on_gross": round(float((eq - eq.cummax()).min()), 1),
            "mdd_bp_plus_50bp_borrow": round(float((eq_bor - eq_bor.cummax()).min()), 1),
            "plus_50bp_borrow_sharpe": round(sh_bor, 2),
        }

    return {
        "methodology": "monthly_PIT_dynamic_tenor_rolled_steepener_2020_ladders",
        "front_ttm_band_yr": list(front_ttm), "back_ttm_band_yr": list(back_ttm),
        "roll_round_trip_tc_bp": round_trip_tc_bp,
        "issuers_tested": len(issuer_rows),
        "basket_unfiltered_incl_lme": _basket(all_daily_unfilt),
        "basket_pit_performing_gated": _basket(all_daily_pit_perf),
        "by_issuer": issuer_rows,
    }


def ingest_default_universe(store, offline=False, max_daily_calls=92):
    """Ingest cached/live FINRA TRACE history for seasoned TMT refinancing & single-name curve CUSIPs."""
    rows = store.q(
        "SELECT r.ticker, n.cusip, count(distinct n.period) n_per, min(n.period) p0 "
        "FROM (SELECT DISTINCT cik, ticker FROM refi_events WHERE kind='debt_issuance_refi') r "
        "JOIN issuer_ref i ON i.cik = r.cik "
        "JOIN nport_hold n ON substr(n.cusip,1,6) = i.cusip6 "
        "WHERE length(trim(n.cusip))=9 AND n.cusip != '000000000' "
        "AND n.asset_cat IN ('DBT', 'CORP') AND n.maturity >= '2026-06-01' "
        "GROUP BY r.ticker, n.cusip ORDER BY r.ticker, n_per DESC, p0 ASC"
    ) if store.has_table("nport_hold") and store.has_table("refi_events") else []
    seen = set()
    cusips = []
    for r in rows:
        if r["ticker"] not in seen:
            seen.add(r["ticker"])
            cusips.append(r["cusip"].strip().upper())
    for p in default_curve_pairs(store):
        for c in (p["front_cusip"], p["back_cusip"]):
            if c not in cusips:
                cusips.append(c)
    details = ["44409MAA4", "44409MAC0", "50187TAH9", "737446AR5", "248019AU5", "224399AT2"]
    return ingest_cusips(store, cusips, detail_cusips=details, offline=offline, max_daily_calls=max_daily_calls)

