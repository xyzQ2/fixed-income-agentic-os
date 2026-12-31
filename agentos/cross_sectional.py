"""Cross-sectional issuer & bond alpha engine (100% real historical & live market data).

Four institutional HY/IG cross-sectional alpha sleeves:
1. Black-Scholes-Merton (1974) / KMV Structural Credit Solver: Solves the coupled BSM option equations
   using real equity market cap (live price * PIT SEC XBRL shares outstanding), 60d realized equity
   volatility, PIT XBRL default point (ST Debt + 0.5 * LT Debt), and 1Y UST risk-free rate to derive
   implied asset value (V_A), asset volatility (sigma_A), Distance-to-Default (DD), 1Y risk-neutral PD,
   and Merton implied credit spread vs live bond YTW spread. Issuers missing XBRL debt/shares fall back
   transparently with `model="equity_stress_proxy"`.
2. Cheap/Rich Curve RV: Bond YTW spread vs (sector, rating_tier, duration_bucket) peer median,
   excluding call-constrained bonds and clearing realistic cash-bond bid-ask costs.
3. Forced-Flow & Rebalance Alpha: Active Fallen Angels (FALN/ANGL), daily ETF par-flow imbalances,
   and NY Fed Primary Dealer HY corporate inventory z-score.
4. Fundamental Deterioration: PIT SEC EDGAR XBRL leverage spikes + low interest coverage + recent
   8-K distress / negative news flags.
"""
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from .data import SNAP

SCHEMA = """
CREATE TABLE IF NOT EXISTS equity_price_hist(
  ticker TEXT, date TEXT, close REAL, adj_close REAL, volume REAL,
  PRIMARY KEY(ticker, date)
);
CREATE INDEX IF NOT EXISTS eq_hist_td ON equity_price_hist(ticker, date);
"""


def solve_merton_bsm(equity_val, equity_vol, debt_barrier, r=0.04, T=1.0, lgd=0.60, max_iter=80, tol=1e-8):
    """Exact Black-Scholes-Merton (1974) coupled equation solver (Moody's KMV structural credit model).

    Solves:
      E       = V_A * N(d1) - D * exp(-r*T) * N(d2)
      sigma_E = (V_A / E) * N(d1) * sigma_A

    Returns dict with asset_value, asset_vol, distance_to_default, pd_1y_pct, merton_implied_spread_bp,
    or None if inputs are non-positive.
    """
    E = float(equity_val or 0.0)
    sig_e = float(equity_vol or 0.0)
    D = float(debt_barrier or 0.0)
    if E <= 0.0 or sig_e <= 0.0 or D <= 0.0 or T <= 0.0:
        return None
    nd = NormalDist()
    disc_D = D * math.exp(-r * T)
    sqrt_T = math.sqrt(T)
    V = E + disc_D
    sig_a = max(0.01, min(3.0, sig_e * E / V))
    converged = False
    for _ in range(max_iter):
        d1 = (math.log(V / D) + (r + 0.5 * sig_a * sig_a) * T) / (sig_a * sqrt_T)
        d2 = d1 - sig_a * sqrt_T
        nd1 = max(1e-7, nd.cdf(d1))
        nd2 = nd.cdf(d2)
        V_new = max(E * 1.0001, (E + disc_D * nd2) / nd1)
        sig_new = max(0.01, min(3.0, sig_e * E / (V_new * nd1)))
        if abs(V_new - V) / V < tol and abs(sig_new - sig_a) < tol:
            V, sig_a = V_new, sig_new
            break
        V, sig_a = V_new, sig_new
    d1 = (math.log(V / D) + (r + 0.5 * sig_a * sig_a) * T) / (sig_a * sqrt_T)
    dd = d1 - sig_a * sqrt_T  # Distance-to-Default = d2 = (ln(V/D) + (r - 0.5*sigma_A^2)*T) / (sigma_A*sqrt(T))
    # Explicitly verify coupled BSM equation residuals (rejects clamped boundary non-solutions)
    nd1_f, nd2_f = nd.cdf(d1), nd.cdf(dd)
    e_calc = V * nd1_f - disc_D * nd2_f
    sig_e_calc = (V / E) * nd1_f * sig_a
    converged = (abs(e_calc - E) / E < 1e-4) and (abs(sig_e_calc - sig_e) / max(1e-6, sig_e) < 1e-3)
    pd_1y = nd.cdf(-dd)
    # Reduced-form constant-LGD risk-neutral 1Y credit spread: s = -(1/T) * ln(1 - LGD * PD)
    spread_bp = -(1.0 / T) * math.log(max(1e-9, 1.0 - lgd * pd_1y)) * 10000.0
    return {
        "asset_value": V,
        "asset_vol_pct": round(sig_a * 100.0, 2),
        "distance_to_default": round(dd, 2),
        "pd_1y_pct": round(pd_1y * 100.0, 3),
        "merton_implied_spread_bp": round(min(spread_bp, 5000.0), 1),
        "spread_basis": "reduced_form_constant_lgd_60pct",
        "converged": converged,
    }


def _top_linked_tickers(store, limit=60):
    if not store.has_table("issuer_ref"):
        return []
    rows = store.q(
        "SELECT ticker, cik, max(cls) cls, sum(hy_mv+ig_mv) mv FROM issuer_ref "
        "WHERE ticker IS NOT NULL AND ticker!='' AND cik IS NOT NULL "
        "GROUP BY ticker ORDER BY mv DESC LIMIT ?", (int(limit),))
    return [(r["ticker"].upper().replace("/", "-"), int(r["cik"]), r["cls"]) for r in rows]


def ingest_equity_history(store, offline=False, limit=60):
    """Download real historical daily equity prices (last 2y+) for top linked HY/IG issuer parent tickers."""
    store.executescript(SCHEMA)
    edir = SNAP / "equity"
    edir.mkdir(parents=True, exist_ok=True)
    items = _top_linked_tickers(store, limit=limit)
    tickers = [t for t, _, _ in items]
    dl_error = None
    if not offline and tickers:
        try:
            import yfinance as yf
            dl = yf.download(tickers, period="2y", auto_adjust=False, progress=False, threads=True)
            if not dl.empty:
                for t in tickers:
                    try:
                        sub = pd.DataFrame({
                            "close": dl["Close"][t] if isinstance(dl.columns, pd.MultiIndex) else dl["Close"],
                            "adj_close": dl["Adj Close"][t] if isinstance(dl.columns, pd.MultiIndex) else dl["Adj Close"],
                            "volume": dl["Volume"][t] if isinstance(dl.columns, pd.MultiIndex) else dl["Volume"],
                        }).dropna(subset=["adj_close"])
                        if not sub.empty:
                            sub.index = pd.to_datetime(sub.index).strftime("%Y-%m-%d")
                            sub.index.name = "date"
                            sub.to_csv(edir / f"{t}.csv")
                    except (KeyError, TypeError):
                        continue
        except Exception as e:
            dl_error = f"{type(e).__name__}: {e}"
    loaded = 0
    for p in sorted(edir.glob("*.csv")):
        t = p.stem.upper()
        df = pd.read_csv(p).dropna(subset=["adj_close"])
        if df.empty:
            continue
        store.x("INSERT OR REPLACE INTO equity_price_hist VALUES(?,?,?,?,?)",
                [(t, str(r.date)[:10], float(r.close) if pd.notna(r.close) else None,
                  float(r.adj_close), float(r.volume) if pd.notna(r.volume) else None)
                 for r in df.itertuples()], many=True)
        loaded += 1
    out = {"tickers_loaded": loaded}
    if dl_error:
        out["download_warning"] = dl_error
    return out


def _risk_free_rate(store):
    """Latest 1Y UST yield (DGS1) in decimal; fallback 4.0%."""
    rows = store.q("SELECT value FROM series WHERE sid='DGS1' ORDER BY date DESC LIMIT 1")
    if rows and rows[0]["value"] is not None:
        return max(0.0, float(rows[0]["value"]) / 100.0)
    return 0.04


def merton_signals(store, top=12):
    """Black-Scholes-Merton (1974) structural credit & equity-to-credit divergence screen on real data."""
    store.executescript(SCHEMA)
    if not store.has_table("issuer_ref"):
        return {"note": "no issuer_ref table"}
    if not store.has_table("bond_spread_hist"):
        return {"note": "no bond_spread_hist table"}
    # Aggregate all non-callable bonds deterministically across every financing CUSIP6 belonging to each (ticker, cik)
    issuer_sp = store.q(
        "SELECT upper(replace(i.ticker, '/', '-')) ticker, i.cik, max(i.name) name, max(i.cls) cls, "
        "max(i.sector) sector, avg(b.spread_bp) spread_bp, avg(b.ytw) ytw, avg(b.price) price, "
        "max(b.asof) asof, count(DISTINCT b.cusip) n_bonds "
        "FROM bond_spread_hist b "
        "JOIN (SELECT fund, max(asof) asof FROM bond_spread_hist GROUP BY fund) l USING(fund, asof) "
        "JOIN issuer_ref i ON substr(b.cusip,1,6)=i.cusip6 "
        "WHERE b.call_risk=0 AND b.spread_bp BETWEEN -200 AND 3000 "
        "AND i.ticker IS NOT NULL AND i.ticker != '' AND i.cik IS NOT NULL "
        "GROUP BY upper(replace(i.ticker, '/', '-')), i.cik "
        "ORDER BY upper(replace(i.ticker, '/', '-')), count(DISTINCT b.cusip) DESC"
    )
    if not issuer_sp:
        return {"note": "no bond_spread_hist rows"}
    rf = _risk_free_rate(store)
    from . import fundamentals as FN
    records = []
    seen_tickers = set()
    bsm_count = 0
    for r in issuer_sp:
        t = r["ticker"]
        if t in seen_tickers:
            continue
        eq = store.q("SELECT date, close, adj_close FROM equity_price_hist WHERE ticker=? ORDER BY date", (t,))
        if len(eq) < 65:
            continue
        seen_tickers.add(t)
        s = pd.Series([x["adj_close"] for x in eq], index=[x["date"] for x in eq], dtype=float)
        spot_px = float(eq[-1]["close"] or eq[-1]["adj_close"])
        ret = s.pct_change().dropna()
        ret_5d = float((s.iloc[-1] / s.iloc[-6] - 1.0) * 100.0)
        ret_20d = float((s.iloc[-1] / s.iloc[-21] - 1.0) * 100.0)
        ret_60d = float((s.iloc[-1] / s.iloc[-61] - 1.0) * 100.0)
        vol_20 = float(ret.tail(20).std() * math.sqrt(252) * 100.0)
        vol_60 = float(ret.tail(60).std() * math.sqrt(252) * 100.0)
        vol_ratio = round(vol_20 / vol_60, 2) if vol_60 > 0 else 1.0
        dd_252 = float((s.iloc[-1] / s.tail(252).max() - 1.0) * 100.0)
        spread_bp = float(r["spread_bp"])
        fn = FN.fundamentals_as_of(store, r["cik"], as_of=s.index[-1]) or {}

        # Solve Black-Scholes-Merton (1974) when PIT XBRL shares & debt barrier are available
        bsm = None
        shares = fn.get("shares_out")
        tot_debt_mm = fn.get("total_debt_mm")
        st_debt_mm = fn.get("st_debt_mm")
        if shares and tot_debt_mm and tot_debt_mm > 0 and vol_60 > 0:
            eq_cap = spot_px * float(shares)
            tot_debt = float(tot_debt_mm) * 1e6
            if st_debt_mm is not None and st_debt_mm >= 0:
                lt_debt = max(0.0, tot_debt - float(st_debt_mm) * 1e6)
                barrier = float(st_debt_mm) * 1e6 + 0.5 * lt_debt  # KMV default point: ST + 0.5 * LT
            else:
                barrier = 0.75 * tot_debt
            bsm = solve_merton_bsm(eq_cap, vol_60 / 100.0, barrier, r=rf, T=1.0)

        if bsm and bsm.get("converged"):
            bsm_count += 1
            model_name = "bsm_merton_1974"
            gap_bp = round(bsm["merton_implied_spread_bp"] - spread_bp, 1)
            # Cross-sectional structural credit value: spread earned per unit of Distance-to-Default
            # (mitigates the Huang-Huang 2012 pure-diffusion 1Y BSM credit-spread puzzle on healthy credits)
            sp_per_dd = round(spread_bp / max(0.5, float(bsm["distance_to_default"])), 1)
            merton_score = round(-gap_bp / 10.0 + (bsm["distance_to_default"] - 3.0) * 5.0, 2)
        else:
            bsm = None
            model_name = "equity_stress_proxy"
            gap_bp = None
            sp_per_dd = None
            merton_score = round(0.5 * ret_60d + 0.5 * ret_20d - 15.0 * max(0.0, vol_ratio - 1.0) + 0.3 * dd_252, 2)

        records.append({
            "ticker": t, "cik": r["cik"], "name": r["name"], "cls": r["cls"], "sector": r["sector"],
            "model": model_name,
            "eq_as_of": s.index[-1], "eq_ret_5d_pct": round(ret_5d, 2), "eq_ret_20d_pct": round(ret_20d, 2),
            "eq_ret_60d_pct": round(ret_60d, 2), "eq_vol_20d_pct": round(vol_20, 1),
            "eq_vol_60d_pct": round(vol_60, 1), "vol_ratio_20_60": vol_ratio, "eq_dd_252d_pct": round(dd_252, 1),
            "bond_spread_bp": round(spread_bp, 1), "bond_ytw_pct": round(float(r["ytw"]), 2) if r["ytw"] else None,
            "net_leverage": fn.get("net_leverage"), "interest_coverage": fn.get("interest_coverage"),
            "distance_to_default": bsm["distance_to_default"] if bsm else None,
            "pd_1y_pct": bsm["pd_1y_pct"] if bsm else None,
            "asset_vol_pct": bsm["asset_vol_pct"] if bsm else None,
            "merton_implied_spread_bp": bsm["merton_implied_spread_bp"] if bsm else None,
            "merton_gap_bp": gap_bp,
            "spread_per_dd_bp": sp_per_dd,
            "merton_score": merton_score,
        })
    if not records:
        return {"note": "no overlapping equity + bond spread records; run ingest --only equity"}
    df = pd.DataFrame(records)
    # Cross-sectional rank of spread_per_dd among performing BSM issuers (DD > 2.5, spread < 1000 bp)
    bsm_ok = (df["model"] == "bsm_merton_1974") & (df["distance_to_default"] > 2.5) & (df["bond_spread_bp"] < 1000.0)
    if bsm_ok.sum() >= 4:
        mu_sd = float(df.loc[bsm_ok, "spread_per_dd_bp"].mean())
        sd_sd = float(df.loc[bsm_ok, "spread_per_dd_bp"].std() or 1.0)
        df["merton_rv_z"] = np.where(bsm_ok, ((df["spread_per_dd_bp"] - mu_sd) / sd_sd).round(2), np.nan)
    else:
        df["merton_rv_z"] = np.nan
    clean = lambda z: [{k: (None if pd.isna(v) else v) for k, v in rec.items()} for rec in z.to_dict("records")]
    bearish_mask = (
        ((df["model"] == "bsm_merton_1974") & ((df["distance_to_default"] < 2.5) | (df["merton_gap_bp"] > 50.0)))
        | (df["bond_spread_bp"] >= 1000.0)
        | (df["eq_ret_20d_pct"] < -5.0)
        | (df["vol_ratio_20_60"] > 1.2)
        | (df["eq_dd_252d_pct"] < -20.0)
    )
    bullish_mask = (
        ((df["model"] == "bsm_merton_1974") & (df["distance_to_default"] > 3.5) & (df["bond_spread_bp"] > 150.0) & (df["bond_spread_bp"] < 1000.0))
        | ((df["model"] == "equity_stress_proxy") & (df["eq_ret_60d_pct"] > 5.0) & (df["bond_spread_bp"] > 150.0) & (df["bond_spread_bp"] < 1000.0))
    )
    df["_is_bsm"] = (df["model"] == "bsm_merton_1974").astype(int)
    bearish = (df[bearish_mask]
               .sort_values(["_is_bsm", "distance_to_default", "merton_score"], ascending=[False, True, True], na_position="last")
               .drop(columns=["_is_bsm"]).head(top))
    bullish = (df[bullish_mask]
               .sort_values(["_is_bsm", "spread_per_dd_bp", "merton_score"], ascending=[False, False, False], na_position="last")
               .drop(columns=["_is_bsm"]).head(top))
    return {
        "issuers_scored": len(df),
        "bsm_merton_solved": bsm_count,
        "equity_proxy_fallback": len(df) - bsm_count,
        "risk_free_rate_pct": round(rf * 100.0, 2),
        "pd_basis": "model_implied_risk_neutral_1y",
        "bearish_merton_warnings": clean(bearish),
        "bullish_credit_catchup": clean(bullish),
    }


def _dur_bucket(d):
    if d < 2.0:
        return "0.5-2y"
    if d < 4.0:
        return "2-4y"
    if d < 6.0:
        return "4-6y"
    return "6y+"


def curve_rv_screen(store, fund="HYG", tc_bp=45.0, top=12):
    """Cheap/Rich Curve RV: bond YTW spread vs (sector, rating_tier, duration_bucket) peer median,
    excluding call-constrained bonds and clearing round-trip spread bid-ask hurdle `tc_bp` (in spread bp)."""
    if not store.has_table("bond_spread_hist"):
        return {"note": "no bond_spread_hist"}
    asof = store.q("SELECT max(asof) d FROM bond_spread_hist WHERE fund=?", (fund,))[0]["d"]
    if not asof:
        return {"note": f"no bond_spread_hist for {fund}"}
    if store.has_table("bond_rating_tier"):
        r_asof_rows = store.q("SELECT max(asof) d FROM bond_rating_tier WHERE asof <= ?", (asof,))
        r_asof = (r_asof_rows[0]["d"] if r_asof_rows and r_asof_rows[0]["d"] else asof)
        rows = store.q(
            "SELECT b.cusip, b.issuer, b.sector, b.price, b.ytw, b.duration, b.mod_duration, "
            "b.spread_bp, b.call_risk, b.is_144a, b.effective_date, coalesce(r.tier, 'UNRATED') tier "
            "FROM bond_spread_hist b LEFT JOIN bond_rating_tier r ON r.cusip=b.cusip AND r.asof=? "
            "WHERE b.fund=? AND b.asof=? AND b.call_risk=0 AND b.spread_bp BETWEEN -100 AND 2500",
            (r_asof, fund, asof))
    else:
        rows = store.q(
            "SELECT cusip, issuer, sector, price, ytw, duration, mod_duration, spread_bp, call_risk, is_144a, "
            "effective_date, 'UNRATED' tier FROM bond_spread_hist "
            "WHERE fund=? AND asof=? AND call_risk=0 AND spread_bp BETWEEN -100 AND 2500",
            (fund, asof))
    if not rows:
        return {"note": f"no non-callable bonds for {fund} on {asof}"}
    df = pd.DataFrame(rows)
    df["dur_bucket"] = df["duration"].map(_dur_bucket)
    g3 = df.groupby(["sector", "tier", "dur_bucket"])["spread_bp"]
    g2 = df.groupby(["sector", "dur_bucket"])["spread_bp"]
    fair = np.where(g3.transform("size") >= 5, g3.transform("median"), g2.transform("median"))
    df["fair_spread_bp"] = fair
    df["rich_cheap_bp"] = df["spread_bp"] - df["fair_spread_bp"]  # positive = cheap (wider than peers)
    df["net_edge_bp"] = df["rich_cheap_bp"].abs() - float(tc_bp)
    cols = ["cusip", "issuer", "sector", "tier", "dur_bucket", "duration", "price", "ytw",
            "spread_bp", "fair_spread_bp", "rich_cheap_bp", "net_edge_bp", "is_144a"]
    fmt = lambda z: [{k: (None if pd.isna(v) else v) for k, v in rec.items()} for rec in z[cols].round(2).to_dict("records")]
    cheap = df[df["rich_cheap_bp"] > tc_bp].nlargest(top, "rich_cheap_bp")
    rich = df[df["rich_cheap_bp"] < -tc_bp].nsmallest(top, "rich_cheap_bp")
    return {
        "fund": fund, "as_of": asof, "tc_hurdle_bp": tc_bp, "tc_hurdle_unit": "spread_bp", "bonds_screened": len(df),
        "cheapest_net_of_cost": fmt(cheap),
        "richest_net_of_cost": fmt(rich),
    }


def alpha_radar(store, fund="HYG"):
    """Unified cross-sectional alpha radar across BSM Merton structural credit, curve RV, forced flows, and fundamentals."""
    from . import etf, fundamentals, ratings
    pd_hy = store.q("SELECT date, value FROM series WHERE sid='PD_HY_CORP' ORDER BY date DESC LIMIT 52")
    pd_z = None
    if len(pd_hy) >= 10:
        vals = pd.Series([r["value"] for r in pd_hy], dtype=float)
        pd_z = round(float((vals.iloc[0] - vals.mean()) / (vals.std() or 1.0)), 2)
    return {
        "merton_lead_lag": merton_signals(store, top=8),
        "curve_rv": curve_rv_screen(store, fund=fund, top=8),
        "forced_flows": {
            "primary_dealer_hy_z_1y": pd_z,
            "primary_dealer_hy_latest": pd_hy[0] if pd_hy else None,
            "etf_par_activity": etf.etf_activity(store, top=6),
            "fallen_angels": ratings.rating_summary(store, top_fa=8),
        },
        "fundamental_deterioration": fundamentals.leverage_screen(store, cls="HY", top=8),
    }
