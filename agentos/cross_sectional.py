"""Cross-sectional issuer & bond alpha engine (100% real historical & live market data).

Four institutional HY/IG cross-sectional alpha sleeves:
1. Equity-to-Credit / Merton Lead-Lag: Real daily equity returns, vol spikes & 252d drawdowns of
   listed parent tickers (`issuer_ref`) compared against their bonds' live YTW spreads & XBRL leverage.
2. Cheap/Rich Curve RV: Bond YTW spread vs (sector, rating_tier, duration_bucket) peer median,
   excluding call-constrained bonds and clearing realistic cash-bond bid-ask costs.
3. Forced-Flow & Rebalance Alpha: Active Fallen Angels (FALN/ANGL), daily ETF par-flow imbalances,
   and NY Fed Primary Dealer HY corporate inventory z-score.
4. Fundamental Deterioration: PIT SEC EDGAR XBRL leverage spikes + low interest coverage + recent
   8-K distress / negative news flags.
"""
import math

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


def _top_linked_tickers(store, limit=60):
    if not store.q("SELECT name FROM sqlite_master WHERE type='table' AND name='issuer_ref'"):
        return []
    rows = store.q(
        "SELECT ticker, cik, max(cls) cls, sum(hy_mv+ig_mv) mv FROM issuer_ref "
        "WHERE ticker IS NOT NULL AND ticker!='' AND cik IS NOT NULL "
        "GROUP BY ticker ORDER BY mv DESC LIMIT ?", (int(limit),))
    # Skip tickers with slashes/spaces that yfinance handles differently unless normalized
    return [(r["ticker"].upper().replace("/", "-"), int(r["cik"]), r["cls"]) for r in rows]


def ingest_equity_history(store, offline=False, limit=60):
    """Download real historical daily equity prices (last 2y+) for top linked HY/IG issuer parent tickers."""
    store.db.executescript(SCHEMA)
    edir = SNAP / "equity"
    edir.mkdir(parents=True, exist_ok=True)
    items = _top_linked_tickers(store, limit=limit)
    tickers = [t for t, _, _ in items]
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
        except Exception:
            pass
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
    return {"tickers_loaded": loaded}


def merton_signals(store, top=12):
    """Equity-to-Credit / Merton Lead-Lag screen on real equity & bond YTW spread data."""
    store.db.executescript(SCHEMA)
    if not store.q("SELECT name FROM sqlite_master WHERE type='table' AND name='issuer_ref'"):
        return {"note": "no issuer_ref table"}
    has_sp = store.q("SELECT name FROM sqlite_master WHERE type='table' AND name='bond_spread_hist'")
    if not has_sp:
        return {"note": "no bond_spread_hist table"}
    # Latest spread per issuer cusip6 across HY/IG funds
    sp_rows = store.q(
        "SELECT substr(b.cusip,1,6) cusip6, avg(b.spread_bp) spread_bp, avg(b.ytw) ytw, avg(b.price) price, "
        "max(b.asof) asof, count(DISTINCT b.cusip) n_bonds "
        "FROM bond_spread_hist b JOIN (SELECT fund, max(asof) asof FROM bond_spread_hist GROUP BY fund) l "
        "USING(fund, asof) WHERE b.call_risk=0 AND b.spread_bp BETWEEN -200 AND 3000 GROUP BY substr(b.cusip,1,6)")
    if not sp_rows:
        return {"note": "no bond_spread_hist rows"}
    sp_by_c6 = {r["cusip6"]: r for r in sp_rows}
    refs = store.q("SELECT cusip6, ticker, cik, name, cls, sector FROM issuer_ref WHERE ticker IS NOT NULL AND cik IS NOT NULL")
    from . import fundamentals as FN
    records = []
    seen_tickers = set()
    for r in refs:
        t = r["ticker"].upper().replace("/", "-")
        if t in seen_tickers or r["cusip6"] not in sp_by_c6:
            continue
        eq = store.q("SELECT date, adj_close FROM equity_price_hist WHERE ticker=? ORDER BY date", (t,))
        if len(eq) < 65:
            continue
        seen_tickers.add(t)
        s = pd.Series([x["adj_close"] for x in eq], index=[x["date"] for x in eq], dtype=float)
        ret = s.pct_change().dropna()
        ret_5d = float((s.iloc[-1] / s.iloc[-6] - 1.0) * 100.0)
        ret_20d = float((s.iloc[-1] / s.iloc[-21] - 1.0) * 100.0)
        ret_60d = float((s.iloc[-1] / s.iloc[-61] - 1.0) * 100.0)
        vol_20 = float(ret.tail(20).std() * math.sqrt(252) * 100.0)
        vol_60 = float(ret.tail(60).std() * math.sqrt(252) * 100.0)
        vol_ratio = round(vol_20 / vol_60, 2) if vol_60 > 0 else 1.0
        dd_252 = float((s.iloc[-1] / s.tail(252).max() - 1.0) * 100.0)
        sp = sp_by_c6[r["cusip6"]]
        fn = FN.fundamentals_as_of(store, r["cik"]) or {}
        # Divergence score: negative = equity stress not yet in tight credit spreads; positive = equity strength vs wide spreads
        spread_bp = float(sp["spread_bp"])
        # Normalized: positive score = bullish credit catch-up, negative = bearish Merton warning
        merton_score = round(0.5 * ret_60d + 0.5 * ret_20d - 15.0 * max(0.0, vol_ratio - 1.0) + 0.3 * dd_252, 2)
        records.append({
            "ticker": t, "cik": r["cik"], "name": r["name"], "cls": r["cls"], "sector": r["sector"],
            "eq_as_of": s.index[-1], "eq_ret_5d_pct": round(ret_5d, 2), "eq_ret_20d_pct": round(ret_20d, 2),
            "eq_ret_60d_pct": round(ret_60d, 2), "eq_vol_20d_pct": round(vol_20, 1),
            "vol_ratio_20_60": vol_ratio, "eq_dd_252d_pct": round(dd_252, 1),
            "bond_spread_bp": round(spread_bp, 1), "bond_ytw_pct": round(float(sp["ytw"]), 2) if sp["ytw"] else None,
            "net_leverage": fn.get("net_leverage"), "interest_coverage": fn.get("interest_coverage"),
            "merton_score": merton_score,
        })
    if not records:
        return {"note": "no overlapping equity + bond spread records; run ingest --only equity"}
    df = pd.DataFrame(records)
    clean = lambda z: [{k: (None if pd.isna(v) else v) for k, v in rec.items()} for rec in z.to_dict("records")]
    bearish = df[(df["eq_ret_20d_pct"] < -5.0) | (df["vol_ratio_20_60"] > 1.2) | (df["eq_dd_252d_pct"] < -20.0)].nsmallest(top, "merton_score")
    bullish = df[(df["eq_ret_60d_pct"] > 5.0) & (df["bond_spread_bp"] > 150.0)].nlargest(top, "merton_score")
    return {
        "issuers_scored": len(df),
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
    excluding call-constrained bonds and clearing realistic round-trip cash bid-ask `tc_bp`."""
    has_sp = store.q("SELECT name FROM sqlite_master WHERE type='table' AND name='bond_spread_hist'")
    if not has_sp:
        return {"note": "no bond_spread_hist"}
    asof = store.q("SELECT max(asof) d FROM bond_spread_hist WHERE fund=?", (fund,))[0]["d"]
    if not asof:
        return {"note": f"no bond_spread_hist for {fund}"}
    has_rt = store.q("SELECT name FROM sqlite_master WHERE type='table' AND name='bond_rating_tier'")
    if has_rt:
        rows = store.q(
            "SELECT b.cusip, b.issuer, b.sector, b.price, b.ytw, b.duration, b.mod_duration, "
            "b.spread_bp, b.call_risk, b.is_144a, b.effective_date, coalesce(r.tier, 'UNRATED') tier "
            "FROM bond_spread_hist b LEFT JOIN bond_rating_tier r ON r.cusip=b.cusip AND r.asof=b.asof "
            "WHERE b.fund=? AND b.asof=? AND b.call_risk=0 AND b.spread_bp BETWEEN -100 AND 2500",
            (fund, asof))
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
    # Peer median by (sector, tier, dur_bucket) when n>=5, else (sector, dur_bucket)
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
        "fund": fund, "as_of": asof, "tc_hurdle_bp": tc_bp, "bonds_screened": len(df),
        "cheapest_net_of_cost": fmt(cheap),
        "richest_net_of_cost": fmt(rich),
    }


def alpha_radar(store, fund="HYG"):
    """Unified cross-sectional alpha radar across Merton lead-lag, curve RV, forced flows, and fundamentals."""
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
