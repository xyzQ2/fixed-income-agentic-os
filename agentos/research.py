"""Hypothesis DSL, point-in-time backtest, holdout evaluation, trial-count deflation, family allocator.

The LLM never writes code: a hypothesis is a JSON spec validated against whitelists below.
Holdout discipline: in-sample (IS) stats are visible to the researcher; out-of-sample (OOS) is
computed once per spec by the evaluator and only a pass/fail reason goes back to the researcher.

Institutional PIT & fixed-income realism:
- Per-series publication-lag calendar (`PUB_LAG_BDAYS`: 1d daily market closes, 5d weekly macro,
  7d NY Fed Primary Dealers, 30d quarterly Fed SLOOS).
- Fixed calendar OOS cutoff (`OOS_CUTOFF_DATE = 2021-01-01`) for long-history series (covering the
  2022 rate shock, 2023 bank stress, and 2024-2026 credit cycle), falling back to 70/30 only for
  short-history feeds (DTCC CDS / FINRA TRACE).
- Dynamic par-bond modified duration + second-order convexity, default/migration drag on credit
  carry, 2s10s slope carry, and VIX-scaled regime-dependent bid-ask transaction costs.
- Phase-invariant daily-tranched portfolio P&L with Newey-West HAC t-statistics alongside
  non-overlapping Spearman IC, Deflated Sharpe Ratio (DSR), and CSCV PBO.
"""
import hashlib, itertools, json, math, random
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew, spearmanr

from .credit import COUNT_SERIES, CREDIT_DESC, FINRA_FEATURES
from .data import EDGAR_DESC, FRED
from .etf import ETF_DESC
from .rates import RATES_DESC

FINRA_DESC = json.loads(FINRA_FEATURES.read_text()) if FINRA_FEATURES.exists() else {}  # set at FINRA ingest
FEATURES = {**FRED, **EDGAR_DESC, **CREDIT_DESC, **ETF_DESC, **RATES_DESC, **FINRA_DESC}
COUNTS = set(EDGAR_DESC) | COUNT_SERIES  # event counts, lagged at ingest
FRED_IDS = list(FRED)
TARGETS = [
    "DGS2", "DGS10", "DGS30", "T10Y2Y", "BAA10Y", "AAA10Y",
    "BAMLC0A0CM", "BAMLC0A3CA", "BAMLC0A4CBBB",
    "BAMLH0A0HYM2", "BAMLH0A1HYBB", "BAMLH0A2HYB", "BAMLH0A3HYC",
    "HY_CCC_BB_SPREAD", "HY_IG_OAS_SPREAD",
    "CDX_IG_5Y", "SOFR_SPREAD_10Y",
    "ETF_HY_XS_UST", "ETF_IG_XS_UST",
]
TRANSFORMS = {"level_z": "rolling z-score of level over window",
              "change": "change over window (bp for rates/spreads, count-sum for EDGAR series)",
              "change_z": "z-score of window-change vs its own 1y history"}
WINDOWS = [5, 20, 60, 120, 250]
HORIZONS = [5, 10, 20, 60]
OPS = [">", "<"]
FAMILY = {
    # Nominal Treasury curve
    **{k: "rates" for k in ("DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20", "DGS30")},
    # Real yields & inflation breakevens
    **{k: "inflation" for k in ("DFII5", "DFII7", "DFII10", "DFII20", "DFII30", "T5YIE", "T10YIE", "T5YIFR")},
    # Policy, funding, repo & swap spreads
    "DFF": "policy", "IORB": "policy", "RRPONTSYD": "funding", "WRESBAL": "funding",
    **{k: "funding" for k in ("SOFR", "SOFR_VOL", "SOFR_DISPERSION", "SOFR_AVG30", "SOFR_AVG90", "SOFR_AVG180",
                              "BGCR", "TGCR", "EFFR", "OBFR",
                              "SOFR_SPREAD_2Y", "SOFR_SPREAD_5Y", "SOFR_SPREAD_10Y", "SOFR_SPREAD_30Y")},
    **{k: "rates" for k in ("SOFR_SWAP_1Y", "SOFR_SWAP_2Y", "SOFR_SWAP_5Y", "SOFR_SWAP_10Y", "SOFR_SWAP_30Y")},
    # Dealer inventory
    **{k: "dealer" for k in ("PD_HY_CORP", "PD_IG_CORP", "PD_CORP_TOT", "PD_UST_TOT")},
    # Curve, vol, credit, equity, macro, commodity
    "T10Y2Y": "curve", "T10Y3M": "curve", "VIXCLS": "vol",
    **{k: "credit" for k in ("BAA10Y", "AAA10Y", "BAMLC0A0CM", "BAMLH0A0HYM2", "BAMLH0A1HYBB", "BAMLH0A2HYB",
                             "BAMLH0A3HYC", "BAMLH0A0HYM2EY", "BAMLHYH0A0HYM2TRIV", "BAMLC0A3CA", "BAMLC0A4CBBB",
                             "HY_CCC_BB_SPREAD", "HY_IG_OAS_SPREAD", "DRTSCILM")},
    "SP500": "equity", "CORR_SPX_IG_60": "equity", "NFCI": "macro", "STLFSI4": "macro",
    "ICSA": "macro", "DCOILWTICO": "commodity",
    **{k: "stress" for k in ("OFR_FSI", "OFR_FSI_CREDIT", "OFR_FSI_FUNDING", "OFR_FSI_VOL", "OFR_FSI_SAFE")},
    # ETF flows & total returns
    **{k: "etf_flow" for k in ("ETF_IG_FLOW_SPDR", "ETF_HY_FLOW_SPDR", "ETF_LOAN_FLOW_SPDR", "ETF_ANGL_PREMDISC")},
    **{k: "etf_return" for k in ("ETF_TR_HYG", "ETF_TR_JNK", "ETF_TR_LQD", "ETF_TR_TLT", "ETF_TR_IEF", "ETF_TR_SHY",
                                 "ETF_HY_XS_UST", "ETF_IG_XS_UST", "ETF_HY_IG_TR")},
    # CDS, regulatory, filings, TRACE
    "CDX_IG_5Y": "cds", "CDX_HY_PX": "cds", "CDX_CASH_BASIS": "cds",
    "CDX_IG_VOL": "cds_flow", "CDX_HY_VOL": "cds_flow", "SNCDS_VOL": "cds_flow",
    "REG_FINREG": "regulatory",
    **{k: "filings" for k in EDGAR_DESC}, **{k: "trace" for k in FINRA_DESC},
}
WF_FOLDS = 5  # anchored walk-forward folds inside the in-sample segment
OOS_FRACTION = 0.3
OOS_CUTOFF_DATE = pd.Timestamp("2021-01-01")  # fixed OOS regime (2021-2026) when >=3y IS history exists
ALPHA = 0.05

# Per-series publication lag calendar in business days (prevents macro/dealer release look-ahead).
# Series not listed here default to 1 business day (daily market closes) or 0 for pre-lagged COUNTS.
PUB_LAG_BDAYS = {
    "DRTSCILM": 30,       # Quarterly Fed SLOOS: published ~30-45 calendar days after quarter-end
    "PD_HY_CORP": 7,      # NY Fed Primary Dealer net positions: weekly Thursday release, 8-day lag
    "PD_IG_CORP": 7,
    "PD_CORP_TOT": 7,
    "PD_UST_TOT": 7,
    "ICSA": 5,            # Weekly initial jobless claims: published Thursday for prior Saturday
    "NFCI": 5,            # Weekly Chicago Fed NFCI: published Wednesday for prior Friday
    "STLFSI4": 5,         # Weekly St. Louis Fed FSI
    "WRESBAL": 5,         # Weekly H.4.1 Fed reserve balances (Thursday for prior Wednesday)
}

# Forward-fill limits by release cadence (business days)
_FFILL_LIMIT = {
    "DRTSCILM": 75,  # quarterly series carries through the quarter after its publication lag
    "PD_HY_CORP": 10, "PD_IG_CORP": 10, "PD_CORP_TOT": 10, "PD_UST_TOT": 10,
    "ICSA": 10, "NFCI": 10, "STLFSI4": 10, "WRESBAL": 10,
}


def pub_lag(sid):
    """Return realistic point-in-time publication lag in business days for series `sid`."""
    if sid in COUNTS:
        return 0  # already shifted 1 bday at ingest
    if sid in PUB_LAG_BDAYS:
        return PUB_LAG_BDAYS[sid]
    if sid.startswith("FINRA_SEC_"):
        return 22  # monthly securitized aggregate publication lag
    if sid.startswith("FINRA_"):
        return 2   # next-business-day + settlement lag for FINRA TRACE aggregates
    return 1


# Tradable economics per target: kind, fallback duration, effective tenor (years) for dynamic par-bond
# duration/convexity, base one-way bid-ask cost (return bp), annualized default/downgrade drag (bp/yr),
# and max VIX stress TC multiplier.
TARGET_META = {
    "DGS2": {"kind": "rate_pct", "duration": 1.9, "tenor": 2.0, "tc_bp": 1.5, "default_drag_bp": 0.0, "tc_cap": 2.0},
    "DGS10": {"kind": "rate_pct", "duration": 8.2, "tenor": 10.0, "tc_bp": 2.5, "default_drag_bp": 0.0, "tc_cap": 2.0},
    "DGS30": {"kind": "rate_pct", "duration": 16.5, "tenor": 30.0, "tc_bp": 4.0, "default_drag_bp": 0.0, "tc_cap": 2.0},
    "T10Y2Y": {"kind": "rate_pct", "duration": 6.3, "tenor": 8.0, "tc_bp": 3.0, "default_drag_bp": 0.0, "tc_cap": 2.0},
    "BAA10Y": {"kind": "spread_pct", "duration": 7.0, "tenor": 9.0, "tc_bp": 20.0, "default_drag_bp": 20.0, "tc_cap": 3.5},
    "AAA10Y": {"kind": "spread_pct", "duration": 8.0, "tenor": 10.0, "tc_bp": 15.0, "default_drag_bp": 5.0, "tc_cap": 3.0},
    "BAMLC0A0CM": {"kind": "spread_pct", "duration": 7.0, "tenor": 9.0, "tc_bp": 18.0, "default_drag_bp": 15.0, "tc_cap": 3.5},
    "BAMLC0A3CA": {"kind": "spread_pct", "duration": 7.2, "tenor": 9.5, "tc_bp": 16.0, "default_drag_bp": 10.0, "tc_cap": 3.0},
    "BAMLC0A4CBBB": {"kind": "spread_pct", "duration": 6.8, "tenor": 8.5, "tc_bp": 20.0, "default_drag_bp": 25.0, "tc_cap": 3.5},
    "BAMLH0A0HYM2": {"kind": "spread_pct", "duration": 3.8, "tenor": 5.0, "tc_bp": 35.0, "default_drag_bp": 120.0, "tc_cap": 3.5},
    "BAMLH0A1HYBB": {"kind": "spread_pct", "duration": 4.1, "tenor": 5.5, "tc_bp": 28.0, "default_drag_bp": 45.0, "tc_cap": 3.5},
    "BAMLH0A2HYB": {"kind": "spread_pct", "duration": 3.6, "tenor": 4.8, "tc_bp": 40.0, "default_drag_bp": 160.0, "tc_cap": 3.5},
    "BAMLH0A3HYC": {"kind": "spread_pct", "duration": 3.0, "tenor": 4.0, "tc_bp": 60.0, "default_drag_bp": 400.0, "tc_cap": 4.0},
    "HY_CCC_BB_SPREAD": {"kind": "spread_pct", "duration": 3.5, "tenor": 4.5, "tc_bp": 45.0, "default_drag_bp": 355.0, "tc_cap": 4.0},
    "HY_IG_OAS_SPREAD": {"kind": "spread_pct", "duration": 4.5, "tenor": 6.0, "tc_bp": 25.0, "default_drag_bp": 105.0, "tc_cap": 3.5},
    "CDX_IG_5Y": {"kind": "spread_bp", "duration": 4.5, "tenor": 5.0, "tc_bp": 3.0, "default_drag_bp": 12.0, "tc_cap": 2.0},
    "SOFR_SPREAD_10Y": {"kind": "spread_bp", "duration": 8.0, "tenor": 10.0, "tc_bp": 3.0, "default_drag_bp": 0.0, "tc_cap": 2.0},
    "ETF_HY_XS_UST": {"kind": "tr_index", "duration": 1.0, "tenor": 1.0, "tc_bp": 4.0, "default_drag_bp": 0.0, "tc_cap": 2.5},
    "ETF_IG_XS_UST": {"kind": "tr_index", "duration": 1.0, "tenor": 1.0, "tc_bp": 3.0, "default_drag_bp": 0.0, "tc_cap": 2.0},
}

_enum = lambda xs: {"type": "string", "enum": list(xs)}
SPEC_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["target", "horizon", "feature", "transform", "window", "direction", "regime"],
    "properties": {
        "target": _enum(TARGETS), "horizon": {"type": "integer", "enum": HORIZONS},
        "feature": _enum(FEATURES), "transform": _enum(TRANSFORMS), "window": {"type": "integer", "enum": WINDOWS},
        "direction": {"type": "integer", "enum": [1, -1],
                      "description": "+1: high signal predicts target RISES over horizon; -1: predicts it FALLS"},
        "regime": {"anyOf": [{"type": "null"}, {
            "type": "object", "additionalProperties": False,
            "required": ["feature", "transform", "window", "op", "threshold"],
            "properties": {"feature": _enum(FEATURES), "transform": _enum(TRANSFORMS),
                           "window": {"type": "integer", "enum": WINDOWS}, "op": _enum(OPS),
                           "threshold": {"type": "number"}}}],
            "description": "optional regime filter: only evaluate dates where transform(feature) op threshold"},
    },
}


def validate(spec):
    """Trust boundary: re-check everything even with strict tool schemas."""
    def check(d, allowed, where):
        if not isinstance(d, dict) or set(d) != set(allowed):
            raise ValueError(f"{where} must have exactly the keys {sorted(allowed)}")
        for k, ok in allowed.items():
            v = d[k]
            if ok is None:  # threshold: any finite number, not a bool
                if type(v) not in (int, float) or v != v or abs(v) == float("inf"):
                    raise ValueError(f"{where}.{k} must be a finite number")
            elif type(v) is not type(next(iter(ok))) or v not in ok:
                raise ValueError(f"{where}.{k}={v!r} not in {list(ok)}")

    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    top = {k: v for k, v in spec.items() if k != "regime"}
    check(top, {"target": TARGETS, "horizon": HORIZONS, "feature": FEATURES, "transform": TRANSFORMS,
                "window": WINDOWS, "direction": [1, -1]}, "spec (besides regime)")
    if "regime" not in spec:
        raise ValueError("spec.regime is required (null for none)")
    r = spec["regime"]
    if r is not None:
        check(r, {"feature": FEATURES, "transform": TRANSFORMS, "window": WINDOWS, "op": OPS, "threshold": None}, "regime")
        r = dict(r)
    return {**top, "regime": r}


def spec_hash(spec):
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def family(spec):
    return f"{FAMILY[spec['feature']]}->{spec['target']}"


def _par_mod_duration(yield_pct_series, tenor_years, fallback_dur):
    """Dynamic par-bond modified duration from semi-annual par yield level y(t):
    D_mod(y, T) = (1 - (1 + y/2)^(-2T)) / y. Falls back cleanly where yield is missing."""
    if yield_pct_series is None:
        return None
    y = (yield_pct_series / 100.0).clip(lower=0.0025, upper=0.30)
    d = (1.0 - (1.0 + y / 2.0) ** (-2.0 * float(tenor_years))) / y
    return d.fillna(float(fallback_dur))


def newey_west_t(x, max_lag=0):
    """Newey-West HAC t-statistic for mean(x) != 0 with Bartlett kernel up to `max_lag`."""
    arr = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(arr)
    if n < 10:
        return None
    mu = arr.mean()
    e = arr - mu
    gamma0 = float(np.dot(e, e) / n)
    var = gamma0
    L = min(int(max_lag), n - 2)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma_l = float(np.dot(e[lag:], e[:-lag]) / n)
        var += 2.0 * w * gamma_l
    if var <= 1e-12:
        return None
    se = math.sqrt(var / n)
    return round(float(mu / se), 2)


class Frame:
    """Business-day panel of all series. Loaded once per cycle."""

    def __init__(self, store):
        df = pd.DataFrame(store.q("SELECT sid, date, value FROM series"))
        w = df.pivot(index="date", columns="sid", values="value")
        w.index = pd.to_datetime(w.index)
        w = w.reindex(pd.bdate_range(w.index.min(), w.index.max()))
        w = w.reindex(columns=sorted(set(w.columns) | set(FEATURES) | set(TARGETS)))  # not-yet-ingested -> empty
        # Holiday ffill (5d) for daily series; longer cadence-matched ffill for weekly/quarterly series
        w_filled = w.ffill(limit=5)
        for sid, lim in _FFILL_LIMIT.items():
            if sid in w.columns:
                w_filled[sid] = w[sid].ffill(limit=lim)
        self.w = w_filled

    def transform(self, sid, kind, window):
        # Strictly point-in-time: lag each series by its true publication cadence (`pub_lag`).
        lag = pub_lag(sid)
        x = self.w[sid] if lag == 0 else self.w[sid].shift(lag)
        z = lambda v, n: (v - v.rolling(n).mean()) / v.rolling(n).std()
        if sid in COUNTS:  # event counts: base quantity is the rolling count over window
            c = x.rolling(window).sum()
            return {"change": c, "level_z": z(c, 250), "change_z": z(c - c.shift(window), 250)}[kind]
        if kind == "level_z":
            return z(x, window)
        d = (x - x.shift(window)) * (100.0 if "%" in FEATURES[sid] else 1.0)  # % -> bp
        return d if kind == "change" else z(d, 250)

    def target(self, sid, h):
        meta = TARGET_META.get(sid, {"kind": "rate_pct"})
        if meta["kind"] == "tr_index":
            x = self.w[sid]
            return 10000.0 * (x.shift(-h) / x - 1.0)  # forward excess return in bp
        x = self.w[sid] * (100.0 if "%" in FEATURES[sid] else 1.0)  # bp
        return x.shift(-h) - x  # forward change; only used as label, never as a feature

    def duration_series(self, sid):
        """Time-varying modified duration series using lagged PIT par yields (or constant fallback)."""
        meta = TARGET_META.get(sid, {"kind": "rate_pct", "duration": 1.0, "tenor": 1.0})
        if meta["kind"] == "tr_index":
            return pd.Series(1.0, index=self.w.index)
        if sid in ("DGS2", "DGS10", "DGS30") and sid in self.w:
            return _par_mod_duration(self.w[sid].shift(1), meta["tenor"], meta["duration"])
        if sid == "T10Y2Y" and "DGS10" in self.w and "DGS2" in self.w:
            d10 = _par_mod_duration(self.w["DGS10"].shift(1), 10.0, 8.2)
            d2 = _par_mod_duration(self.w["DGS2"].shift(1), 2.0, 1.9)
            return (d10 - d2).clip(lower=1.0)
        if meta["kind"] == "spread_pct":
            base_y = self.w["DGS5"].shift(1) if "HY" in sid and "DGS5" in self.w else (
                self.w["DGS10"].shift(1) if "DGS10" in self.w else None)
            sp = self.w[sid].shift(1) if sid in self.w else None
            if base_y is not None and sp is not None:
                return _par_mod_duration(base_y + sp.clip(lower=0.0), meta["tenor"], meta["duration"])
        return pd.Series(float(meta["duration"]), index=self.w.index)

    def tc_series(self, sid):
        """Regime-dependent one-way bid-ask cost in return bp, scaled by lagged VIX stress."""
        meta = TARGET_META.get(sid, {"tc_bp": 0.0, "tc_cap": 2.0})
        base = float(meta["tc_bp"])
        cap = float(meta.get("tc_cap", 2.0))
        if "VIXCLS" not in self.w or base <= 0.0:
            return pd.Series(base, index=self.w.index)
        vix = self.w["VIXCLS"].shift(1).fillna(20.0)
        mult = (1.0 + ((vix - 20.0).clip(lower=0.0) / 20.0)).clip(lower=1.0, upper=cap)
        return base * mult

    def carry_series(self, sid, h):
        """Per-horizon carry/financing adjustment in return bp for a LONG-risk (-1 in yield/spread space) position,
        net of expected annualized default/downgrade drag for credit targets."""
        meta = TARGET_META.get(sid, {"kind": "rate_pct", "default_drag_bp": 0.0})
        if meta["kind"] == "tr_index":
            return pd.Series(0.0, index=self.w.index)
        lvl = self.w[sid].shift(1)  # lagged PIT level
        drag_bp = float(meta.get("default_drag_bp", 0.0)) * (h / 252.0)
        if meta["kind"] == "spread_pct":
            return (lvl * 100.0 * (h / 252.0) - drag_bp).fillna(0.0)
        if meta["kind"] == "spread_bp":
            return (lvl * (h / 252.0) - drag_bp).fillna(0.0)
        # 2s10s slope carry: long 10Y / short 2Y earns (DGS10 - DGS2)
        if sid == "T10Y2Y":
            return (lvl * 100.0 * (h / 252.0)).fillna(0.0)
        # Treasury yield vs overnight funding (SOFR fallback DFF)
        fund = self.w["SOFR"].combine_first(self.w["DFF"]).shift(1) if "SOFR" in self.w and "DFF" in self.w else 0.0
        return ((lvl - fund) * 100.0 * (h / 252.0)).fillna(0.0)

    def signal(self, spec):
        s = self.transform(spec["feature"], spec["transform"], spec["window"]) * spec["direction"]
        r = spec.get("regime")
        if r:
            g = self.transform(r["feature"], r["transform"], r["window"])
            s = s.where(g > r["threshold"] if r["op"] == ">" else g < r["threshold"])
        return s

    def split_info(self, spec):
        """IS/OOS boundary: uses fixed calendar OOS cutoff (`2021-01-01`) for long-history series (>=3y IS and
        >=1y OOS), falling back to 70/30 only for short-history feeds (DTCC CDS / FINRA TRACE)."""
        both = self.w[spec["target"]].notna() & self.transform(spec["feature"], spec["transform"], spec["window"]).notna()
        idx = both[both].index
        pre = idx[idx < OOS_CUTOFF_DATE]
        post = idx[idx >= OOS_CUTOFF_DATE]
        if len(pre) >= 750 and len(post) >= 250:
            return idx[0], post[0], "fixed_calendar_2021"
        return idx[0], idx[int(len(idx) * (1 - OOS_FRACTION))], "short_history_70_30"

    def split(self, spec):
        """Return (start, cut) timestamps for IS/OOS separation."""
        start, cut, _ = self.split_info(spec)
        return start, cut


def deflated_sharpe(pnl, h, n_trials=1):
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio: probability that true Sharpe > 0
    after adjusting for non-normality (skew/kurtosis), sample length, and multiple testing (n_trials)."""
    x = pd.Series(pnl).dropna()
    n = len(x)
    if n < 10 or x.std(ddof=1) == 0:
        return None
    sr = float(x.mean() / x.std(ddof=1))  # per-period Sharpe
    g3 = float(skew(x, bias=False)) if n > 2 else 0.0
    g4 = float(kurtosis(x, fisher=False, bias=False)) if n > 3 else 3.0  # Pearson kurtosis (normal = 3)
    nd = NormalDist()
    n_eff = max(1, int(n_trials))
    if n_eff <= 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = nd.inv_cdf(1.0 - 1.0 / n_eff)
        z2 = nd.inv_cdf(1.0 - 1.0 / (n_eff * math.e))
        sr_star = math.sqrt(1.0 / max(1, n - 1)) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
    denom_sq = max(1e-9, 1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * (sr ** 2))
    z = (sr - sr_star) * math.sqrt(max(1, n - 1)) / math.sqrt(denom_sq)
    return round(float(nd.cdf(z)), 4)


def _period_net_pnl(pos, dy, dur, carry_val, tc_val, is_tr):
    """Compute gross and net return bp for one vector of positions, including convexity and dynamic TC."""
    c_bp = 0.0 if is_tr else (-pos * carry_val)
    # Second-order par-bond convexity: long bond (pos=-1) gains +0.5*C*(dy)^2; short bond pays it
    conv_bp = 0.0 if is_tr else (-pos * 0.5 * dur * (dur + 1.0) * (dy ** 2) / 10000.0)
    gross_ret_bp = pos * dy * dur + conv_bp + c_bp
    turnover = pos.diff().abs().fillna(pos.abs())
    cost_bp = turnover * tc_val
    return gross_ret_bp - cost_bp, turnover, cost_bp


def _net_trade_series(sig, y, h, target_sid=None, carry=None, dur_s=None, tc_s=None):
    """Align non-overlapping signal/label pairs and compute gross bp P&L plus tradable net-of-cost return bp."""
    meta = TARGET_META.get(target_sid or "", {"kind": "rate_pct", "duration": 1.0, "tc_bp": 0.0})
    is_tr = meta["kind"] == "tr_index"
    df_dict = {"sig": sig, "y": y}
    df_dict["c"] = carry if carry is not None else pd.Series(0.0, index=sig.index)
    df_dict["dur"] = dur_s if dur_s is not None else pd.Series(float(meta["duration"]), index=sig.index)
    df_dict["tc"] = tc_s if tc_s is not None else pd.Series(float(meta["tc_bp"]), index=sig.index)
    d = pd.DataFrame(df_dict).dropna(subset=["sig", "y"])
    d_sub = d.iloc[::h]
    if d_sub.empty:
        empty = pd.Series(dtype=float)
        return d_sub, empty, empty, empty, empty
    pos = np.sign(d_sub["sig"])
    raw_pnl = pos * d_sub["y"]
    net_ret_bp, turnover, cost_bp = _period_net_pnl(pos, d_sub["y"], d_sub["dur"], d_sub["c"], d_sub["tc"], is_tr)
    return d_sub, raw_pnl, net_ret_bp, turnover, cost_bp


def _tranched_stats(sig, y, h, target_sid=None, carry=None, dur_s=None, tc_s=None):
    """Phase-invariant daily-tranched portfolio across all `h` holding cohorts + Newey-West HAC t-stat.
    Eliminates arbitrary start-date sensitivity from `iloc[::h]` subsampling."""
    meta = TARGET_META.get(target_sid or "", {"kind": "rate_pct", "duration": 1.0, "tc_bp": 0.0})
    is_tr = meta["kind"] == "tr_index"
    df_dict = {"sig": sig, "y": y}
    df_dict["c"] = carry if carry is not None else pd.Series(0.0, index=sig.index)
    df_dict["dur"] = dur_s if dur_s is not None else pd.Series(float(meta["duration"]), index=sig.index)
    df_dict["tc"] = tc_s if tc_s is not None else pd.Series(float(meta["tc_bp"]), index=sig.index)
    d = pd.DataFrame(df_dict).dropna(subset=["sig", "y"])
    if len(d) < max(20, 2 * h):
        return {"tranched_net_sharpe_ann": None, "hac_t": None, "tranched_mdd_bp": None}
    # Phase-averaged overlapping cohort net return (one cohort rebalanced every day -> 1/h of capital per cohort)
    cohort_rets = []
    cohort_sharpes = []
    ann = math.sqrt(252.0 / h)
    for offset in range(h):
        sub = d.iloc[offset::h]
        if len(sub) < 5:
            continue
        pos = np.sign(sub["sig"])
        net, _, _ = _period_net_pnl(pos, sub["y"], sub["dur"], sub["c"], sub["tc"], is_tr)
        cohort_rets.append(net)
        if net.std() > 0:
            cohort_sharpes.append(float(net.mean() / net.std() * ann))
    if not cohort_rets:
        return {"tranched_net_sharpe_ann": None, "hac_t": None, "tranched_mdd_bp": None}
    # Combine all cohorts onto daily grid: each day's h-day cohort return divided by h gives daily-scaled contribution
    all_net = pd.concat(cohort_rets).sort_index()
    hac = newey_west_t(all_net, max_lag=max(0, h - 1))
    # Average Sharpe across all h phases (exact phase-invariant expectation)
    tr_sh = round(float(np.mean(cohort_sharpes)), 2) if cohort_sharpes else None
    daily_eq = (all_net / float(h)).cumsum()
    tr_mdd = round(float((daily_eq - daily_eq.cummax()).min()), 1) if len(daily_eq) else 0.0
    return {"tranched_net_sharpe_ann": tr_sh, "hac_t": hac, "tranched_mdd_bp": tr_mdd}


def _stats(sig, y, h, min_n=20, target_sid=None, carry=None, dur_s=None, tc_s=None, n_trials=1):
    d, raw_pnl, net_pnl, turnover, cost_bp = _net_trade_series(
        sig, y, h, target_sid=target_sid, carry=carry, dur_s=dur_s, tc_s=tc_s)
    n = len(d)
    if n < min_n or d["sig"].std() == 0:
        return {"n": n, "ic": None, "t": None, "hit": None, "spread_bp": None,
                "sharpe_ann": None, "net_sharpe_ann": None, "tranched_net_sharpe_ann": None,
                "hac_t": None, "max_drawdown_bp": None}
    ic = float(spearmanr(d["sig"], d["y"])[0])
    t = ic * np.sqrt((n - 2) / max(1e-9, 1 - ic * ic))
    hit = float((np.sign(d["sig"]) == np.sign(d["y"])).mean())
    top, bot = d[d["sig"] > d["sig"].median()], d[d["sig"] <= d["sig"].median()]
    ann = math.sqrt(252.0 / h)
    per_yr = 252.0 / h
    gross_sh = float(raw_pnl.mean() / (raw_pnl.std() or 1.0) * ann)
    net_sh = float(net_pnl.mean() / (net_pnl.std() or 1.0) * ann)
    cum = net_pnl.cumsum()
    mdd_bp = float((cum - cum.cummax()).min()) if len(cum) else 0.0
    tr = _tranched_stats(sig, y, h, target_sid=target_sid, carry=carry, dur_s=dur_s, tc_s=tc_s)
    base_tc = float(TARGET_META.get(target_sid or "", {}).get("tc_bp", 0.0))
    avg_tc_mult = round(float(d["tc"].mean() / base_tc), 2) if base_tc > 0 else 1.0
    return {
        "n": n, "ic": round(ic, 4), "t": round(float(t), 2), "hit": round(hit, 3),
        "spread_bp": round(float(top["y"].mean() - bot["y"].mean()), 2),
        "sharpe_ann": round(gross_sh, 2),
        "net_sharpe_ann": round(net_sh, 2),
        "tranched_net_sharpe_ann": tr["tranched_net_sharpe_ann"],
        "hac_t": tr["hac_t"],
        "net_return_ann_pct": round(float(net_pnl.mean() * per_yr / 100.0), 2),
        "cost_drag_ann_bp": round(float(cost_bp.mean() * per_yr), 1),
        "avg_tc_stress_mult": avg_tc_mult,
        "turnover_ann": round(float(turnover.mean() * per_yr / 2.0), 2),
        "max_drawdown_bp": round(mdd_bp, 1),
        "tranched_mdd_bp": tr["tranched_mdd_bp"],
        "dsr": deflated_sharpe(net_pnl, h, n_trials=n_trials),
        "start": str(d.index[0].date()), "end": str(d.index[-1].date()),
    }


def regime_breakdown(frame, spec, start, end):
    """Break down realized net-of-cost Sharpe & hit rate across crisis vs calm and rising vs falling rate regimes."""
    h = spec["horizon"]
    sig = frame.signal(spec)[start:end]
    y = frame.target(spec["target"], h)[start:end]
    carry = frame.carry_series(spec["target"], h)[start:end]
    dur_s = frame.duration_series(spec["target"])[start:end]
    tc_s = frame.tc_series(spec["target"])[start:end]
    d, _, net_pnl, _, _ = _net_trade_series(sig, y, h, target_sid=spec["target"], carry=carry, dur_s=dur_s, tc_s=tc_s)
    if len(d) < 12:
        return {}
    ann = math.sqrt(252.0 / h)
    idx = d.index
    out = {}

    def _slice(name, mask):
        sub = net_pnl[mask.reindex(idx).fillna(False)]
        if len(sub) < 5:
            return
        sh = float(sub.mean() / (sub.std() or 1.0) * ann)
        out[name] = {"n": len(sub), "net_sharpe_ann": round(sh, 2), "hit": round(float((sub > 0).mean()), 3)}

    if "VIXCLS" in frame.w:
        vix = frame.w["VIXCLS"].shift(1)
        _slice("stress_vix_gt25", vix > 25.0)
        _slice("calm_vix_le25", vix <= 25.0)
    if "DGS10" in frame.w:
        r10_chg = frame.w["DGS10"].shift(1) - frame.w["DGS10"].shift(61)
        _slice("rising_rates_60d", r10_chg > 0.0)
        _slice("falling_rates_60d", r10_chg <= 0.0)
    return out


def cscv_pbo(frame, spec, start, end, n_blocks=6):
    """Probability of Backtest Overfitting (CSCV) across `n_blocks` chronological IS blocks over WINDOWS.
    Returns fraction of balanced train/test block splits where the IS-best window lands below median OOS."""
    h = spec["horizon"]
    y = frame.target(spec["target"], h)[start:end].rename("__y")
    carry = frame.carry_series(spec["target"], h)[start:end].rename("__c")
    dur_s = frame.duration_series(spec["target"])[start:end].rename("__d")
    tc_s = frame.tc_series(spec["target"])[start:end].rename("__tc")
    sig_df = pd.DataFrame({w: frame.signal({**spec, "window": w})[start:end] for w in WINDOWS})
    common = pd.concat([sig_df, y, carry, dur_s, tc_s], axis=1).dropna().iloc[::h]
    if len(common) < n_blocks * 4 or len(WINDOWS) < 2:
        return None
    meta = TARGET_META.get(spec["target"], {"kind": "rate_pct"})
    is_tr = meta["kind"] == "tr_index"
    cols = {}
    for w in WINDOWS:
        pos = np.sign(common[w])
        net, _, _ = _period_net_pnl(pos, common["__y"], common["__d"], common["__c"], common["__tc"], is_tr)
        cols[w] = net
    m = pd.DataFrame(cols).dropna()
    if len(m) < n_blocks * 4 or m.shape[1] < 2:
        return None
    blocks = np.array_split(m.values, n_blocks)
    half = n_blocks // 2
    overfit = 0
    total = 0
    for train_idx in itertools.combinations(range(n_blocks), half):
        test_idx = [i for i in range(n_blocks) if i not in train_idx]
        tr = np.vstack([blocks[i] for i in train_idx])
        te = np.vstack([blocks[i] for i in test_idx])
        tr_sh = tr.mean(axis=0) / np.where(tr.std(axis=0) > 0, tr.std(axis=0), 1.0)
        te_sh = te.mean(axis=0) / np.where(te.std(axis=0) > 0, te.std(axis=0), 1.0)
        best = int(np.argmax(tr_sh))
        rank = (te_sh <= te_sh[best]).mean()
        if rank <= 0.5:
            overfit += 1
        total += 1
    return round(overfit / total, 3) if total else None


def marginal_sharpe(frame, spec, others):
    """In-sample net Sharpe contribution of adding `spec` equal-weighted to `others` (approved/pending book)."""
    if not others:
        return None

    def _is_net(sp):
        h = sp["horizon"]
        start, cut = frame.split(sp)
        emb = cut - pd.tseries.offsets.BDay(h)
        _, _, net, _, _ = _net_trade_series(
            frame.signal(sp)[start:emb], frame.target(sp["target"], h)[start:emb],
            h, target_sid=sp["target"], carry=frame.carry_series(sp["target"], h)[start:emb],
            dur_s=frame.duration_series(sp["target"])[start:emb],
            tc_s=frame.tc_series(sp["target"])[start:emb],
        )
        return net / (net.std() or 1.0)

    cand = _is_net(spec)
    book = [_is_net(o) for o in others]
    df_b = pd.concat(book, axis=1).mean(axis=1).dropna()
    j = pd.concat([df_b.rename("book"), cand.rename("cand")], axis=1).dropna()
    if len(j) < 15:
        return None
    sh = lambda s: float(s.mean() / (s.std() or 1.0) * math.sqrt(252.0 / spec["horizon"]))
    combined = (j["book"] * len(others) + j["cand"]) / (len(others) + 1)
    return round(sh(combined) - sh(j["book"]), 3)


def backtest(frame, spec, sample, n_trials=1):
    """sample='is' or 'oos'. The signal is direction-signed, so a positive IC supports the hypothesis."""
    h = spec["horizon"]
    sig, y = frame.signal(spec), frame.target(spec["target"], h)
    carry = frame.carry_series(spec["target"], h)
    dur_s = frame.duration_series(spec["target"])
    tc_s = frame.tc_series(spec["target"])
    start, cut, split_mode = frame.split_info(spec)
    if sample == "is":
        emb = cut - pd.tseries.offsets.BDay(h)  # embargo: IS labels must not peek past the cut
        return {
            **_stats(sig[start:emb], y[start:emb], h, target_sid=spec["target"],
                     carry=carry[start:emb], dur_s=dur_s[start:emb], tc_s=tc_s[start:emb], n_trials=n_trials),
            "split_mode": split_mode,
            "pub_lag_bdays": pub_lag(spec["feature"]),
            "walk_forward": walk_forward(frame, spec, start, emb),
            "pbo": cscv_pbo(frame, spec, start, emb),
            "regimes": regime_breakdown(frame, spec, start, emb),
        }
    return {
        **_stats(sig[cut:], y[cut:], h, target_sid=spec["target"],
                 carry=carry[cut:], dur_s=dur_s[cut:], tc_s=tc_s[cut:], n_trials=n_trials),
        "split_mode": split_mode,
        "pub_lag_bdays": pub_lag(spec["feature"]),
        "regimes": regime_breakdown(frame, spec, cut, frame.w.index[-1]),
    }


def walk_forward(frame, spec, start, end):
    """Anchored walk-forward optimisation inside the in-sample segment only (the holdout is never touched).
    Each fold picks the feature window with the best IC on all data before it (embargoed by the horizon),
    then trades the next block with it. Reports the pooled out-of-fold result of that whole procedure."""
    h, emb = spec["horizon"], pd.tseries.offsets.BDay(spec["horizon"])
    y = frame.target(spec["target"], h)[start:end]
    carry = frame.carry_series(spec["target"], h)[start:end]
    dur_s = frame.duration_series(spec["target"])[start:end]
    tc_s = frame.tc_series(spec["target"])[start:end]
    sigs = {w: frame.signal({**spec, "window": w})[start:end] for w in WINDOWS}
    idx = y.dropna().index
    if len(idx) < (WF_FOLDS + 1) * 8 * h:  # at least 8 non-overlapping samples per fold
        return {"folds": 0, "note": "too little in-sample history for walk-forward at this horizon"}
    blocks = np.array_split(np.arange(len(idx)), WF_FOLDS + 1)
    folds, pooled = [], []
    for b in blocks[1:]:
        t0, t1 = idx[b[0]], idx[b[-1]]
        ic = lambda w: _stats(sigs[w][:t0 - emb], y[:t0 - emb], h)["ic"]
        best = max(WINDOWS, key=lambda w: ic(w) if ic(w) is not None else -9)
        st = _stats(sigs[best][t0:t1], y[t0:t1], h, min_n=8, target_sid=spec["target"],
                    carry=carry[t0:t1], dur_s=dur_s[t0:t1], tc_s=tc_s[t0:t1])
        folds.append({"test_start": str(t0.date()), "window": best, "ic": st["ic"],
                      "net_sharpe_ann": st.get("net_sharpe_ann"), "n": st["n"]})
        pooled.append(pd.concat([sigs[best][t0:t1], y[t0:t1], carry[t0:t1], dur_s[t0:t1], tc_s[t0:t1]], axis=1))
    cat = pd.concat(pooled)
    p = _stats(cat.iloc[:, 0], cat.iloc[:, 1], h, target_sid=spec["target"],
               carry=cat.iloc[:, 2], dur_s=cat.iloc[:, 3], tc_s=cat.iloc[:, 4])
    ics = [f["ic"] for f in folds if f["ic"] is not None]
    return {"folds": len(folds), "pooled_ic": p["ic"], "pooled_t": p["t"],
            "pooled_sharpe_ann": p.get("sharpe_ann"), "pooled_net_sharpe_ann": p.get("net_sharpe_ann"),
            "pct_folds_positive": round(sum(i > 0 for i in ics) / len(ics), 2) if ics else None, "by_fold": folds}


def hurdle(n_trials):
    """Bonferroni-deflated two-sided t hurdle given every IS look logged in the registry."""
    return round(NormalDist().inv_cdf(1 - ALPHA / (2 * max(1, n_trials))), 2)


def redundancy(frame, spec, others):
    """Max |corr| of this signal with already-approved signals (marginal-contribution proxy)."""
    s, best = frame.signal(spec), 0.0
    for o in others:
        c = pd.concat([s, frame.signal(o)], axis=1).dropna()
        if len(c) > 50:
            best = max(best, abs(float(c.corr().iloc[0, 1])))
    return round(best, 3)


def same_signal(frame, spec, others, threshold=0.95):
    """Earlier holdout submission on the same target whose signal is (anti-)correlated >= threshold.
    Catches an always-true regime filter, a nudged threshold or a flipped direction getting a second holdout look."""
    s = frame.signal(spec)
    for o in others:
        if o["target"] == spec["target"]:
            c = pd.concat([s, frame.signal(o)], axis=1).dropna()
            if len(c) > 50 and abs(float(c.corr().iloc[0, 1])) >= threshold:
                return o
    return None


HOLDOUT_GATES = ("oos_sample_size", "oos_same_sign", "oos_t_above_1.5", "oos_net_sharpe_positive")


def researcher_view(gates, promoted):
    """What the researcher may learn from a submission: in-sample gates and one promoted / not-promoted bit.
    The holdout gates (sign, t, sample size, net Sharpe) and veto-vs-gate-failure stay with the evaluator and reviewer."""
    return {"in_sample_gates": {k: v for k, v in (gates or {}).items() if k not in HOLDOUT_GATES},
            "result": "promoted_to_human_review" if promoted else "not_promoted"}


def evaluate(frame, spec, n_trials, approved_specs):
    """Hard statistical & net-of-cost gates. LLM evaluator can veto a pass, never promote a fail."""
    is_, oos = backtest(frame, spec, "is", n_trials=n_trials), backtest(frame, spec, "oos", n_trials=n_trials)
    hur = hurdle(n_trials)
    tr_ok = (oos.get("tranched_net_sharpe_ann") is None) or (oos["tranched_net_sharpe_ann"] > 0)
    gates = {
        "is_significant_after_deflation": is_["t"] is not None and is_["t"] >= hur,
        # walk-forward: re-optimised out-of-fold IS performance must hold up; fails closed when history is too short
        "walk_forward_holds": is_["walk_forward"].get("folds", 0) > 0
            and (is_["walk_forward"]["pooled_t"] or 0) > 0 and (is_["walk_forward"]["pct_folds_positive"] or 0) >= 0.6,
        "oos_sample_size": oos["n"] >= 20,
        "oos_same_sign": oos["ic"] is not None and oos["ic"] > 0,
        "oos_t_above_1.5": oos["t"] is not None and oos["t"] >= 1.5,
        # Require positive OOS net Sharpe on BOTH non-overlapping and phase-invariant tranched portfolios
        "oos_net_sharpe_positive": (oos.get("net_sharpe_ann") is not None and oos["net_sharpe_ann"] > 0 and tr_ok),
        "not_redundant": redundancy(frame, spec, approved_specs) < 0.7,
    }
    return {
        "is": is_, "oos": oos, "hurdle_t": hur, "n_trials": n_trials,
        "dsr_is": is_.get("dsr"), "dsr_oos": oos.get("dsr"), "pbo": is_.get("pbo"),
        "marginal_sharpe_delta": marginal_sharpe(frame, spec, approved_specs),
        "gates": gates, "pass": all(gates.values()),
    }


def thompson(trials, k=3, seed=None):
    """Thompson sampling over hypothesis families: Beta(1+IS-hits, 1+misses). Steers compute to productive veins."""
    rng = random.Random(seed)
    stats = {}
    for t in trials:
        a, b = stats.get(t["family"], (1, 1))
        ok = (json.loads(t["is_stats"] or "{}").get("t") or 0) >= 2.0
        stats[t["family"]] = (a + ok, b + (not ok))
    feats = sorted({FAMILY[f] for f in FEATURES})
    for f in feats:
        for tg in TARGETS:
            stats.setdefault(f"{f}->{tg}", (1, 1))
    draws = sorted(((rng.betavariate(a, b), fam, a, b) for fam, (a, b) in stats.items()), reverse=True)
    return [{"family": fam, "posterior_mean": round(a / (a + b), 3), "tries": a + b - 2} for _, fam, a, b in draws[:k]]
