"""Hypothesis DSL, point-in-time backtest, holdout evaluation, trial-count deflation, family allocator.

The LLM never writes code: a hypothesis is a JSON spec validated against whitelists below.
Holdout discipline: in-sample (IS) stats are visible to the researcher; out-of-sample (OOS) is
computed once per spec by the evaluator and only a pass/fail reason goes back to the researcher.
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
ALPHA = 0.05

# Tradable economics per target: kind, modified duration, and realistic one-way bid-ask cost in return bp.
TARGET_META = {
    "DGS2": {"kind": "rate_pct", "duration": 1.9, "tc_bp": 1.5},
    "DGS10": {"kind": "rate_pct", "duration": 8.2, "tc_bp": 2.5},
    "DGS30": {"kind": "rate_pct", "duration": 16.5, "tc_bp": 4.0},
    "T10Y2Y": {"kind": "rate_pct", "duration": 6.3, "tc_bp": 3.0},
    "BAA10Y": {"kind": "spread_pct", "duration": 7.0, "tc_bp": 20.0},
    "AAA10Y": {"kind": "spread_pct", "duration": 8.0, "tc_bp": 15.0},
    "BAMLC0A0CM": {"kind": "spread_pct", "duration": 7.0, "tc_bp": 18.0},
    "BAMLC0A3CA": {"kind": "spread_pct", "duration": 7.2, "tc_bp": 16.0},
    "BAMLC0A4CBBB": {"kind": "spread_pct", "duration": 6.8, "tc_bp": 20.0},
    "BAMLH0A0HYM2": {"kind": "spread_pct", "duration": 3.8, "tc_bp": 35.0},
    "BAMLH0A1HYBB": {"kind": "spread_pct", "duration": 4.1, "tc_bp": 28.0},
    "BAMLH0A2HYB": {"kind": "spread_pct", "duration": 3.6, "tc_bp": 40.0},
    "BAMLH0A3HYC": {"kind": "spread_pct", "duration": 3.0, "tc_bp": 60.0},
    "HY_CCC_BB_SPREAD": {"kind": "spread_pct", "duration": 3.5, "tc_bp": 45.0},
    "HY_IG_OAS_SPREAD": {"kind": "spread_pct", "duration": 4.5, "tc_bp": 25.0},
    "CDX_IG_5Y": {"kind": "spread_bp", "duration": 4.5, "tc_bp": 3.0},
    "SOFR_SPREAD_10Y": {"kind": "spread_bp", "duration": 8.0, "tc_bp": 3.0},
    "ETF_HY_XS_UST": {"kind": "tr_index", "duration": 1.0, "tc_bp": 4.0},
    "ETF_IG_XS_UST": {"kind": "tr_index", "duration": 1.0, "tc_bp": 3.0},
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
    # Exact types and no unknown keys: 60.0, True or an extra key would otherwise give the same
    # hypothesis a new spec_hash and a second look at the holdout.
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


class Frame:
    """Business-day panel of all series. Loaded once per cycle."""

    def __init__(self, store):
        df = pd.DataFrame(store.q("SELECT sid, date, value FROM series"))
        w = df.pivot(index="date", columns="sid", values="value")
        w.index = pd.to_datetime(w.index)
        w = w.reindex(pd.bdate_range(w.index.min(), w.index.max()))
        w = w.reindex(columns=sorted(set(w.columns) | set(FEATURES) | set(TARGETS)))  # not-yet-ingested -> empty
        self.w = w.ffill(limit=5)  # holidays only; never fill long gaps

    def transform(self, sid, kind, window):
        # FRED publishes a day's close the next morning, so a feature dated t may use data through t-1 only.
        # Event counts are already lagged one business day at ingest.
        x = self.w[sid] if sid in COUNTS else self.w[sid].shift(1)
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

    def carry_series(self, sid, h):
        """Per-horizon carry/financing adjustment in return bp for a LONG-risk (-1 in yield/spread space) position."""
        meta = TARGET_META.get(sid, {"kind": "rate_pct"})
        if meta["kind"] == "tr_index":
            return pd.Series(0.0, index=self.w.index)
        lvl = self.w[sid].shift(1)  # lagged PIT level
        if meta["kind"] == "spread_pct":
            return (lvl * 100.0 * (h / 252.0)).fillna(0.0)
        if meta["kind"] == "spread_bp":
            return (lvl * (h / 252.0)).fillna(0.0)
        # Treasury yield vs overnight funding (SOFR fallback DFF)
        if sid == "T10Y2Y":
            return pd.Series(0.0, index=self.w.index)
        fund = self.w["SOFR"].combine_first(self.w["DFF"]).shift(1) if "SOFR" in self.w and "DFF" in self.w else 0.0
        return ((lvl - fund) * 100.0 * (h / 252.0)).fillna(0.0)

    def signal(self, spec):
        s = self.transform(spec["feature"], spec["transform"], spec["window"]) * spec["direction"]
        r = spec.get("regime")
        if r:
            g = self.transform(r["feature"], r["transform"], r["window"])
            s = s.where(g > r["threshold"] if r["op"] == ">" else g < r["threshold"])
        return s

    def split(self, spec):
        """IS/OOS boundary on the joint history of feature and target (embargo applied in backtest)."""
        both = self.w[spec["target"]].notna() & self.transform(spec["feature"], spec["transform"], spec["window"]).notna()
        idx = both[both].index
        return idx[0], idx[int(len(idx) * (1 - OOS_FRACTION))]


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
    # Expected max per-period Sharpe under null across N trials (using variance proxy of trial SRs = 1/(n-1))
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


def _net_trade_series(sig, y, h, target_sid=None, carry=None):
    """Align non-overlapping signal/label pairs and compute gross bp P&L plus tradable net-of-cost return bp."""
    cols = [sig, y] + ([carry] if carry is not None else [])
    d = pd.concat(cols, axis=1).dropna(subset=[sig.name if sig.name is not None else 0, y.name if y.name is not None else 1])
    d = d.iloc[::h]
    if d.empty:
        return d, pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)
    pos = np.sign(d.iloc[:, 0])
    raw_pnl = pos * d.iloc[:, 1]
    meta = TARGET_META.get(target_sid or "", {"kind": "rate_pct", "duration": 1.0, "tc_bp": 0.0})
    dur = float(meta["duration"])
    tc_bp = float(meta["tc_bp"])
    c_bp = (-pos * d.iloc[:, 2]) if carry is not None else 0.0  # pos=+1 (short bond/credit) pays carry; pos=-1 earns carry
    if meta["kind"] == "tr_index":
        c_bp = 0.0
    gross_ret_bp = pos * d.iloc[:, 1] * dur + c_bp
    turnover = pos.diff().abs().fillna(pos.abs())
    cost_bp = turnover * tc_bp
    net_ret_bp = gross_ret_bp - cost_bp
    return d, raw_pnl, net_ret_bp, turnover


def _stats(sig, y, h, min_n=20, target_sid=None, carry=None, n_trials=1):
    d, raw_pnl, net_pnl, turnover = _net_trade_series(sig, y, h, target_sid=target_sid, carry=carry)
    n = len(d)
    if n < min_n or d.iloc[:, 0].std() == 0:
        return {"n": n, "ic": None, "t": None, "hit": None, "spread_bp": None,
                "sharpe_ann": None, "net_sharpe_ann": None, "max_drawdown_bp": None}
    ic = float(spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0])
    t = ic * np.sqrt((n - 2) / max(1e-9, 1 - ic * ic))
    hit = float((np.sign(d.iloc[:, 0]) == np.sign(d.iloc[:, 1])).mean())
    top, bot = d[d.iloc[:, 0] > d.iloc[:, 0].median()], d[d.iloc[:, 0] <= d.iloc[:, 0].median()]
    ann = math.sqrt(252.0 / h)
    per_yr = 252.0 / h
    gross_sh = float(raw_pnl.mean() / (raw_pnl.std() or 1.0) * ann)
    net_sh = float(net_pnl.mean() / (net_pnl.std() or 1.0) * ann)
    cum = net_pnl.cumsum()
    mdd_bp = float((cum - cum.cummax()).min()) if len(cum) else 0.0
    tc_bp = float(TARGET_META.get(target_sid or "", {}).get("tc_bp", 0.0))
    return {
        "n": n, "ic": round(ic, 4), "t": round(float(t), 2), "hit": round(hit, 3),
        "spread_bp": round(float(top.iloc[:, 1].mean() - bot.iloc[:, 1].mean()), 2),
        "sharpe_ann": round(gross_sh, 2),
        "net_sharpe_ann": round(net_sh, 2),
        "net_return_ann_pct": round(float(net_pnl.mean() * per_yr / 100.0), 2),
        "cost_drag_ann_bp": round(float(turnover.mean() * tc_bp * per_yr), 1),
        "turnover_ann": round(float(turnover.mean() * per_yr / 2.0), 2),
        "max_drawdown_bp": round(mdd_bp, 1),
        "dsr": deflated_sharpe(net_pnl, h, n_trials=n_trials),
        "start": str(d.index[0].date()), "end": str(d.index[-1].date()),
    }


def regime_breakdown(frame, spec, start, end):
    """Break down realized net-of-cost Sharpe & hit rate across crisis vs calm and rising vs falling rate regimes."""
    h = spec["horizon"]
    sig = frame.signal(spec)[start:end]
    y = frame.target(spec["target"], h)[start:end]
    carry = frame.carry_series(spec["target"], h)[start:end]
    d, _, net_pnl, _ = _net_trade_series(sig, y, h, target_sid=spec["target"], carry=carry)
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
    sig_df = pd.DataFrame({w: frame.signal({**spec, "window": w})[start:end] for w in WINDOWS})
    # Align all candidate windows onto the exact same non-overlapping h-day date grid before slicing
    common = pd.concat([sig_df, y, carry], axis=1).dropna().iloc[::h]
    if len(common) < n_blocks * 4 or len(WINDOWS) < 2:
        return None
    meta = TARGET_META.get(spec["target"], {"kind": "rate_pct", "duration": 1.0, "tc_bp": 0.0})
    dur, tc_bp = float(meta["duration"]), float(meta["tc_bp"])
    cols = {}
    for w in WINDOWS:
        pos = np.sign(common[w])
        c_bp = 0.0 if meta["kind"] == "tr_index" else (-pos * common["__c"])
        turnover = pos.diff().abs().fillna(pos.abs())
        cols[w] = pos * common["__y"] * dur + c_bp - turnover * tc_bp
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
        # Relative rank of IS winner on complementary test blocks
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
        _, _, net, _ = _net_trade_series(
            frame.signal(sp)[start:emb], frame.target(sp["target"], h)[start:emb],
            h, target_sid=sp["target"], carry=frame.carry_series(sp["target"], h)[start:emb],
        )
        return net / (net.std() or 1.0)  # vol-normalized daily/period contribution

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
    start, cut = frame.split(spec)
    if sample == "is":
        emb = cut - pd.tseries.offsets.BDay(h)  # embargo: IS labels must not peek past the cut
        return {
            **_stats(sig[start:emb], y[start:emb], h, target_sid=spec["target"], carry=carry[start:emb], n_trials=n_trials),
            "walk_forward": walk_forward(frame, spec, start, emb),
            "pbo": cscv_pbo(frame, spec, start, emb),
            "regimes": regime_breakdown(frame, spec, start, emb),
        }
    return {
        **_stats(sig[cut:], y[cut:], h, target_sid=spec["target"], carry=carry[cut:], n_trials=n_trials),
        "regimes": regime_breakdown(frame, spec, cut, frame.w.index[-1]),
    }


def walk_forward(frame, spec, start, end):
    """Anchored walk-forward optimisation inside the in-sample segment only (the holdout is never touched).
    Each fold picks the feature window with the best IC on all data before it (embargoed by the horizon),
    then trades the next block with it. Reports the pooled out-of-fold result of that whole procedure."""
    h, emb = spec["horizon"], pd.tseries.offsets.BDay(spec["horizon"])
    y = frame.target(spec["target"], h)[start:end]
    carry = frame.carry_series(spec["target"], h)[start:end]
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
        st = _stats(sigs[best][t0:t1], y[t0:t1], h, min_n=8, target_sid=spec["target"], carry=carry[t0:t1])
        folds.append({"test_start": str(t0.date()), "window": best, "ic": st["ic"],
                      "net_sharpe_ann": st.get("net_sharpe_ann"), "n": st["n"]})
        pooled.append(pd.concat([sigs[best][t0:t1], y[t0:t1], carry[t0:t1]], axis=1))
    cat = pd.concat(pooled)
    p = _stats(cat.iloc[:, 0], cat.iloc[:, 1], h, target_sid=spec["target"], carry=cat.iloc[:, 2])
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
    gates = {
        "is_significant_after_deflation": is_["t"] is not None and is_["t"] >= hur,
        # walk-forward: re-optimised out-of-fold IS performance must hold up; fails closed when history is too short
        "walk_forward_holds": is_["walk_forward"].get("folds", 0) > 0
            and (is_["walk_forward"]["pooled_t"] or 0) > 0 and (is_["walk_forward"]["pct_folds_positive"] or 0) >= 0.6,
        "oos_sample_size": oos["n"] >= 20,
        "oos_same_sign": oos["ic"] is not None and oos["ic"] > 0,
        "oos_t_above_1.5": oos["t"] is not None and oos["t"] >= 1.5,
        "oos_net_sharpe_positive": oos.get("net_sharpe_ann") is not None and oos["net_sharpe_ann"] > 0,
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
