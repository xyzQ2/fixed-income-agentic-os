"""Hypothesis DSL, point-in-time backtest, holdout evaluation, trial-count deflation, family allocator.

The LLM never writes code: a hypothesis is a JSON spec validated against whitelists below.
Holdout discipline: in-sample (IS) stats are visible to the researcher; out-of-sample (OOS) is
computed once per spec by the evaluator and only a pass/fail reason goes back to the researcher.
"""
import hashlib, json, random
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .credit import COUNT_SERIES, CREDIT_DESC, FINRA_FEATURES
from .data import EDGAR_DESC, FRED
from .etf import ETF_DESC

FINRA_DESC = json.loads(FINRA_FEATURES.read_text()) if FINRA_FEATURES.exists() else {}  # set at FINRA ingest
FEATURES = {**FRED, **EDGAR_DESC, **CREDIT_DESC, **ETF_DESC, **FINRA_DESC}
COUNTS = set(EDGAR_DESC) | COUNT_SERIES  # event counts, lagged at ingest
FRED_IDS = list(FRED)
TARGETS = ["DGS2", "DGS10", "DGS30", "T10Y2Y", "BAA10Y", "AAA10Y", "BAMLC0A0CM", "BAMLC0A3CA", "BAMLC0A4CBBB",
           "BAMLH0A0HYM2", "CDX_IG_5Y"]
TRANSFORMS = {"level_z": "rolling z-score of level over window",
              "change": "change over window (bp for rates/spreads, count-sum for EDGAR series)",
              "change_z": "z-score of window-change vs its own 1y history"}
WINDOWS = [5, 20, 60, 120, 250]
HORIZONS = [5, 10, 20, 60]
OPS = [">", "<"]
FAMILY = {"DGS1": "rates", "DGS5": "rates", "ETF_IG_FLOW_SPDR": "etf_flow", "ETF_HY_FLOW_SPDR": "etf_flow", "DGS2": "rates", "DGS10": "rates", "DGS30": "rates", "DFF": "policy", "T10Y2Y": "curve",
          "T10Y3M": "curve", "T10YIE": "inflation", "VIXCLS": "vol", "BAA10Y": "credit", "AAA10Y": "credit",
          "BAMLC0A0CM": "credit", "BAMLH0A0HYM2": "credit", "BAMLC0A3CA": "credit", "BAMLC0A4CBBB": "credit",
          "SP500": "equity", "CORR_SPX_IG_60": "equity", "NFCI": "macro", "ICSA": "macro", "DCOILWTICO": "commodity",
          "CDX_IG_5Y": "cds", "CDX_HY_PX": "cds", "CDX_CASH_BASIS": "cds", "CDX_IG_VOL": "cds_flow",
          "CDX_HY_VOL": "cds_flow", "SNCDS_VOL": "cds_flow", "REG_FINREG": "regulatory",
          **{k: "filings" for k in EDGAR_DESC}, **{k: "trace" for k in FINRA_DESC}}
WF_FOLDS = 5  # anchored walk-forward folds inside the in-sample segment
OOS_FRACTION = 0.3
ALPHA = 0.05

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
        x = self.w[sid] * (100.0 if "%" in FEATURES[sid] else 1.0)  # bp
        return x.shift(-h) - x  # forward change; only used as label, never as a feature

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


def _stats(sig, y, h, min_n=20):
    d = pd.concat([sig, y], axis=1).dropna()
    d = d.iloc[::h]  # non-overlapping samples: no overlap-inflated t-stats
    n = len(d)
    if n < min_n or d.iloc[:, 0].std() == 0:
        return {"n": n, "ic": None, "t": None, "hit": None, "spread_bp": None}
    ic = float(spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0])
    t = ic * np.sqrt((n - 2) / max(1e-9, 1 - ic * ic))
    hit = float((np.sign(d.iloc[:, 0]) == np.sign(d.iloc[:, 1])).mean())
    top, bot = d[d.iloc[:, 0] > d.iloc[:, 0].median()], d[d.iloc[:, 0] <= d.iloc[:, 0].median()]
    pnl = np.sign(d.iloc[:, 0]) * d.iloc[:, 1]  # trade: position = sign of signal, P&L in bp of target move
    return {"n": n, "ic": round(ic, 4), "t": round(float(t), 2), "hit": round(hit, 3),
            "spread_bp": round(float(top.iloc[:, 1].mean() - bot.iloc[:, 1].mean()), 2),
            "sharpe_ann": round(float(pnl.mean() / (pnl.std() or 1) * np.sqrt(252 / h)), 2),
            "start": str(d.index[0].date()), "end": str(d.index[-1].date())}


def backtest(frame, spec, sample):
    """sample='is' or 'oos'. The signal is direction-signed, so a positive IC supports the hypothesis."""
    h = spec["horizon"]
    sig, y = frame.signal(spec), frame.target(spec["target"], h)
    start, cut = frame.split(spec)
    if sample == "is":
        emb = cut - pd.tseries.offsets.BDay(h)  # embargo: IS labels must not peek past the cut
        return {**_stats(sig[start:emb], y[start:emb], h), "walk_forward": walk_forward(frame, spec, start, emb)}
    return _stats(sig[cut:], y[cut:], h)


def walk_forward(frame, spec, start, end):
    """Anchored walk-forward optimisation inside the in-sample segment only (the holdout is never touched).
    Each fold picks the feature window with the best IC on all data before it (embargoed by the horizon),
    then trades the next block with it. Reports the pooled out-of-fold result of that whole procedure."""
    h, emb = spec["horizon"], pd.tseries.offsets.BDay(spec["horizon"])
    y = frame.target(spec["target"], h)[start:end]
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
        st = _stats(sigs[best][t0:t1], y[t0:t1], h, min_n=8)
        folds.append({"test_start": str(t0.date()), "window": best, "ic": st["ic"], "n": st["n"]})
        pooled.append(pd.concat([sigs[best][t0:t1], y[t0:t1]], axis=1))
    p = _stats(*(lambda d: (d.iloc[:, 0], d.iloc[:, 1]))(pd.concat(pooled)), h)
    ics = [f["ic"] for f in folds if f["ic"] is not None]
    return {"folds": len(folds), "pooled_ic": p["ic"], "pooled_t": p["t"], "pooled_sharpe_ann": p.get("sharpe_ann"),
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


HOLDOUT_GATES = ("oos_sample_size", "oos_same_sign", "oos_t_above_1.5")


def researcher_view(gates, promoted):
    """What the researcher may learn from a submission: in-sample gates and one promoted / not-promoted bit.
    The holdout gates (sign, t, sample size) and veto-vs-gate-failure stay with the evaluator and the reviewer."""
    return {"in_sample_gates": {k: v for k, v in (gates or {}).items() if k not in HOLDOUT_GATES},
            "result": "promoted_to_human_review" if promoted else "not_promoted"}


def evaluate(frame, spec, n_trials, approved_specs):
    """Hard statistical gates. LLM evaluator can veto a pass, never promote a fail."""
    is_, oos = backtest(frame, spec, "is"), backtest(frame, spec, "oos")
    hur = hurdle(n_trials)
    gates = {
        "is_significant_after_deflation": is_["t"] is not None and is_["t"] >= hur,
        # walk-forward: re-optimised out-of-fold IS performance must hold up; fails closed when history is too short
        "walk_forward_holds": is_["walk_forward"].get("folds", 0) > 0
            and (is_["walk_forward"]["pooled_t"] or 0) > 0 and (is_["walk_forward"]["pct_folds_positive"] or 0) >= 0.6,
        "oos_sample_size": oos["n"] >= 20,
        "oos_same_sign": oos["ic"] is not None and oos["ic"] > 0,
        "oos_t_above_1.5": oos["t"] is not None and oos["t"] >= 1.5,
        "not_redundant": redundancy(frame, spec, approved_specs) < 0.7,
    }
    return {"is": is_, "oos": oos, "hurdle_t": hur, "n_trials": n_trials, "gates": gates, "pass": all(gates.values())}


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
