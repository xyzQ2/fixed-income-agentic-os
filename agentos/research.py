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

CARRY_ROLL_DESC = {
    "CARRY_UST_2Y": "2Y UST minus Fed Funds rate % (2Y carry vs overnight funding)",
    "CARRY_UST_10Y": "10Y UST minus Fed Funds rate % (10Y carry vs overnight funding)",
    "ROLL_2S5S": "5Y minus 2Y UST slope % (belly roll-down)",
    "ROLL_5S10S": "10Y minus 5Y UST slope % (5s10s roll-down)",
    "ROLL_10S30S": "30Y minus 10Y UST slope % (long-end roll-down)",
    "UST_FLY_2_5_10": "2*DGS5 - DGS2 - DGS10 % (2s5s10s belly butterfly curvature)",
    # Front-end steepeners vs belly/long flatteners & DV01-neutral curve boxes
    "T3Y1Y": "3Y minus 1Y UST slope % (1s3s front-end steepener/flattener)",
    "T5Y2Y": "5Y minus 2Y UST slope % (2s5s front-end steepener/flattener)",
    "T5Y3Y": "5Y minus 3Y UST slope % (3s5s front-end steepener/flattener)",
    "T7Y5Y": "7Y minus 5Y UST slope % (5s7s belly steepener/flattener)",
    "T10Y5Y": "10Y minus 5Y UST slope % (5s10s belly-to-long steepener/flattener)",
    "BOX_2S5S_5S10S": "(5Y-2Y) minus (10Y-5Y) UST box % (2s5s steepener vs 5s10s flattener = 2*5Y - 2Y - 10Y)",
    "BOX_1S3S_5S10S": "(3Y-1Y) minus (10Y-5Y) UST box % (1s3s steepener vs 5s10s flattener)",
    "BOX_3S5S_5S7S": "(5Y-3Y) minus (7Y-5Y) UST box % (3s5s steepener vs 5s7s flattener = 2*5Y - 3Y - 7Y)",
    # Ex-ante PIT annualized Carry + Roll-Down Decay (bp/yr per DV01 unit, positive = steepener/box earns decay)
    "CR_DECAY_1S3S": "Ex-ante PIT carry + roll-down decay of 1s3s steepener (bp/yr per DV01)",
    "CR_DECAY_2S5S": "Ex-ante PIT carry + roll-down decay of 2s5s steepener (bp/yr per DV01)",
    "CR_DECAY_3S5S": "Ex-ante PIT carry + roll-down decay of 3s5s steepener (bp/yr per DV01)",
    "CR_DECAY_5S7S": "Ex-ante PIT carry + roll-down decay of 5s7s flattener (bp/yr per DV01)",
    "CR_DECAY_5S10S": "Ex-ante PIT carry + roll-down decay of 5s10s flattener (bp/yr per DV01)",
    "CR_DECAY_2S10S": "Ex-ante PIT carry + roll-down decay of DV01-neutral 2s10s flattener (bp/yr per DV01)",
    "CR_DECAY_BOX_2S5S_5S10S": "Ex-ante PIT carry + roll-down decay of 2s5s steepener vs 5s10s flattener box (bp/yr per DV01)",
    "CR_DECAY_BOX_1S3S_5S10S": "Ex-ante PIT carry + roll-down decay of 1s3s steepener vs 5s10s flattener box (bp/yr per DV01)",
    "CR_DECAY_BOX_3S5S_5S7S": "Ex-ante PIT carry + roll-down decay of 3s5s steepener vs 5s7s flattener box (bp/yr per DV01)",
}
FINRA_DESC = json.loads(FINRA_FEATURES.read_text()) if FINRA_FEATURES.exists() else {}  # set at FINRA ingest
FEATURES = {**FRED, **EDGAR_DESC, **CREDIT_DESC, **ETF_DESC, **RATES_DESC, **CARRY_ROLL_DESC, **FINRA_DESC}
COUNTS = set(EDGAR_DESC) | COUNT_SERIES  # event counts, lagged at ingest
FRED_IDS = list(FRED)
TARGETS = [
    "DGS2", "DGS10", "DGS30", "T10Y2Y",
    "T3Y1Y", "T5Y2Y", "T5Y3Y", "T7Y5Y", "T10Y5Y",
    "BOX_2S5S_5S10S", "BOX_1S3S_5S10S", "BOX_3S5S_5S7S",
    "BAA10Y", "AAA10Y",
    "BAMLC0A0CM", "BAMLC0A3CA", "BAMLC0A4CBBB",
    "BAMLH0A0HYM2", "BAMLH0A1HYBB", "BAMLH0A2HYB", "BAMLH0A3HYC",
    "HY_CCC_BB_SPREAD", "HY_IG_OAS_SPREAD",
    "CDX_IG_5Y", "SOFR_SPREAD_10Y",
    "ETF_HY_XS_UST", "ETF_IG_XS_UST",
    "ETF_IG_CURVE_2S5S_5S10S", "ETF_IG_CURVE_5S10S_LONG",
    "ETF_HY_CURVE_FRONT_BROAD", "ETF_FA_VS_HY", "ETF_HY_LOAN_BASIS", "ETF_LOAN_XS_CASH",
]
# Liquid tradable instruments for live autonomous discovery & multi-signal portfolio construction:
# Treasury outrights, 1s3s/2s5s/3s5s/5s7s/5s10s/2s10s curve trades & boxes, CDX IG, and duration-matched IG/HY/loan ETFs.
TRADABLE_TARGETS = [
    "T10Y2Y", "T3Y1Y", "T5Y2Y", "T5Y3Y", "T7Y5Y", "T10Y5Y",
    "BOX_2S5S_5S10S", "BOX_1S3S_5S10S", "BOX_3S5S_5S7S",
    "DGS2", "DGS10", "DGS30",
    "CDX_IG_5Y", "ETF_IG_XS_UST", "ETF_HY_XS_UST",
    "ETF_IG_CURVE_2S5S_5S10S", "ETF_IG_CURVE_5S10S_LONG",
    "ETF_HY_CURVE_FRONT_BROAD", "ETF_FA_VS_HY", "ETF_HY_LOAN_BASIS", "ETF_LOAN_XS_CASH",
]
LEGACY_INDEX_TARGETS = [t for t in TARGETS if t not in TRADABLE_TARGETS]
TRANSFORMS = {"level": "raw lagged level (e.g. ex-ante carry+roll decay sign or spread level)",
              "level_z": "rolling z-score of level over window",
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
    # Curve, carry/roll, vol, credit, equity, macro, commodity
    "T10Y2Y": "curve", "T10Y3M": "curve", "VIXCLS": "vol",
    **{k: "carry_roll" for k in CARRY_ROLL_DESC},
    **{k: "credit" for k in ("BAA10Y", "AAA10Y", "BAMLC0A0CM", "BAMLH0A0HYM2", "BAMLH0A1HYBB", "BAMLH0A2HYB",
                             "BAMLH0A3HYC", "BAMLH0A0HYM2EY", "BAMLHYH0A0HYM2TRIV", "BAMLC0A3CA", "BAMLC0A4CBBB",
                             "HY_CCC_BB_SPREAD", "HY_IG_OAS_SPREAD", "DRTSCILM")},
    "SP500": "equity", "CORR_SPX_IG_60": "equity", "NFCI": "macro", "STLFSI4": "macro",
    "ICSA": "macro", "DCOILWTICO": "commodity",
    **{k: "stress" for k in ("OFR_FSI", "OFR_FSI_CREDIT", "OFR_FSI_FUNDING", "OFR_FSI_VOL", "OFR_FSI_SAFE")},
    # ETF flows & total returns
    **{k: "etf_flow" for k in ("ETF_IG_FLOW_SPDR", "ETF_HY_FLOW_SPDR", "ETF_LOAN_FLOW_SPDR", "ETF_ANGL_PREMDISC")},
    **{k: "etf_return" for k in ("ETF_TR_HYG", "ETF_TR_JNK", "ETF_TR_LQD", "ETF_TR_TLT", "ETF_TR_IEF", "ETF_TR_SHY",
                                 "ETF_HY_XS_UST", "ETF_IG_XS_UST", "ETF_HY_IG_TR",
                                 "ETF_IG_CURVE_2S5S_5S10S", "ETF_IG_CURVE_5S10S_LONG",
                                 "ETF_HY_CURVE_FRONT_BROAD", "ETF_FA_VS_HY", "ETF_HY_LOAN_BASIS", "ETF_LOAN_XS_CASH")},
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
    "OFR_FSI": 2,         # US Treasury OFR Financial Stress Index: official 2-business-day release lag
    "OFR_FSI_CREDIT": 2,
    "OFR_FSI_FUNDING": 2,
    "OFR_FSI_VOL": 2,
    "OFR_FSI_SAFE": 2,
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
    # DV01-neutral curve steepeners/flatteners & boxes: leg-notional-weighted one-way TC, multi_leg=True (no single-bond parallel conv)
    "T10Y2Y": {"kind": "rate_pct", "duration": 8.2, "tenor": 10.0, "tc_bp": 9.0, "default_drag_bp": 0.0, "tc_cap": 2.0, "multi_leg": True},
    "T3Y1Y": {"kind": "rate_pct", "duration": 2.8, "tenor": 3.0, "tc_bp": 5.5, "default_drag_bp": 0.0, "tc_cap": 2.0, "multi_leg": True},
    "T5Y2Y": {"kind": "rate_pct", "duration": 4.5, "tenor": 5.0, "tc_bp": 5.5, "default_drag_bp": 0.0, "tc_cap": 2.0, "multi_leg": True},
    "T5Y3Y": {"kind": "rate_pct", "duration": 4.5, "tenor": 5.0, "tc_bp": 5.0, "default_drag_bp": 0.0, "tc_cap": 2.0, "multi_leg": True},
    "T7Y5Y": {"kind": "rate_pct", "duration": 6.1, "tenor": 7.0, "tc_bp": 5.0, "default_drag_bp": 0.0, "tc_cap": 2.0, "multi_leg": True},
    "T10Y5Y": {"kind": "rate_pct", "duration": 8.2, "tenor": 10.0, "tc_bp": 6.0, "default_drag_bp": 0.0, "tc_cap": 2.0, "multi_leg": True},
    "BOX_2S5S_5S10S": {"kind": "rate_pct", "duration": 4.5, "tenor": 5.0, "tc_bp": 9.5, "default_drag_bp": 0.0, "tc_cap": 2.0, "multi_leg": True},
    "BOX_1S3S_5S10S": {"kind": "rate_pct", "duration": 4.5, "tenor": 5.0, "tc_bp": 11.0, "default_drag_bp": 0.0, "tc_cap": 2.0, "multi_leg": True},
    "BOX_3S5S_5S7S": {"kind": "rate_pct", "duration": 4.5, "tenor": 5.0, "tc_bp": 8.5, "default_drag_bp": 0.0, "tc_cap": 2.0, "multi_leg": True},
    "BAA10Y": {"kind": "spread_pct", "duration": 7.0, "tenor": 9.0, "tc_bp": 20.0, "default_drag_bp": 20.0, "tc_cap": 3.5},
    "AAA10Y": {"kind": "spread_pct", "duration": 8.0, "tenor": 10.0, "tc_bp": 15.0, "default_drag_bp": 5.0, "tc_cap": 3.0},
    "BAMLC0A0CM": {"kind": "spread_pct", "duration": 7.0, "tenor": 9.0, "tc_bp": 18.0, "default_drag_bp": 15.0, "tc_cap": 3.5},
    "BAMLC0A3CA": {"kind": "spread_pct", "duration": 7.2, "tenor": 9.5, "tc_bp": 16.0, "default_drag_bp": 10.0, "tc_cap": 3.0},
    "BAMLC0A4CBBB": {"kind": "spread_pct", "duration": 6.8, "tenor": 8.5, "tc_bp": 20.0, "default_drag_bp": 25.0, "tc_cap": 3.5},
    "BAMLH0A0HYM2": {"kind": "spread_pct", "duration": 3.8, "tenor": 5.0, "tc_bp": 35.0, "default_drag_bp": 120.0, "tc_cap": 3.5},
    "BAMLH0A1HYBB": {"kind": "spread_pct", "duration": 4.1, "tenor": 5.5, "tc_bp": 28.0, "default_drag_bp": 45.0, "tc_cap": 3.5},
    "BAMLH0A2HYB": {"kind": "spread_pct", "duration": 3.6, "tenor": 4.8, "tc_bp": 40.0, "default_drag_bp": 160.0, "tc_cap": 3.5},
    "BAMLH0A3HYC": {"kind": "spread_pct", "duration": 3.0, "tenor": 4.0, "tc_bp": 60.0, "default_drag_bp": 400.0, "tc_cap": 4.0},
    "HY_CCC_BB_SPREAD": {"kind": "spread_pct", "duration": 3.5, "tenor": 4.5, "tc_bp": 45.0, "default_drag_bp": 355.0, "tc_cap": 4.0, "multi_leg": True},
    "HY_IG_OAS_SPREAD": {"kind": "spread_pct", "duration": 4.5, "tenor": 6.0, "tc_bp": 25.0, "default_drag_bp": 105.0, "tc_cap": 3.5, "multi_leg": True},
    "CDX_IG_5Y": {"kind": "spread_bp", "duration": 4.5, "tenor": 5.0, "tc_bp": 3.0, "default_drag_bp": 12.0, "tc_cap": 2.0},
    "SOFR_SPREAD_10Y": {"kind": "spread_bp", "duration": 8.0, "tenor": 10.0, "tc_bp": 3.0, "default_drag_bp": 0.0, "tc_cap": 2.0, "multi_leg": True},
    "ETF_HY_XS_UST": {"kind": "tr_index", "duration": 1.0, "tenor": 1.0, "tc_bp": 4.5, "default_drag_bp": 0.0, "tc_cap": 2.5},
    "ETF_IG_XS_UST": {"kind": "tr_index", "duration": 1.0, "tenor": 1.0, "tc_bp": 3.5, "default_drag_bp": 0.0, "tc_cap": 2.0},
    "ETF_IG_CURVE_2S5S_5S10S": {"kind": "tr_index", "duration": 1.0, "tenor": 1.0, "tc_bp": 11.5, "default_drag_bp": 0.0, "tc_cap": 2.0},
    "ETF_IG_CURVE_5S10S_LONG": {"kind": "tr_index", "duration": 1.0, "tenor": 1.0, "tc_bp": 10.5, "default_drag_bp": 0.0, "tc_cap": 2.0},
    "ETF_HY_CURVE_FRONT_BROAD": {"kind": "tr_index", "duration": 1.0, "tenor": 1.0, "tc_bp": 11.5, "default_drag_bp": 0.0, "tc_cap": 2.5},
    "ETF_FA_VS_HY": {"kind": "tr_index", "duration": 1.0, "tenor": 1.0, "tc_bp": 9.5, "default_drag_bp": 0.0, "tc_cap": 2.5},
    "ETF_HY_LOAN_BASIS": {"kind": "tr_index", "duration": 1.0, "tenor": 1.0, "tc_bp": 9.5, "default_drag_bp": 0.0, "tc_cap": 2.5},
    "ETF_LOAN_XS_CASH": {"kind": "tr_index", "duration": 1.0, "tenor": 1.0, "tc_bp": 5.0, "default_drag_bp": 0.0, "tc_cap": 2.5},
}

_enum = lambda xs: {"type": "string", "enum": list(xs)}
def _make_spec_schema(target_list):
    return {
        "type": "object", "additionalProperties": False,
        "required": ["target", "horizon", "feature", "transform", "window", "direction", "regime"],
        "properties": {
            "target": _enum(target_list), "horizon": {"type": "integer", "enum": HORIZONS},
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


SPEC_SCHEMA = _make_spec_schema(TARGETS)
TRADABLE_SPEC_SCHEMA = _make_spec_schema(TRADABLE_TARGETS)


def validate(spec, tradable_only=False):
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
    allowed_targets = TRADABLE_TARGETS if tradable_only else TARGETS
    check(top, {"target": allowed_targets, "horizon": HORIZONS, "feature": FEATURES, "transform": TRANSFORMS,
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


def _par_convexity(yield_pct_series, tenor_years, fallback_dur):
    """Exact semi-annual par-bond convexity C_par(y, T) = (2/y) * [D_mod(y, T) - T * (1 + y/2)^(-2T - 1)]."""
    if yield_pct_series is None:
        return None
    y = (yield_pct_series / 100.0).clip(lower=0.0025, upper=0.30)
    t = float(tenor_years)
    d = (1.0 - (1.0 + y / 2.0) ** (-2.0 * t)) / y
    c = (2.0 / y) * (d - t * (1.0 + y / 2.0) ** (-2.0 * t - 1.0))
    return c.fillna(float(fallback_dur) * (float(fallback_dur) + 1.0))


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
        bdays = pd.bdate_range(w.index.min(), w.index.max())
        # Reindex onto union(observed_dates, bdays) BEFORE forward-filling so weekend-dated FRED releases
        # (Saturday ICSA, weekend quarter-start DRTSCILM) carry cleanly onto subsequent business days.
        w_union = w.reindex(w.index.union(bdays).sort_values())
        w_union = w_union.reindex(columns=sorted(set(w_union.columns) | set(FEATURES) | set(TARGETS)))
        w_filled = w_union.ffill(limit=7)
        for sid, lim in _FFILL_LIMIT.items():
            if sid in w_union.columns:
                # Scale business-day ffill limit to calendar-day-union steps (~7/5)
                w_filled[sid] = w_union[sid].ffill(limit=int(math.ceil(lim * 1.45)))
        w_filled = w_filled.reindex(bdays)
        # Derived PIT carry/roll/butterfly features & curve boxes (lagged by pub_lag=1 inside transform(), strictly causal)
        if {"DGS2", "DFF"} <= set(w_filled.columns):
            w_filled["CARRY_UST_2Y"] = w_filled["DGS2"] - w_filled["DFF"]
        if {"DGS10", "DFF"} <= set(w_filled.columns):
            w_filled["CARRY_UST_10Y"] = w_filled["DGS10"] - w_filled["DFF"]
        if {"DGS5", "DGS2"} <= set(w_filled.columns):
            w_filled["ROLL_2S5S"] = w_filled["DGS5"] - w_filled["DGS2"]
            w_filled["T5Y2Y"] = w_filled["DGS5"] - w_filled["DGS2"]
        if {"DGS3", "DGS1"} <= set(w_filled.columns):
            w_filled["T3Y1Y"] = w_filled["DGS3"] - w_filled["DGS1"]
        if {"DGS5", "DGS3"} <= set(w_filled.columns):
            w_filled["T5Y3Y"] = w_filled["DGS5"] - w_filled["DGS3"]
        if {"DGS7", "DGS5"} <= set(w_filled.columns):
            w_filled["T7Y5Y"] = w_filled["DGS7"] - w_filled["DGS5"]
        if {"DGS10", "DGS5"} <= set(w_filled.columns):
            w_filled["ROLL_5S10S"] = w_filled["DGS10"] - w_filled["DGS5"]
            w_filled["T10Y5Y"] = w_filled["DGS10"] - w_filled["DGS5"]
        if {"DGS30", "DGS10"} <= set(w_filled.columns):
            w_filled["ROLL_10S30S"] = w_filled["DGS30"] - w_filled["DGS10"]
        if {"DGS2", "DGS5", "DGS10"} <= set(w_filled.columns):
            fly = 2.0 * w_filled["DGS5"] - w_filled["DGS2"] - w_filled["DGS10"]
            w_filled["UST_FLY_2_5_10"] = fly
            w_filled["BOX_2S5S_5S10S"] = fly
        if {"DGS1", "DGS3", "DGS5", "DGS10"} <= set(w_filled.columns):
            w_filled["BOX_1S3S_5S10S"] = (w_filled["DGS3"] - w_filled["DGS1"]) - (w_filled["DGS10"] - w_filled["DGS5"])
        if {"DGS3", "DGS5", "DGS7"} <= set(w_filled.columns):
            w_filled["BOX_3S5S_5S7S"] = 2.0 * w_filled["DGS5"] - w_filled["DGS3"] - w_filled["DGS7"]

        # Ex-ante annualized Carry + Roll-Down Decay per 1 DV01 unit for each Treasury tenor (bp/yr, unlagged here -> lagged 1d in transform())
        fund_raw = w_filled["SOFR"].combine_first(w_filled["DFF"]) if {"SOFR", "DFF"} <= set(w_filled.columns) else (
            w_filled["DFF"] if "DFF" in w_filled.columns else pd.Series(0.0, index=w_filled.index))
        prev_tenor = {1: ("DGS3MO", 0.75), 2: ("DGS1", 1.0), 3: ("DGS2", 1.0), 5: ("DGS3", 2.0), 7: ("DGS5", 2.0), 10: ("DGS7", 3.0)}
        cr_leg = {}
        for T, (psid, dt) in prev_tenor.items():
            tsid = f"DGS{T}"
            if tsid in w_filled.columns:
                y = w_filled[tsid]
                D = _par_mod_duration(y, float(T), float(T) * 0.85).clip(lower=0.5)
                carry_ann = (y - fund_raw) * 100.0
                roll_ann = (D * ((y - w_filled[psid]) / dt) * 100.0) if psid in w_filled.columns else 0.0
                cr_leg[T] = (carry_ann + roll_ann) / D  # annualized bp/yr per 1 unit of DV01 for a LONG tenor T bond
        if {1, 3} <= set(cr_leg):
            w_filled["CR_DECAY_1S3S"] = cr_leg[1] - cr_leg[3]
        if {2, 5} <= set(cr_leg):
            w_filled["CR_DECAY_2S5S"] = cr_leg[2] - cr_leg[5]
        if {3, 5} <= set(cr_leg):
            w_filled["CR_DECAY_3S5S"] = cr_leg[3] - cr_leg[5]
        if {5, 7} <= set(cr_leg):
            w_filled["CR_DECAY_5S7S"] = cr_leg[7] - cr_leg[5]   # flattener (long 7Y / short 5Y) decay
        if {5, 10} <= set(cr_leg):
            w_filled["CR_DECAY_5S10S"] = cr_leg[10] - cr_leg[5]  # flattener (long 10Y / short 5Y) decay
        if {2, 10} <= set(cr_leg):
            w_filled["CR_DECAY_2S10S"] = cr_leg[10] - cr_leg[2]  # DV01-neutral 2s10s flattener decay
        if {2, 5, 10} <= set(cr_leg):
            w_filled["CR_DECAY_BOX_2S5S_5S10S"] = (cr_leg[2] - cr_leg[5]) + (cr_leg[10] - cr_leg[5])
        if {1, 3, 5, 10} <= set(cr_leg):
            w_filled["CR_DECAY_BOX_1S3S_5S10S"] = (cr_leg[1] - cr_leg[3]) + (cr_leg[10] - cr_leg[5])
        if {3, 5, 7} <= set(cr_leg):
            w_filled["CR_DECAY_BOX_3S5S_5S7S"] = (cr_leg[3] - cr_leg[5]) + (cr_leg[7] - cr_leg[5])
        self._cr_leg = cr_leg
        self.w = w_filled

    def transform(self, sid, kind, window):
        # Strictly point-in-time: lag each series by its true publication cadence (`pub_lag`).
        lag = pub_lag(sid)
        x = self.w[sid] if lag == 0 else self.w[sid].shift(lag)
        z = lambda v, n: (v - v.rolling(n).mean()) / v.rolling(n).std()
        if sid in COUNTS:  # event counts: base quantity is the rolling count over window
            c = x.rolling(window).sum()
            return {"level": c, "change": c, "level_z": z(c, 250), "change_z": z(c - c.shift(window), 250)}[kind]
        if kind == "level":
            return x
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
        if sid == "T10Y2Y" and "DGS10" in self.w:
            # DV01-neutral 2s10s steepener/flattener per $1 of 10Y notional hedged by (D10/D2) of 2Y notional:
            # parallel shifts cancel, leaving return sensitivity D10 * (Delta y10 - Delta y2) = D10 * Delta(T10Y2Y).
            return _par_mod_duration(self.w["DGS10"].shift(1), 10.0, 8.2)
        _curve_anchor = {
            "T3Y1Y": ("DGS3", 3.0, 2.8), "T5Y2Y": ("DGS5", 5.0, 4.5), "T5Y3Y": ("DGS5", 5.0, 4.5),
            "T7Y5Y": ("DGS7", 7.0, 6.1), "T10Y5Y": ("DGS10", 10.0, 8.2),
            "BOX_2S5S_5S10S": ("DGS5", 5.0, 4.5), "BOX_1S3S_5S10S": ("DGS5", 5.0, 4.5), "BOX_3S5S_5S7S": ("DGS5", 5.0, 4.5),
        }
        if sid in _curve_anchor:
            asid, aten, adef = _curve_anchor[sid]
            if asid in self.w:
                return _par_mod_duration(self.w[asid].shift(1), aten, adef)
        if meta["kind"] == "spread_pct" and not meta.get("multi_leg", False):
            base_y = self.w["DGS5"].shift(1) if "HY" in sid and "DGS5" in self.w else (
                self.w["DGS10"].shift(1) if "DGS10" in self.w else None)
            sp = self.w[sid].shift(1) if sid in self.w else None
            if base_y is not None and sp is not None:
                return _par_mod_duration(base_y + sp.clip(lower=0.0), meta["tenor"], meta["duration"])
        return pd.Series(float(meta["duration"]), index=self.w.index)

    def convexity_series(self, sid):
        """Exact semi-annual par-bond convexity series for outright bonds/spreads (0.0 for TR indices & multi-leg trades)."""
        meta = TARGET_META.get(sid, {"kind": "rate_pct", "duration": 1.0, "tenor": 1.0})
        if meta["kind"] == "tr_index" or meta.get("multi_leg", False):
            return pd.Series(0.0, index=self.w.index)
        if sid in ("DGS2", "DGS10", "DGS30") and sid in self.w:
            return _par_convexity(self.w[sid].shift(1), meta["tenor"], meta["duration"])
        if meta["kind"] == "spread_pct":
            base_y = self.w["DGS5"].shift(1) if "HY" in sid and "DGS5" in self.w else (
                self.w["DGS10"].shift(1) if "DGS10" in self.w else None)
            sp = self.w[sid].shift(1) if sid in self.w else None
            if base_y is not None and sp is not None:
                return _par_convexity(base_y + sp.clip(lower=0.0), meta["tenor"], meta["duration"])
        d = float(meta["duration"])
        return pd.Series(d * (d + 1.0), index=self.w.index)

    def tc_series(self, sid, tc_mult=1.0):
        """Regime-dependent one-way bid-ask cost in return bp, scaled by lagged VIX stress and optional sensitivity `tc_mult`."""
        meta = TARGET_META.get(sid, {"tc_bp": 0.0, "tc_cap": 2.0})
        base = float(meta["tc_bp"]) * float(tc_mult)
        cap = float(meta.get("tc_cap", 2.0))
        if "VIXCLS" not in self.w or base <= 0.0:
            return pd.Series(base, index=self.w.index)
        vix = self.w["VIXCLS"].shift(1).fillna(20.0)
        mult = (1.0 + ((vix - 20.0).clip(lower=0.0) / 20.0)).clip(lower=1.0, upper=cap)
        return base * mult

    def carry_series(self, sid, h, default_drag_mult=1.0):
        """Per-horizon carry/financing adjustment in return bp for a LONG-risk (-1 in yield/spread space) position,
        net of expected annualized default/downgrade drag for credit targets."""
        meta = TARGET_META.get(sid, {"kind": "rate_pct", "default_drag_bp": 0.0})
        if meta["kind"] == "tr_index":
            return pd.Series(0.0, index=self.w.index)
        lvl = self.w[sid].shift(1)  # lagged PIT level
        drag_bp = float(meta.get("default_drag_bp", 0.0)) * float(default_drag_mult) * (h / 252.0)
        if meta["kind"] == "spread_pct":
            return (lvl * 100.0 * (h / 252.0) - drag_bp).fillna(0.0)
        if meta["kind"] == "spread_bp":
            return (lvl * (h / 252.0) - drag_bp).fillna(0.0)
        # DV01-neutral 2s10s flattener (pos=-1): long $1 of 10Y, short (D10/D2) of 2Y.
        # Uses exact DV01-neutral carry+roll (CR_DECAY_2S10S * D10), falling back to DV01-neutral yield carry
        # ((y10 - fund) - (D10/D2)*(y2 - fund)) when roll-down anchors are unavailable.
        if sid == "T10Y2Y":
            dur10 = self.duration_series("T10Y2Y")
            if "CR_DECAY_2S10S" in self.w:
                cr210 = self.w["CR_DECAY_2S10S"].shift(1) * dur10 * (h / 252.0)
                if {"DGS10", "DGS2"} <= set(self.w.columns):
                    fund = self.w["SOFR"].combine_first(self.w["DFF"]).shift(1) if "SOFR" in self.w and "DFF" in self.w else (
                        self.w["DFF"].shift(1) if "DFF" in self.w else 0.0)
                    d2 = _par_mod_duration(self.w["DGS2"].shift(1), 2.0, 1.9).clip(lower=0.5)
                    yc = ((self.w["DGS10"].shift(1) - fund) - (dur10 / d2) * (self.w["DGS2"].shift(1) - fund)) * 100.0 * (h / 252.0)
                    return cr210.combine_first(yc).fillna(0.0)
                return cr210.fillna(0.0)
            if {"DGS10", "DGS2"} <= set(self.w.columns):
                fund = self.w["SOFR"].combine_first(self.w["DFF"]).shift(1) if "SOFR" in self.w and "DFF" in self.w else (
                    self.w["DFF"].shift(1) if "DFF" in self.w else 0.0)
                d2 = _par_mod_duration(self.w["DGS2"].shift(1), 2.0, 1.9).clip(lower=0.5)
                return (((self.w["DGS10"].shift(1) - fund) - (dur10 / d2) * (self.w["DGS2"].shift(1) - fund)) * 100.0 * (h / 252.0)).fillna(0.0)
            return pd.Series(0.0, index=self.w.index)
        # DV01-neutral curve steepeners/flatteners & boxes: explicit yield carry + local roll-down decay
        # (carry_series returns the carry+roll earned by pos=-1, so -pos*carry gives exact carry+roll for pos=+1)
        _decay_map = {
            "T3Y1Y": ("CR_DECAY_1S3S", -1.0),    # pos=+1 steepener earns +CR_DECAY_1S3S -> pos=-1 earns -CR_DECAY_1S3S
            "T5Y2Y": ("CR_DECAY_2S5S", -1.0),
            "T5Y3Y": ("CR_DECAY_3S5S", -1.0),
            "T7Y5Y": ("CR_DECAY_5S7S", +1.0),    # CR_DECAY_5S7S is flattener (pos=-1) decay
            "T10Y5Y": ("CR_DECAY_5S10S", +1.0),  # CR_DECAY_5S10S is flattener (pos=-1) decay
            "BOX_2S5S_5S10S": ("CR_DECAY_BOX_2S5S_5S10S", -1.0),
            "BOX_1S3S_5S10S": ("CR_DECAY_BOX_1S3S_5S10S", -1.0),
            "BOX_3S5S_5S7S": ("CR_DECAY_BOX_3S5S_5S7S", -1.0),
        }
        if sid in _decay_map:
            csid, sgn = _decay_map[sid]
            if csid in self.w:
                dur = self.duration_series(sid)
                return (sgn * self.w[csid].shift(1) * dur * (h / 252.0)).fillna(0.0)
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

    def signal_for_trading(self, spec):
        """Trading-grid signal where inactive regime days hold 0.0 (flat) rather than NaN,
        preserving continuous daily position tranching and accurate exit/re-entry turnover costs."""
        base = self.transform(spec["feature"], spec["transform"], spec["window"]) * spec["direction"]
        r = spec.get("regime")
        if not r:
            return base
        g = self.transform(r["feature"], r["transform"], r["window"])
        active = (g > r["threshold"]) if r["op"] == ">" else (g < r["threshold"])
        # Keep NaN only during warm-up where base or regime indicator itself is NaN; flat (0.0) when inactive
        both_valid = base.notna() & g.notna()
        return base.where(active, 0.0).where(both_valid)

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


def _period_net_pnl(pos, dy, dur, carry_val, tc_val, is_tr, is_multi_leg=False, conv_val=None):
    """Compute gross and net return bp for one vector of positions, including exact par convexity and dynamic TC.
    Single-bond par convexity applies to outright yield/spread bonds only, not multi-leg slopes or boxes."""
    c_bp = 0.0 if is_tr else (-pos * carry_val)
    c_coeff = (dur * (dur + 1.0)) if conv_val is None else conv_val
    # Second-order par-bond convexity: long bond (pos=-1) gains +0.5*C_par*(dy)^2; zeroed for multi-leg slopes/boxes
    conv_bp = 0.0 if (is_tr or is_multi_leg) else (-pos * 0.5 * c_coeff * (dy ** 2) / 10000.0)
    gross_ret_bp = pos * dy * dur + conv_bp + c_bp
    turnover = pos.diff().abs().fillna(pos.abs())
    cost_bp = turnover * tc_val
    return gross_ret_bp - cost_bp, turnover, cost_bp


def _net_trade_series(sig, y, h, target_sid=None, carry=None, dur_s=None, tc_s=None, conv_s=None):
    """Align non-overlapping signal/label pairs and compute gross bp P&L plus tradable net-of-cost return bp."""
    meta = TARGET_META.get(target_sid or "", {"kind": "rate_pct", "duration": 1.0, "tc_bp": 0.0})
    is_tr = meta["kind"] == "tr_index"
    is_ml = bool(meta.get("multi_leg", False))
    df_dict = {"sig": sig, "y": y}
    df_dict["c"] = carry if carry is not None else pd.Series(0.0, index=sig.index)
    df_dict["dur"] = dur_s if dur_s is not None else pd.Series(float(meta["duration"]), index=sig.index)
    df_dict["tc"] = tc_s if tc_s is not None else pd.Series(float(meta["tc_bp"]), index=sig.index)
    if conv_s is not None:
        df_dict["conv"] = conv_s
    d = pd.DataFrame(df_dict).dropna(subset=["sig", "y"])
    d_sub = d.iloc[::h]
    if d_sub.empty:
        empty = pd.Series(dtype=float)
        return d_sub, empty, empty, empty, empty
    pos = np.sign(d_sub["sig"])
    raw_pnl = pos * d_sub["y"]
    c_arg = d_sub["conv"] if "conv" in d_sub.columns else None
    net_ret_bp, turnover, cost_bp = _period_net_pnl(pos, d_sub["y"], d_sub["dur"], d_sub["c"], d_sub["tc"], is_tr, is_ml, conv_val=c_arg)
    return d_sub, raw_pnl, net_ret_bp, turnover, cost_bp


def _tranched_stats(sig, y, h, target_sid=None, carry=None, dur_s=None, tc_s=None, conv_s=None):
    """Phase-invariant daily-tranched portfolio across all `h` holding cohorts + Newey-West HAC t-stat.
    Uses Bartlett truncation lag L = 2*h on overlapping h-day cohort returns to avoid MA(h-1) kernel attenuation."""
    meta = TARGET_META.get(target_sid or "", {"kind": "rate_pct", "duration": 1.0, "tc_bp": 0.0})
    is_tr = meta["kind"] == "tr_index"
    is_ml = bool(meta.get("multi_leg", False))
    df_dict = {"sig": sig, "y": y}
    df_dict["c"] = carry if carry is not None else pd.Series(0.0, index=sig.index)
    df_dict["dur"] = dur_s if dur_s is not None else pd.Series(float(meta["duration"]), index=sig.index)
    df_dict["tc"] = tc_s if tc_s is not None else pd.Series(float(meta["tc_bp"]), index=sig.index)
    if conv_s is not None:
        df_dict["conv"] = conv_s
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
        c_arg = sub["conv"] if "conv" in sub.columns else None
        net, _, _ = _period_net_pnl(pos, sub["y"], sub["dur"], sub["c"], sub["tc"], is_tr, is_ml, conv_val=c_arg)
        cohort_rets.append(net)
        if net.std() > 0:
            cohort_sharpes.append(float(net.mean() / net.std() * ann))
    if not cohort_rets:
        return {"tranched_net_sharpe_ann": None, "hac_t": None, "tranched_mdd_bp": None}
    # Combine all cohorts onto daily grid: each day's h-day cohort return divided by h gives daily-scaled contribution
    all_net = pd.concat(cohort_rets).sort_index()
    # Use L = 2*h (not h-1) so Bartlett taper does not attenuate MA(h-1) overlap variance by 1/3
    hac = newey_west_t(all_net, max_lag=max(0, 2 * h))
    # Average Sharpe across all h phases (exact phase-invariant expectation)
    tr_sh = round(float(np.mean(cohort_sharpes)), 2) if cohort_sharpes else None
    daily_eq = (all_net / float(h)).cumsum()
    tr_mdd = round(float((daily_eq - daily_eq.cummax()).min()), 1) if len(daily_eq) else 0.0
    return {"tranched_net_sharpe_ann": tr_sh, "hac_t": hac, "tranched_mdd_bp": tr_mdd}


def _stats(sig, y, h, min_n=20, target_sid=None, carry=None, dur_s=None, tc_s=None, n_trials=1, conv_s=None):
    d, raw_pnl, net_pnl, turnover, cost_bp = _net_trade_series(
        sig, y, h, target_sid=target_sid, carry=carry, dur_s=dur_s, tc_s=tc_s, conv_s=conv_s)
    n = len(d)
    if n < min_n or d["sig"].std() == 0:
        return {"n": n, "ic": None, "t": None, "hit": None, "spread_bp": None,
                "sharpe_ann": None, "net_sharpe_ann": None, "tranched_net_sharpe_ann": None,
                "hac_t": None, "max_drawdown_bp": None}
    ic = float(spearmanr(d["sig"], d["y"])[0])
    t = ic * np.sqrt((n - 2) / max(1e-9, 1 - ic * ic))
    nz = (d["sig"] != 0) & (d["y"] != 0)
    hit = float((np.sign(d.loc[nz, "sig"]) == np.sign(d.loc[nz, "y"])).mean()) if nz.any() else 0.0
    top, bot = d[d["sig"] > d["sig"].median()], d[d["sig"] <= d["sig"].median()]
    sp_bp = round(float(top["y"].mean() - bot["y"].mean()), 2) if (not top.empty and not bot.empty) else None
    ann = math.sqrt(252.0 / h)
    per_yr = 252.0 / h
    gross_sh = float(raw_pnl.mean() / (raw_pnl.std() or 1.0) * ann)
    net_sh = float(net_pnl.mean() / (net_pnl.std() or 1.0) * ann)
    cum = net_pnl.cumsum()
    mdd_bp = float((cum - cum.cummax()).min()) if len(cum) else 0.0
    tr = _tranched_stats(sig, y, h, target_sid=target_sid, carry=carry, dur_s=dur_s, tc_s=tc_s, conv_s=conv_s)
    base_tc = float(TARGET_META.get(target_sid or "", {}).get("tc_bp", 0.0))
    avg_tc_mult = round(float(d["tc"].mean() / base_tc), 2) if base_tc > 0 else 1.0
    return {
        "n": n, "ic": round(ic, 4), "t": round(float(t), 2), "hit": round(hit, 3),
        "spread_bp": sp_bp,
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
    is_ml = bool(meta.get("multi_leg", False))
    cols = {}
    for w in WINDOWS:
        pos = np.sign(common[w])
        net, _, _ = _period_net_pnl(pos, common["__y"], common["__d"], common["__c"], common["__tc"], is_tr, is_ml)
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
    """In-sample net Sharpe contribution of adding `spec` equal-weighted to `others` on aligned daily IS MTM returns."""
    if not others:
        return None

    def _is_net(sp):
        r, _ = daily_mtm_returns(frame, sp, sample="is")
        if len(r) < 60 or float(r.std()) <= 1e-12:
            return pd.Series(dtype=float)
        return r / float(r.std())

    cand = _is_net(spec)
    book = [s for s in (_is_net(o) for o in others) if not s.empty]
    if cand.empty or not book:
        return None
    df_b = pd.concat(book, axis=1)
    active_cnt = df_b.notna().sum(axis=1)
    book_mean = df_b.mean(axis=1).dropna()
    j = pd.concat([book_mean.rename("book"), cand.rename("cand"), active_cnt.rename("k")], axis=1).dropna()
    if len(j) < 60:
        return None
    sh = lambda s: float(s.mean() / (s.std() or 1.0) * math.sqrt(252.0))
    combined = (j["book"] * j["k"] + j["cand"]) / (j["k"] + 1.0)
    return round(sh(combined) - sh(j["book"]), 3)


def daily_mtm_returns(frame, spec, sample="all", tc_mult=1.0, default_drag_mult=1.0, extra_delay_bdays=0):
    """Exact daily mark-to-market net return series (bp/day) of the daily-tranched portfolio.

    Holds 1/h of capital in each of the last h causal daily signals: p_t = mean(sign(s_{t-h+1..t})),
    with inactive regime days held flat (0.0) so turnover costs are paid on exit/re-entry, earning
    exact 1-day price + exact par convexity + carry minus exact daily rebalancing turnover * dynamic TC.
    Non-overlapping 1-day returns avoid overlapping-horizon autocorrelation distortion.
    """
    h = int(spec["horizon"])
    sig = frame.signal_for_trading(spec)
    if int(extra_delay_bdays or 0) > 0:
        sig = sig.shift(int(extra_delay_bdays))
    pos_daily = np.sign(sig).rolling(h, min_periods=h).mean()
    y1 = frame.target(spec["target"], 1)
    c1 = frame.carry_series(spec["target"], 1, default_drag_mult=default_drag_mult)
    dur = frame.duration_series(spec["target"])
    conv = frame.convexity_series(spec["target"])
    tc = frame.tc_series(spec["target"], tc_mult=tc_mult)
    meta = TARGET_META.get(spec["target"], {"kind": "rate_pct"})
    is_tr = meta["kind"] == "tr_index"
    is_ml = bool(meta.get("multi_leg", False))
    d = pd.DataFrame({"p": pos_daily, "y": y1, "c": c1, "dur": dur, "conv": conv, "tc": tc}).dropna(subset=["p", "y"])
    if d.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    net1, turn1, _ = _period_net_pnl(d["p"], d["y"], d["dur"], d["c"], d["tc"], is_tr, is_ml, conv_val=d["conv"])
    if sample == "all":
        return net1, turn1
    start, cut, _ = frame.split_info(spec)
    if sample == "is":
        # y1(t) = x(t+1) - x(t) uses the next business day's close, so strict embargo requires t + 1 BDay < cut,
        # i.e. t <= cut - 2 BDays, guaranteeing zero leakage from `cut` onward.
        emb = cut - pd.tseries.offsets.BDay(2)
        return net1[start:emb], turn1[start:emb]
    return net1[cut:], turn1[cut:]


def _mtm_summary(net1, turn1=None):
    """Annualized Sharpe, Newey-West HAC t (lag=5), max drawdown (bp), and annual turnover for daily MTM bp series."""
    r = pd.Series(net1).dropna()
    if len(r) < 20 or float(r.std()) <= 1e-12:
        return {"mtm_net_sharpe_ann": None, "mtm_hac_t": None, "mtm_mdd_bp": None,
                "mtm_ann_ret_pct": None, "mtm_turnover_ann": None}
    sh = float(r.mean() / r.std() * math.sqrt(252.0))
    eq = r.cumsum()
    mdd = float((eq - eq.cummax()).min())
    t_ann = round(float(pd.Series(turn1).reindex(r.index).dropna().mean() * 252.0 / 2.0), 2) if turn1 is not None and len(turn1) else None
    return {
        "mtm_net_sharpe_ann": round(sh, 2),
        "mtm_hac_t": newey_west_t(r, max_lag=5),
        "mtm_mdd_bp": round(mdd, 1),
        "mtm_ann_ret_pct": round(float(r.mean() * 252.0 / 100.0), 2),
        "mtm_turnover_ann": t_ann,
    }


def detect_regimes(frame):
    """Strictly point-in-time daily macro regime table across rate-cycle, curve-slope, and vol-stress dimensions.

    Every input is shifted by its true publication lag (`pub_lag`), so regime state on date t uses only
    information available prior to market open on date t.
    """
    idx = frame.w.index
    out = pd.DataFrame(index=idx)
    # 1. Rate cycle: lagged 60-day change in 2Y UST (fallback Fed Funds)
    r2 = frame.w["DGS2"].shift(pub_lag("DGS2")) if "DGS2" in frame.w else pd.Series(np.nan, index=idx)
    dff = frame.w["DFF"].shift(pub_lag("DFF")) if "DFF" in frame.w else pd.Series(np.nan, index=idx)
    r_base = r2.combine_first(dff)
    r_chg60_bp = (r_base - r_base.shift(60)) * 100.0
    out["rate_chg60_bp"] = r_chg60_bp
    out["rate_cycle"] = np.where(
        r_chg60_bp >= 25.0, "hiking",
        np.where(r_chg60_bp <= -25.0, "cutting", np.where(r_chg60_bp.notna(), "on_hold", "unknown")),
    )
    # 2. Curve slope: lagged T10Y2Y (fallback DGS10 - DGS2)
    sl = frame.w["T10Y2Y"].shift(pub_lag("T10Y2Y")) if "T10Y2Y" in frame.w else pd.Series(np.nan, index=idx)
    if sl.isna().all() and {"DGS10", "DGS2"} <= set(frame.w.columns):
        sl = (frame.w["DGS10"] - frame.w["DGS2"]).shift(1)
    out["curve_2s10s_pct"] = sl
    out["curve_regime"] = np.where(
        sl < 0.0, "inverted",
        np.where(sl < 0.50, "flat", np.where(sl.notna(), "steep", "unknown")),
    )
    # 3. Volatility / financial stress: lagged VIX (1d) and OFR_FSI (2d)
    vix = frame.w["VIXCLS"].shift(pub_lag("VIXCLS")) if "VIXCLS" in frame.w else pd.Series(np.nan, index=idx)
    fsi = frame.w["OFR_FSI"].shift(pub_lag("OFR_FSI")) if "OFR_FSI" in frame.w else pd.Series(np.nan, index=idx)
    out["vix_lag"] = vix
    out["ofr_fsi_lag"] = fsi
    is_crisis = (vix > 30.0) | (fsi > 2.0)
    is_elev = (~is_crisis) & ((vix > 20.0) | (fsi > 0.5))
    has_vol = vix.notna() | fsi.notna()
    out["vol_regime"] = np.where(is_crisis, "crisis", np.where(is_elev, "elevated", np.where(has_vol, "calm", "unknown")))
    out["regime_label"] = out["rate_cycle"] + " | " + out["curve_regime"] + " | " + out["vol_regime"]
    return out


def regime_summary(frame, lookback_transitions=12):
    """Latest PIT macro regime state, persistence duration, and recent regime transitions."""
    reg = detect_regimes(frame)
    valid = reg[reg["rate_cycle"] != "unknown"]
    if valid.empty:
        return {"as_of": None, "current": {}, "recent_transitions": []}
    last = valid.iloc[-1]
    as_of = str(valid.index[-1].date())
    cur_label = str(last["regime_label"])
    # Count consecutive business days in current composite regime
    days_in = 0
    for lbl in reversed(valid["regime_label"].tolist()):
        if lbl == cur_label:
            days_in += 1
        else:
            break
    # Track dimension-level regime changes over recent history
    transitions = []
    for dim in ("rate_cycle", "curve_regime", "vol_regime"):
        s = valid[dim]
        chg = s[s != s.shift(1)].dropna()
        for dt, new_val in list(chg.items())[1:]:
            prev_val = s.loc[:dt].iloc[-2]
            if prev_val != "unknown" and new_val != "unknown":
                transitions.append({"date": str(dt.date()), "dimension": dim, "from": str(prev_val), "to": str(new_val)})
    transitions.sort(key=lambda x: x["date"], reverse=True)
    return {
        "as_of": as_of,
        "current": {
            "rate_cycle": str(last["rate_cycle"]),
            "curve_regime": str(last["curve_regime"]),
            "vol_regime": str(last["vol_regime"]),
            "composite": cur_label,
            "days_in_regime": days_in,
            "rate_chg60_bp": round(float(last["rate_chg60_bp"]), 1) if pd.notna(last["rate_chg60_bp"]) else None,
            "curve_2s10s_bp": round(float(last["curve_2s10s_pct"]) * 100.0, 1) if pd.notna(last["curve_2s10s_pct"]) else None,
            "vix_lag": round(float(last["vix_lag"]), 2) if pd.notna(last["vix_lag"]) else None,
            "ofr_fsi_lag": round(float(last["ofr_fsi_lag"]), 2) if pd.notna(last["ofr_fsi_lag"]) else None,
        },
        "recent_transitions": transitions[:lookback_transitions],
    }


def regime_attribution(daily_ret_bp, regimes_df):
    """Break down exact daily MTM net returns across PIT rate_cycle, curve_regime, and vol_regime buckets."""
    r = pd.Series(daily_ret_bp).dropna()
    if r.empty:
        return {}
    reg = regimes_df.reindex(r.index)
    out = {}
    for dim in ("rate_cycle", "curve_regime", "vol_regime"):
        dim_out = {}
        for val, grp_idx in reg.groupby(dim).groups.items():
            if val == "unknown":
                continue
            sub = r.loc[grp_idx].dropna()
            if len(sub) < 15:
                continue
            sh = float(sub.mean() / sub.std() * math.sqrt(252.0)) if float(sub.std()) > 1e-12 else 0.0
            dim_out[str(val)] = {
                "days": int(len(sub)),
                "ann_sharpe": round(sh, 2),
                "hac_t": newey_west_t(sub, max_lag=5),
                "ann_ret_pct": round(float(sub.mean() * 252.0 / 100.0), 2),
                "hit_rate": round(float((sub > 0).mean()), 3),
            }
        if dim_out:
            out[dim] = dim_out
    return out


def backtest(frame, spec, sample, n_trials=1, tc_mult=1.0, default_drag_mult=1.0):
    """sample='is' or 'oos'. The signal is direction-signed, so a positive IC supports the hypothesis."""
    h = spec["horizon"]
    sig, y = frame.signal(spec), frame.target(spec["target"], h)
    carry = frame.carry_series(spec["target"], h, default_drag_mult=default_drag_mult)
    dur_s = frame.duration_series(spec["target"])
    conv_s = frame.convexity_series(spec["target"])
    tc_s = frame.tc_series(spec["target"], tc_mult=tc_mult)
    start, cut, split_mode = frame.split_info(spec)
    mtm_r, mtm_turn = daily_mtm_returns(frame, spec, sample=sample, tc_mult=tc_mult, default_drag_mult=default_drag_mult)
    mtm = _mtm_summary(mtm_r, mtm_turn)
    if sample == "is":
        # Inclusive pandas slicing requires t + h BDays < cut -> t <= cut - (h + 1) BDays (zero 1-day OOS peek)
        emb = cut - pd.tseries.offsets.BDay(h + 1)
        return {
            **_stats(sig[start:emb], y[start:emb], h, target_sid=spec["target"],
                     carry=carry[start:emb], dur_s=dur_s[start:emb], tc_s=tc_s[start:emb],
                     n_trials=n_trials, conv_s=conv_s[start:emb]),
            **mtm,
            "split_mode": split_mode,
            "pub_lag_bdays": pub_lag(spec["feature"]),
            "walk_forward": walk_forward(frame, spec, start, emb),
            "pbo": cscv_pbo(frame, spec, start, emb),
            "regimes": regime_breakdown(frame, spec, start, emb),
        }
    return {
        **_stats(sig[cut:], y[cut:], h, target_sid=spec["target"],
                 carry=carry[cut:], dur_s=dur_s[cut:], tc_s=tc_s[cut:],
                 n_trials=n_trials, conv_s=conv_s[cut:]),
        **mtm,
        "split_mode": split_mode,
        "pub_lag_bdays": pub_lag(spec["feature"]),
        "regimes": regime_breakdown(frame, spec, cut, frame.w.index[-1]),
    }


def walk_forward(frame, spec, start, end):
    """Anchored walk-forward optimisation inside the in-sample segment only (the holdout is never touched).
    Each fold picks the feature window with the best IC on all data before it (strictly embargoed by h+1 bdays),
    then trades the next block with it. Reports the pooled out-of-fold result of that whole procedure."""
    h, emb = spec["horizon"], pd.tseries.offsets.BDay(spec["horizon"] + 1)
    y = frame.target(spec["target"], h)[start:end]
    carry = frame.carry_series(spec["target"], h)[start:end]
    dur_s = frame.duration_series(spec["target"])[start:end]
    conv_s = frame.convexity_series(spec["target"])[start:end]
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
                    carry=carry[t0:t1], dur_s=dur_s[t0:t1], tc_s=tc_s[t0:t1], conv_s=conv_s[t0:t1])
        folds.append({"test_start": str(t0.date()), "window": best, "ic": st["ic"],
                      "net_sharpe_ann": st.get("net_sharpe_ann"), "n": st["n"]})
        pooled.append(pd.concat([sigs[best][t0:t1], y[t0:t1], carry[t0:t1], dur_s[t0:t1], tc_s[t0:t1], conv_s[t0:t1]], axis=1))
    cat = pd.concat(pooled)
    p = _stats(cat.iloc[:, 0], cat.iloc[:, 1], h, target_sid=spec["target"],
               carry=cat.iloc[:, 2], dur_s=cat.iloc[:, 3], tc_s=cat.iloc[:, 4], conv_s=cat.iloc[:, 5])
    ics = [f["ic"] for f in folds if f["ic"] is not None]
    return {"folds": len(folds), "pooled_ic": p["ic"], "pooled_t": p["t"],
            "pooled_sharpe_ann": p.get("sharpe_ann"), "pooled_net_sharpe_ann": p.get("net_sharpe_ann"),
            "pct_folds_positive": round(sum(i > 0 for i in ics) / len(ics), 2) if ics else None, "by_fold": folds}


def hurdle(n_trials):
    """Fixed-horizon Bonferroni two-sided t hurdle given `n_trials` distinct specs."""
    return round(NormalDist().inv_cdf(1 - ALPHA / (2 * max(1, n_trials))), 2)


def alpha_spending_hurdle(trial_index):
    """Online alpha-spending two-sided t hurdle at sequential test k >= 1.

    Allocates alpha_k = (6 * ALPHA) / (pi^2 * k^2) so sum_{k=1}^infty alpha_k = ALPHA = 0.05,
    rigorously holding sequential FWER <= 5% under arbitrary dependence without knowing final N in advance.
    """
    k = max(1, int(trial_index))
    alpha_k = (6.0 * ALPHA) / ((math.pi ** 2) * (k ** 2))
    return round(NormalDist().inv_cdf(1.0 - alpha_k / 2.0), 2)


def _pair_abs_corr(a, b):
    c = pd.concat([a, b], axis=1).dropna()
    if len(c) <= 50:
        return 0.0
    s0, s1 = float(c.iloc[:, 0].std()), float(c.iloc[:, 1].std())
    if s0 <= 1e-12 and s1 <= 1e-12:
        # Both constant non-zero signals -> perfectly redundant (identical direction)
        return 1.0 if (c.iloc[:, 0].abs().mean() > 0 and c.iloc[:, 1].abs().mean() > 0) else 0.0
    if s0 <= 1e-12 or s1 <= 1e-12:
        return 0.0
    val = float(c.corr().iloc[0, 1])
    return abs(val) if math.isfinite(val) else 0.0


def redundancy(frame, spec, others):
    """Max |corr| of this signal with already-approved signals, computed STRICTLY IN-SAMPLE (zero OOS leakage)."""
    _, cut = frame.split(spec)
    is_end = cut - pd.tseries.offsets.BDay(1)
    s = frame.signal(spec).loc[:is_end]
    best = 0.0
    for o in others:
        best = max(best, _pair_abs_corr(s, frame.signal(o).loc[:is_end]))
    return round(best, 3)


def same_signal(frame, spec, others, threshold=0.95):
    """Earlier holdout submission on the same target whose IS signal is (anti-)correlated >= threshold.
    Strictly in-sample so refusing a duplicate leaks zero OOS information."""
    _, cut = frame.split(spec)
    is_end = cut - pd.tseries.offsets.BDay(1)
    s = frame.signal(spec).loc[:is_end]
    for o in others:
        if o["target"] == spec["target"]:
            if _pair_abs_corr(s, frame.signal(o).loc[:is_end]) >= threshold:
                return o
    return None


HOLDOUT_GATES = ("oos_sample_size", "oos_same_sign", "oos_hac_t_above_1.5", "oos_net_sharpe_positive")


def researcher_view(gates, promoted):
    """What the researcher may learn from a submission: in-sample gates and one promoted / not-promoted bit.
    The holdout gates (sign, HAC t, sample size, net Sharpe) and veto-vs-gate-failure stay with the evaluator and reviewer."""
    return {"in_sample_gates": {k: v for k, v in (gates or {}).items() if k not in HOLDOUT_GATES},
            "result": "promoted_to_human_review" if promoted else "not_promoted"}


def evaluate(frame, spec, n_trials, approved_specs, tc_mult=1.0, default_drag_mult=1.0):
    """Hard statistical & net-of-cost gates. LLM evaluator can veto a pass, never promote a fail.

    Gate 5 (`oos_hac_t_above_1.5`) evaluates non-overlapping exact daily MTM Newey-West HAC t (`mtm_hac_t`,
    Bartlett L=5) — avoiding both arbitrary calendar phase selection and MA(h-1) overlapping-return kernel bias.
    """
    kw = {}
    if tc_mult != 1.0:
        kw["tc_mult"] = tc_mult
    if default_drag_mult != 1.0:
        kw["default_drag_mult"] = default_drag_mult
    is_ = backtest(frame, spec, "is", n_trials=n_trials, **kw)
    oos = backtest(frame, spec, "oos", n_trials=n_trials, **kw)
    hur = hurdle(n_trials)
    spend_hur = alpha_spending_hurdle(n_trials)
    tr_ok = oos.get("tranched_net_sharpe_ann") is not None and oos["tranched_net_sharpe_ann"] > 0
    mtm_ok = oos.get("mtm_net_sharpe_ann") is not None and oos["mtm_net_sharpe_ann"] > 0
    gates = {
        "is_significant_after_deflation": is_["t"] is not None and is_["t"] >= hur,
        # walk-forward: re-optimised out-of-fold IS performance must hold up; fails closed when history is too short
        "walk_forward_holds": is_["walk_forward"].get("folds", 0) > 0
            and (is_["walk_forward"]["pooled_t"] or 0) > 0 and (is_["walk_forward"]["pct_folds_positive"] or 0) >= 0.6,
        "oos_sample_size": oos["n"] >= 20,
        "oos_same_sign": oos["ic"] is not None and oos["ic"] > 0,
        "oos_hac_t_above_1.5": oos.get("mtm_hac_t") is not None and oos["mtm_hac_t"] >= 1.5,
        # Require positive OOS net Sharpe on phase-invariant daily-tranched AND exact daily MTM portfolios (fail closed)
        "oos_net_sharpe_positive": bool(tr_ok and mtm_ok),
        "not_redundant": redundancy(frame, spec, approved_specs) < 0.7,
    }
    return {
        "is": is_, "oos": oos, "hurdle_t": hur, "alpha_spending_hurdle_t": spend_hur, "n_trials": n_trials,
        "dsr_is": is_.get("dsr"), "dsr_oos": oos.get("dsr"), "pbo": is_.get("pbo"),
        "marginal_sharpe_delta": marginal_sharpe(frame, spec, approved_specs),
        "gates": gates, "pass": all(gates.values()),
    }


def thompson(trials, k=3, seed=None, targets=None):
    """Thompson sampling over hypothesis families: Beta(1+IS-hits, 1+misses). Steers compute to productive veins."""
    rng = random.Random(seed)
    target_set = set(targets) if targets is not None else set(TRADABLE_TARGETS)
    stats = {}
    for t in trials:
        fam = t["family"]
        if "->" in fam and fam.split("->", 1)[1] not in target_set:
            continue
        a, b = stats.get(fam, (1, 1))
        ok = (json.loads(t["is_stats"] or "{}").get("t") or 0) >= 2.0
        stats[fam] = (a + ok, b + (not ok))
    feats = sorted({FAMILY[f] for f in FEATURES})
    for f in feats:
        for tg in sorted(target_set):
            stats.setdefault(f"{f}->{tg}", (1, 1))
    draws = sorted(((rng.betavariate(a, b), fam, a, b) for fam, (a, b) in stats.items()), reverse=True)
    return [{"family": fam, "posterior_mean": round(a / (a + b), 3), "tries": a + b - 2} for _, fam, a, b in draws[:k]]
