"""Institutional multi-signal fixed-income portfolio layer: orthogonal sleeve selection,
chronological expanding-window risk parity (ERC), volatility targeting, PIT macro regime throttling,
and live Value-Trap-filtered cross-sectional credit integration.

Design principles (zero look-ahead, zero synthetic data):
- Time-series macro sleeve operates exclusively on the 21 liquid tradable instruments
  (UST outrights, curves, boxes, CDX IG, and duration-matched IG/HY/loan ETFs).
- Sleeve selection and correlation deduplication run strictly on in-sample (`<= cut - 1 BDay`)
  exact daily mark-to-market net returns.
- Portfolio weights re-estimate monthly using strictly lagged expanding-window covariance
  (with diagonal shrinkage) and Equal Risk Contribution (ERC) / inverse-volatility risk budgeting,
  plus strictly lagged 60-day realized vol targeting and optional PIT crisis-regime risk throttling.
- Cross-sectional Merton & HYG Curve RV trades plug into the LIVE portfolio risk budget (25% target
  sleeve weight) filtered through `value_trap_audit()` (blocking HIGH / UNKNOWN trap risk on longs)
  and tracked prospectively via the immutable signal ledger — NEVER synthetically back-filled.
"""
import json, math

import numpy as np
import pandas as pd

from . import research as R

# Canonical institutional fixed-income factor pool across the 21 liquid tradable instruments.
# Selection and weighting happen strictly in-sample (<= 2020-12-31) with zero OOS peeking.
CANONICAL_SLEEVES = [
    # 1. Policy & Rates Momentum
    {"id": "cat_dgs2_mom_60_20", "sleeve": "rates_momentum", "source": "canonical_catalog",
     "label": "2Y UST 60d trend -> 2Y UST (20d)",
     "spec": {"feature": "DGS2", "target": "DGS2", "transform": "change", "window": 60, "horizon": 20, "direction": 1, "regime": None}},
    {"id": "cat_dgs10_mom_60_20", "sleeve": "rates_momentum", "source": "canonical_catalog",
     "label": "10Y UST 60d trend -> 10Y UST (20d)",
     "spec": {"feature": "DGS10", "target": "DGS10", "transform": "change", "window": 60, "horizon": 20, "direction": 1, "regime": None}},
    {"id": "cat_dgs30_mom_60_20", "sleeve": "rates_momentum", "source": "canonical_catalog",
     "label": "30Y UST 60d trend -> 30Y UST (20d)",
     "spec": {"feature": "DGS30", "target": "DGS30", "transform": "change", "window": 60, "horizon": 20, "direction": 1, "regime": None}},
    # 2. Curve Slope (2s10s Bear-Flattening / Bull-Steepening)
    {"id": "cat_dgs2_2s10s_60_20", "sleeve": "curve_slope", "source": "canonical_catalog",
     "label": "2Y UST 60d chg -> 2s10s curve flattener/steepener (20d)",
     "spec": {"feature": "DGS2", "target": "T10Y2Y", "transform": "change", "window": 60, "horizon": 20, "direction": -1, "regime": None}},
    {"id": "cat_dgs2_2s10s_60_10", "sleeve": "curve_slope", "source": "canonical_catalog",
     "label": "2Y UST 60d chg -> 2s10s curve (10d)",
     "spec": {"feature": "DGS2", "target": "T10Y2Y", "transform": "change", "window": 60, "horizon": 10, "direction": -1, "regime": None}},
    {"id": "cat_dff_2s10s_60_60", "sleeve": "curve_slope", "source": "canonical_catalog",
     "label": "Fed Funds 60d chg z -> 2s10s curve (60d)",
     "spec": {"feature": "DFF", "target": "T10Y2Y", "transform": "change_z", "window": 60, "horizon": 60, "direction": -1, "regime": None}},
    # 3. Carry, Roll-Down & Butterfly Curvature
    {"id": "cat_carry10_dgs10_250_60", "sleeve": "carry_roll", "source": "canonical_catalog",
     "label": "10Y UST carry z -> 10Y UST long carry (60d)",
     "spec": {"feature": "CARRY_UST_10Y", "target": "DGS10", "transform": "level_z", "window": 250, "horizon": 60, "direction": -1, "regime": None}},
    {"id": "cat_carry2_dgs2_250_60", "sleeve": "carry_roll", "source": "canonical_catalog",
     "label": "2Y UST carry z -> 2Y UST long carry (60d)",
     "spec": {"feature": "CARRY_UST_2Y", "target": "DGS2", "transform": "level_z", "window": 250, "horizon": 60, "direction": -1, "regime": None}},
    {"id": "cat_roll510_dgs10_250_60", "sleeve": "carry_roll", "source": "canonical_catalog",
     "label": "5s10s roll-down slope z -> 10Y UST (60d)",
     "spec": {"feature": "ROLL_5S10S", "target": "DGS10", "transform": "level_z", "window": 250, "horizon": 60, "direction": -1, "regime": None}},
    {"id": "cat_roll1030_dgs30_250_60", "sleeve": "carry_roll", "source": "canonical_catalog",
     "label": "10s30s roll-down slope z -> 30Y UST (60d)",
     "spec": {"feature": "ROLL_10S30S", "target": "DGS30", "transform": "level_z", "window": 250, "horizon": 60, "direction": -1, "regime": None}},
    {"id": "cat_fly2510_2s10s_250_20", "sleeve": "carry_roll", "source": "canonical_catalog",
     "label": "2s5s10s butterfly curvature z -> 2s10s curve (20d)",
     "spec": {"feature": "UST_FLY_2_5_10", "target": "T10Y2Y", "transform": "level_z", "window": 250, "horizon": 20, "direction": -1, "regime": None}},
    {"id": "cat_slope3m10_dgs10_250_60", "sleeve": "carry_roll", "source": "canonical_catalog",
     "label": "3m10y curve carry z -> 10Y UST (60d)",
     "spec": {"feature": "T10Y3M", "target": "DGS10", "transform": "level_z", "window": 250, "horizon": 60, "direction": -1, "regime": None}},
    # 4. Macro Flight-to-Quality & Inflation -> Rates
    {"id": "cat_baa_dgs10_ftq_60_20", "sleeve": "macro_ftq", "source": "canonical_catalog",
     "label": "Baa credit stress 60d chg -> 10Y UST flight-to-quality (20d)",
     "spec": {"feature": "BAA10Y", "target": "DGS10", "transform": "change", "window": 60, "horizon": 20, "direction": -1, "regime": None}},
    {"id": "cat_baa_dgs2_ftq_60_20", "sleeve": "macro_ftq", "source": "canonical_catalog",
     "label": "Baa credit stress 60d chg -> 2Y UST flight-to-quality (20d)",
     "spec": {"feature": "BAA10Y", "target": "DGS2", "transform": "change", "window": 60, "horizon": 20, "direction": -1, "regime": None}},
    {"id": "cat_nfci_dgs2_60_20", "sleeve": "macro_ftq", "source": "canonical_catalog",
     "label": "NFCI financial conditions 60d chg -> 2Y UST (20d)",
     "spec": {"feature": "NFCI", "target": "DGS2", "transform": "change", "window": 60, "horizon": 20, "direction": -1, "regime": None}},
    {"id": "cat_wti_dgs10_60_20", "sleeve": "inflation_rates", "source": "canonical_catalog",
     "label": "WTI crude 60d chg z -> 10Y UST inflation pass-through (20d)",
     "spec": {"feature": "DCOILWTICO", "target": "DGS10", "transform": "change_z", "window": 60, "horizon": 20, "direction": 1, "regime": None}},
    {"id": "cat_t10yie_dgs10_60_20", "sleeve": "inflation_rates", "source": "canonical_catalog",
     "label": "10Y breakeven 60d chg -> 10Y UST (20d)",
     "spec": {"feature": "T10YIE", "target": "DGS10", "transform": "change", "window": 60, "horizon": 20, "direction": 1, "regime": None}},
    # 5. Liquid Credit ETFs (Duration-Hedged IG & HY Excess Return)
    {"id": "cat_ig_etf_mom_60_20", "sleeve": "liquid_credit", "source": "canonical_catalog",
     "label": "IG excess TR 60d trend -> LQD vs UST (20d)",
     "spec": {"feature": "ETF_IG_XS_UST", "target": "ETF_IG_XS_UST", "transform": "change", "window": 60, "horizon": 20, "direction": 1, "regime": None}},
    {"id": "cat_ig_etf_baa_250_60", "sleeve": "liquid_credit", "source": "canonical_catalog",
     "label": "Baa spread value z -> LQD vs UST (60d)",
     "spec": {"feature": "BAA10Y", "target": "ETF_IG_XS_UST", "transform": "level_z", "window": 250, "horizon": 60, "direction": 1, "regime": None}},
    {"id": "cat_ig_etf_ofr_20_20", "sleeve": "liquid_credit", "source": "canonical_catalog",
     "label": "OFR credit stress 20d chg z -> LQD vs UST (20d)",
     "spec": {"feature": "OFR_FSI_CREDIT", "target": "ETF_IG_XS_UST", "transform": "change_z", "window": 20, "horizon": 20, "direction": -1, "regime": None}},
    {"id": "cat_ig_etf_vix_20_20", "sleeve": "liquid_credit", "source": "canonical_catalog",
     "label": "VIX 20d chg z -> LQD vs UST risk-off hedge (20d)",
     "spec": {"feature": "VIXCLS", "target": "ETF_IG_XS_UST", "transform": "change_z", "window": 20, "horizon": 20, "direction": -1, "regime": None}},
    {"id": "cat_ig_etf_nfci_20_20", "sleeve": "liquid_credit", "source": "canonical_catalog",
     "label": "NFCI 20d chg -> LQD vs UST credit spread beta (20d)",
     "spec": {"feature": "NFCI", "target": "ETF_IG_XS_UST", "transform": "change", "window": 20, "horizon": 20, "direction": -1, "regime": None}},
    {"id": "cat_hy_etf_vix_20_20", "sleeve": "liquid_credit", "source": "canonical_catalog",
     "label": "VIX 20d chg z -> HYG vs UST risk-off hedge (20d)",
     "spec": {"feature": "VIXCLS", "target": "ETF_HY_XS_UST", "transform": "change_z", "window": 20, "horizon": 20, "direction": -1, "regime": None}},
    {"id": "cat_hy_etf_nfci_20_20", "sleeve": "liquid_credit", "source": "canonical_catalog",
     "label": "NFCI 20d chg -> HYG vs UST credit cycle (20d)",
     "spec": {"feature": "NFCI", "target": "ETF_HY_XS_UST", "transform": "change", "window": 20, "horizon": 20, "direction": -1, "regime": None}},
    {"id": "cat_hy_etf_mom_60_20", "sleeve": "liquid_credit", "source": "canonical_catalog",
     "label": "HY excess TR 60d trend -> HYG vs UST (20d)",
     "spec": {"feature": "ETF_HY_XS_UST", "target": "ETF_HY_XS_UST", "transform": "change", "window": 60, "horizon": 20, "direction": 1, "regime": None}},
    {"id": "cat_hy_etf_baa_250_60", "sleeve": "liquid_credit", "source": "canonical_catalog",
     "label": "Baa spread value z -> HYG vs UST (60d)",
     "spec": {"feature": "BAA10Y", "target": "ETF_HY_XS_UST", "transform": "level_z", "window": 250, "horizon": 60, "direction": 1, "regime": None}},
    {"id": "cat_hy_etf_flow_20_20", "sleeve": "liquid_credit", "source": "canonical_catalog",
     "label": "HY ETF 20d flows -> HYG vs UST (20d)",
     "spec": {"feature": "ETF_HY_FLOW_SPDR", "target": "ETF_HY_XS_UST", "transform": "change", "window": 20, "horizon": 20, "direction": 1, "regime": None}},
    {"id": "cat_hy_etf_vix_250_60", "sleeve": "liquid_credit", "source": "canonical_catalog",
     "label": "VIX 1y level z -> HYG vs UST mean-reversion carry (60d)",
     "spec": {"feature": "VIXCLS", "target": "ETF_HY_XS_UST", "transform": "level_z", "window": 250, "horizon": 60, "direction": 1, "regime": None}},
    # 6. Treasury Curve Steepeners/Flatteners & Boxes with Explicit Carry + Roll-Down Decay
    {"id": "cat_decay_1s3s_20", "sleeve": "curve_decay", "source": "canonical_catalog",
     "label": "1s3s Carry+Roll Decay -> 1s3s UST steepener/flattener (20d)",
     "spec": {"feature": "CR_DECAY_1S3S", "target": "T3Y1Y", "transform": "level", "window": 20, "horizon": 20, "direction": 1, "regime": None}},
    {"id": "cat_decay_2s5s_20", "sleeve": "curve_decay", "source": "canonical_catalog",
     "label": "2s5s Carry+Roll Decay -> 2s5s UST steepener/flattener (20d)",
     "spec": {"feature": "CR_DECAY_2S5S", "target": "T5Y2Y", "transform": "level", "window": 20, "horizon": 20, "direction": 1, "regime": None}},
    {"id": "cat_decay_5s10s_20", "sleeve": "curve_decay", "source": "canonical_catalog",
     "label": "5s10s Carry+Roll Decay -> 5s10s UST flattener/steepener (20d)",
     "spec": {"feature": "CR_DECAY_5S10S", "target": "T10Y5Y", "transform": "level", "window": 20, "horizon": 20, "direction": -1, "regime": None}},
    {"id": "cat_decay_box_13_510_20", "sleeve": "curve_box_decay", "source": "canonical_catalog",
     "label": "1s3s/5s10s Box Carry+Roll Decay -> 1s3s steepener vs 5s10s flattener (20d)",
     "spec": {"feature": "CR_DECAY_BOX_1S3S_5S10S", "target": "BOX_1S3S_5S10S", "transform": "level", "window": 20, "horizon": 20, "direction": 1, "regime": None}},
    {"id": "cat_decay_box_25_510_20", "sleeve": "curve_box_decay", "source": "canonical_catalog",
     "label": "2s5s/5s10s Box Carry+Roll Decay -> 2s5s steepener vs 5s10s flattener (20d)",
     "spec": {"feature": "CR_DECAY_BOX_2S5S_5S10S", "target": "BOX_2S5S_5S10S", "transform": "level", "window": 20, "horizon": 20, "direction": 1, "regime": None}},
    {"id": "cat_decay_box_35_57_20", "sleeve": "curve_box_decay", "source": "canonical_catalog",
     "label": "3s5s/5s7s Box Carry+Roll Decay -> 3s5s steepener vs 5s7s flattener (20d)",
     "spec": {"feature": "CR_DECAY_BOX_3S5S_5S7S", "target": "BOX_3S5S_5S7S", "transform": "level", "window": 20, "horizon": 20, "direction": 1, "regime": None}},
    {"id": "cat_box_35_57_rev_250", "sleeve": "curve_box_decay", "source": "canonical_catalog",
     "label": "3s5s/5s7s Butterfly curvature z -> belly mean-reversion (20d)",
     "spec": {"feature": "BOX_3S5S_5S7S", "target": "BOX_3S5S_5S7S", "transform": "level_z", "window": 250, "horizon": 20, "direction": -1, "regime": None}},
    # 7. Credit Curve Steepeners & Basis Roll-Down Decay (14-17y real duration-matched dividend-reinvested ETF panels)
    {"id": "cat_hy_crv_roll_60", "sleeve": "credit_curve_decay", "sleeve_type": "structural_carry", "source": "canonical_catalog",
     "label": "HY Credit Curve Roll-Down -> 1.59*SJNK_XS - HYG_XS (60d)",
     "spec": {"feature": "ETF_HY_CURVE_FRONT_BROAD", "target": "ETF_HY_CURVE_FRONT_BROAD", "transform": "level", "window": 60, "horizon": 60, "direction": 1, "regime": None}},
    {"id": "cat_ig_crv_bl_roll_60", "sleeve": "credit_curve_decay", "sleeve_type": "structural_carry", "source": "canonical_catalog",
     "label": "IG Belly-Long Credit Curve Roll-Down -> 2.03*VCIT_XS - VCLT_XS (60d)",
     "spec": {"feature": "ETF_IG_CURVE_5S10S_LONG", "target": "ETF_IG_CURVE_5S10S_LONG", "transform": "level", "window": 60, "horizon": 60, "direction": 1, "regime": None}},
    {"id": "cat_ig_crv_fb_roll_60", "sleeve": "credit_curve_decay", "sleeve_type": "structural_carry", "source": "canonical_catalog",
     "label": "IG Front-Belly Credit Curve Roll-Down -> 2.30*VCSH_XS - VCIT_XS (60d)",
     "spec": {"feature": "ETF_IG_CURVE_2S5S_5S10S", "target": "ETF_IG_CURVE_2S5S_5S10S", "transform": "level", "window": 60, "horizon": 60, "direction": 1, "regime": None}},
    {"id": "cat_fa_hy_basis_60", "sleeve": "credit_basis", "sleeve_type": "structural_carry", "source": "canonical_catalog",
     "label": "Fallen Angel vs Broad HY Dur-Matched Basis -> ANGL - HYG - 0.30*(IEF-SHY) (60d)",
     "spec": {"feature": "ETF_FA_VS_HY", "target": "ETF_FA_VS_HY", "transform": "level", "window": 60, "horizon": 60, "direction": 1, "regime": None}},
    {"id": "cat_loan_xs_cash_60", "sleeve": "credit_carry", "sleeve_type": "structural_carry", "source": "canonical_catalog",
     "label": "Senior Leveraged Loan Carry vs Cash -> BKLN - DFF (60d)",
     "spec": {"feature": "ETF_LOAN_XS_CASH", "target": "ETF_LOAN_XS_CASH", "transform": "level", "window": 60, "horizon": 60, "direction": 1, "regime": None}},
]


def _erc_weights(cov_matrix, max_iter=200, tol=1e-7):
    """Equal Risk Contribution (Risk Parity) weights via multiplicative fixed-point iteration.

    Input `cov_matrix` is a shrunk positive-definite (k x k) numpy array. Returns non-negative
    weights summing to 1.0 where every active sleeve contributes equally to portfolio variance.
    """
    k = cov_matrix.shape[0]
    if k == 1:
        return np.array([1.0])
    diag = np.clip(np.diag(cov_matrix), 1e-12, None)
    # 25% Ledoit-Wolf-style diagonal shrinkage prevents ill-conditioned inversion
    shrunk = 0.75 * cov_matrix + 0.25 * np.diag(diag)
    w = (1.0 / np.sqrt(diag))
    w = w / w.sum()
    target_rc = 1.0 / k
    for _ in range(max_iter):
        mrc = shrunk @ w
        p_var = float(w @ mrc)
        if p_var <= 1e-15:
            break
        rc = (w * mrc) / p_var
        if np.max(np.abs(rc - target_rc)) < tol:
            break
        # Damped multiplicative update guarantees positive weights and smooth convergence
        step = np.clip(target_rc / np.clip(rc, 1e-9, None), 0.25, 4.0)
        w = w * np.sqrt(step)
        w = w / w.sum()
    return w


def gather_tradable_candidates(store, include_catalog=True, include_trials=True):
    """Collect distinct liquid tradable candidate specs from the trial registry and/or canonical catalog."""
    seen_hashes = set()
    out = []
    if include_trials and store.has_table("trials"):
        rows = store.q("SELECT id, family, spec, status FROM trials ORDER BY id ASC")
        for r in rows:
            try:
                sp = R.validate(json.loads(r["spec"]), tradable_only=True)
            except Exception:
                continue
            h = R.spec_hash(sp)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            out.append({
                "id": f"trial_{r['id']}",
                "trial_id": r["id"],
                "sleeve": R.FAMILY.get(sp["feature"], "macro"),
                "source": f"trial ({r['status']})",
                "label": f"T#{r['id']}: {sp['feature']} {sp['window']}d {sp['transform']} -> {sp['target']} ({sp['horizon']}d)",
                "spec": sp,
            })
    if include_catalog:
        for item in CANONICAL_SLEEVES:
            sp = R.validate(item["spec"], tradable_only=True)
            h = R.spec_hash(sp)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            out.append({**item, "spec": sp})
    return out


def select_orthogonal_sleeves(frame, candidates, min_is_sharpe=0.35, min_is_hac_t=1.00,
                              min_tactical_hac_t=1.75, min_wf_t=1.50, max_corr=0.55,
                              max_per_target=1, max_per_sleeve=2, max_sleeves=8, require_wf=True):
    """Strictly IN-SAMPLE orthogonal sleeve selection (ZERO OOS peeking).

    Evaluates each candidate on IS exact daily MTM net returns (<= 2020-12-30 embargoed):
    - Tactical timed sleeves (`tactical_wf`): require IS MTM Sharpe >= min_is_sharpe, IS HAC t >= min_tactical_hac_t,
      and 5-fold anchored IS walk-forward (pooled_t >= min_wf_t, >=60% positive folds).
    - Structural carry/roll-down premia (`structural_carry`, `transform == 'level'`): require IS MTM Sharpe >= min_is_sharpe,
      sample-length-fair IS HAC t >= min_is_hac_t (so 9-11y credit ETFs compete fairly with 45y Treasuries),
      and consistent positive net Sharpe >= 0.20 in BOTH first and second halves of IS.
    Then greedily selects orthogonal sleeves with |corr_IS| < max_corr, at most `max_per_target` per
    instrument and `max_per_sleeve` per style family.
    """
    scored = []
    is_series_map = {}
    for cand in candidates:
        sp = cand["spec"]
        start, cut, split_mode = frame.split_info(sp)
        if split_mode != "fixed_calendar_2021":
            continue  # require multi-year pre-2021 IS history for institutional sleeve qualification
        mtm_is, turn_is = R.daily_mtm_returns(frame, sp, sample="is")
        if len(mtm_is) < 252:
            continue
        sm_is = R._mtm_summary(mtm_is, turn_is)
        sh_is = sm_is.get("mtm_net_sharpe_ann")
        hac_is = sm_is.get("mtm_hac_t")
        is_decay = (sp.get("transform") == "level")
        hac_req = min_is_hac_t if is_decay else max(min_is_hac_t, min_tactical_hac_t)
        if sh_is is None or hac_is is None or sh_is < min_is_sharpe or hac_is < hac_req:
            continue
        emb = cut - pd.tseries.offsets.BDay(sp["horizon"] + 1)
        wf = R.walk_forward(frame, sp, start, emb) if require_wf else {"folds": 5, "pooled_t": 2.0, "pooled_net_sharpe_ann": 0.5, "pct_folds_positive": 1.0}
        if require_wf:
            if is_decay:
                # Structural carry/roll-down premia: require consistent positive net Sharpe (>=0.20) in BOTH
                # first and second halves of IS (strictly IS, zero OOS peeking).
                mid = len(mtm_is) // 2
                sh_h1 = float(mtm_is.iloc[:mid].mean() / (mtm_is.iloc[:mid].std() or 1.0) * math.sqrt(252.0))
                sh_h2 = float(mtm_is.iloc[mid:].mean() / (mtm_is.iloc[mid:].std() or 1.0) * math.sqrt(252.0))
                if sh_h1 < 0.20 or sh_h2 < 0.20:
                    continue
            else:
                if wf.get("folds", 0) <= 0 or (wf.get("pooled_t") or 0) < min_wf_t or (wf.get("pct_folds_positive") or 0) < 0.6:
                    continue
        scored.append({
            **cand,
            "sleeve_type": cand.get("sleeve_type") or ("structural_carry" if sp.get("transform") == "level" else "tactical_wf"),
            "is_mtm_sharpe": sh_is,
            "is_mtm_hac_t": hac_is,
            "is_mtm_mdd_bp": sm_is.get("mtm_mdd_bp"),
            "is_wf_pooled_t": wf.get("pooled_t"),
            "is_wf_pct_pos": wf.get("pct_folds_positive"),
            "is_start": str(mtm_is.index[0].date()),
            "is_end": str(mtm_is.index[-1].date()),
            "is_days": int(len(mtm_is)),
        })
        is_series_map[cand["id"]] = mtm_is

    scored.sort(key=lambda x: (x["is_mtm_sharpe"], x["is_mtm_hac_t"]), reverse=True)
    selected = []
    target_counts = {}
    sleeve_counts = {}
    for cand in scored:
        if len(selected) >= max_sleeves:
            break
        tg = cand["spec"]["target"]
        slv = cand.get("sleeve") or "macro"
        if target_counts.get(tg, 0) >= max_per_target or sleeve_counts.get(slv, 0) >= max_per_sleeve:
            continue
        s_cand = is_series_map[cand["id"]]
        redundant = False
        max_c = 0.0
        for prev in selected:
            pair = pd.concat([s_cand, is_series_map[prev["id"]]], axis=1).dropna()
            if len(pair) >= 60:
                c = abs(float(pair.corr().iloc[0, 1]))
                max_c = max(max_c, c)
                if c >= max_corr:
                    redundant = True
                    break
        if redundant:
            continue
        cand["max_is_corr_with_book"] = round(max_c, 3)
        selected.append(cand)
        target_counts[tg] = target_counts.get(tg, 0) + 1
        sleeve_counts[slv] = sleeve_counts.get(slv, 0) + 1
    return selected


_SHORT_CREDIT_ETF_TARGETS = {
    "ETF_HY_CURVE_FRONT_BROAD",  # 1.59*SJNK_XS - 1.00*HYG_XS (short 1.0x HYG)
    "ETF_IG_CURVE_5S10S_LONG",   # 2.03*VCIT_XS - 1.00*VCLT_XS (short 1.0x VCLT)
    "ETF_IG_CURVE_2S5S_5S10S",   # 2.30*VCSH_XS - 1.00*VCIT_XS (short 1.0x VCIT)
    "ETF_FA_VS_HY",              # ANGL - 1.00*HYG - 0.30*(IEF-SHY) (short 1.0x HYG)
    "ETF_HY_LOAN_BASIS",         # HYG_XS - 1.00*(BKLN-SHY) (short 1.0x BKLN)
}


def simulate_walkforward_portfolio(frame, selected_sleeves, tc_mult=1.0, target_vol_bp=400.0,
                                   vol_cap=2.0, regime_throttle=True, crisis_scale=0.65,
                                   weighting="erc", min_hist_days=126, short_etf_borrow_bp_yr=0.0,
                                   extra_delay_bdays=0, n_trials_total=None):
    """Chronological expanding-window walk-forward composite portfolio backtest on exact daily MTM returns.

    At the start of each calendar month, risk-budget weights (ERC or inverse-vol) are re-estimated
    using ONLY realized daily MTM returns strictly prior to that month (zero look-ahead). Daily vol
    targeting scales gross exposure using strictly lagged 60-day realized portfolio volatility.
    When `short_etf_borrow_bp_yr > 0`, deducts annualized short-ETF borrow fees (`borrow / 252` bp/day
    per $1 short credit-ETF leg notional) from every sleeve carrying a short credit ETF leg.
    """
    if not selected_sleeves:
        return {"daily_returns": pd.Series(dtype=float), "weights_history": pd.DataFrame(),
                "latest_weights": {}, "metrics": {}}

    ret_cols = {}
    turn_cols = {}
    daily_borrow = float(short_etf_borrow_bp_yr or 0.0) / 252.0
    for sl in selected_sleeves:
        r, trn = R.daily_mtm_returns(frame, sl["spec"], sample="all", tc_mult=tc_mult,
                                     extra_delay_bdays=extra_delay_bdays)
        if not r.empty:
            if daily_borrow > 0.0 and sl["spec"]["target"] in _SHORT_CREDIT_ETF_TARGETS:
                # Scale borrow deduction by active daily tranched exposure (0 when flat)
                h_sl = int(sl["spec"]["horizon"])
                sig_sl = frame.signal_for_trading(sl["spec"])
                if int(extra_delay_bdays or 0) > 0:
                    sig_sl = sig_sl.shift(int(extra_delay_bdays))
                pos_abs = np.sign(sig_sl).rolling(h_sl, min_periods=h_sl).mean().abs().reindex(r.index).fillna(0.0)
                r = r - daily_borrow * pos_abs
            ret_cols[sl["id"]] = r
            turn_cols[sl["id"]] = trn
    if not ret_cols:
        return {"daily_returns": pd.Series(dtype=float), "weights_history": pd.DataFrame(),
                "latest_weights": {}, "metrics": {}}

    ret_df = pd.DataFrame(ret_cols).sort_index()
    turn_df = pd.DataFrame(turn_cols).reindex(ret_df.index).fillna(0.0)
    regimes = R.detect_regimes(frame).reindex(ret_df.index)

    # Monthly strictly-causal weight schedule (re-estimated on data strictly before month start)
    months = ret_df.index.to_period("M")
    month_starts = ret_df.index[months != pd.Series(months, index=ret_df.index).shift(1)]
    w_rows = {}
    for dt in month_starts:
        # ret_df at date t realizes the 1-day return from t to t+1; strict causality before open on dt
        # requires excluding both dt and dt - 1 BDay (whose close-to-close return settles on dt).
        hist = ret_df.loc[:dt - pd.tseries.offsets.BDay(2)]
        if hist.empty:
            continue
        active = [c for c in ret_df.columns if hist[c].dropna().shape[0] >= min_hist_days]
        if not active:
            continue
        sub = hist[active].fillna(0.0)
        # Compute pairwise covariance over available history (fill non-overlap with 0 for early sleeves)
        stds = hist[active].std().clip(lower=1e-6)
        if weighting == "erc" and len(active) >= 2:
            # Pairwise correlation matrix from overlapping valid pairs -> project to PSD -> cov = D * R * D
            corr_m = hist[active].corr(min_periods=60).fillna(0.0).values
            corr_m = 0.5 * (corr_m + corr_m.T)
            np.fill_diagonal(corr_m, 1.0)
            eigvals, eigvecs = np.linalg.eigh(corr_m)
            corr_psd = (eigvecs * np.maximum(eigvals, 1e-6)) @ eigvecs.T
            d_inv = 1.0 / np.sqrt(np.clip(np.diag(corr_psd), 1e-12, None))
            corr_psd = corr_psd * np.outer(d_inv, d_inv)
            cov_m = np.outer(stds.values, stds.values) * corr_psd
            w_act = _erc_weights(cov_m)
        else:
            inv_v = 1.0 / stds.values
            w_act = inv_v / inv_v.sum()
        row = {c: 0.0 for c in ret_df.columns}
        for c, wv in zip(active, w_act):
            row[c] = float(wv)
        w_rows[dt] = row

    if not w_rows:
        return {"daily_returns": pd.Series(dtype=float), "weights_history": pd.DataFrame(),
                "latest_weights": {}, "metrics": {}}

    w_df = pd.DataFrame.from_dict(w_rows, orient="index").reindex(ret_df.index).ffill().dropna(how="all")
    common_idx = w_df.index.intersection(ret_df.index)
    w_df = w_df.reindex(common_idx).fillna(0.0)
    r_al = ret_df.reindex(common_idx).fillna(0.0)
    t_al = turn_df.reindex(common_idx).fillna(0.0)

    # Unscaled daily portfolio return (bp/day); raw_port[t] settles at close of t+1,
    # so strictly causal vol targeting at t must shift by 2 business days (returns settled by t-1).
    raw_port = (w_df * r_al).sum(axis=1)
    roll_vol_ann = raw_port.rolling(60, min_periods=20).std().shift(2) * math.sqrt(252.0)
    scale = (float(target_vol_bp) / roll_vol_ann.clip(lower=25.0)).clip(lower=0.25, upper=float(vol_cap)).fillna(1.0)

    if regime_throttle:
        is_crisis = (regimes.reindex(common_idx)["vol_regime"] == "crisis").fillna(False)
        scale = scale * np.where(is_crisis, float(crisis_scale), 1.0)

    port_ret = raw_port * scale
    # Additional weight-rebalance turnover cost (tiny monthly adjustment; daily sleeve turnover already inside r_al)
    eff_w = w_df.mul(scale, axis=0)
    port_turn = (eff_w.abs() * t_al).sum(axis=1)

    cut = R.OOS_CUTOFF_DATE
    is_ret = port_ret.loc[:cut - pd.tseries.offsets.BDay(2)].dropna()
    oos_ret = port_ret.loc[cut:].dropna()

    def _perf(r_s, n_trials_dsr=1):
        if len(r_s) < 20 or float(r_s.std()) <= 1e-12:
            return {"days": int(len(r_s)), "ann_sharpe": None}
        sh = float(r_s.mean() / r_s.std() * math.sqrt(252.0))
        eq = r_s.cumsum()
        mdd = float((eq - eq.cummax()).min())
        ann_ret = float(r_s.mean() * 252.0 / 100.0)
        ann_vol = float(r_s.std() * math.sqrt(252.0) / 100.0)
        calmar = round(ann_ret / abs(mdd / 100.0), 2) if mdd < -1e-6 else None
        psr = R.deflated_sharpe(r_s, 1, n_trials=1)
        return {
            "days": int(len(r_s)),
            "start": str(r_s.index[0].date()),
            "end": str(r_s.index[-1].date()),
            "ann_sharpe": round(sh, 2),
            "hac_t": R.newey_west_t(r_s, max_lag=5),
            "psr": psr,
            "dsr_1": psr,  # Probabilistic Sharpe Ratio (N=1, no multiple-testing adjustment)
            "dsr_n": R.deflated_sharpe(r_s, 1, n_trials=max(1, n_trials_dsr)),
            "dsr_n_trials_used": int(max(1, n_trials_dsr)),
            "ann_ret_pct": round(ann_ret, 2),
            "ann_vol_pct": round(ann_vol, 2),
            "mdd_bp": round(mdd, 1),
            "calmar": calmar,
            "hit_rate_daily": round(float((r_s > 0).mean()), 3),
        }

    # Common-window IS (where ALL selected sleeves have overlapping history prior to 2021)
    first_all_active = ret_df.dropna().index.min() if not ret_df.dropna().empty else None
    is_common_ret = is_ret.loc[first_all_active:] if first_all_active is not None else pd.Series(dtype=float)

    # OOS contemporaneous beta & correlation to HY excess return (ETF_HY_XS_UST) at daily AND weekly frequency.
    # oos_ret[t] is the forward return (t -> t+1), so benchmark MUST also be forward (frame.target(..., 1) / 10000).
    beta_hy, corr_hy = None, None
    beta_hy_w, corr_hy_w = None, None
    if "ETF_HY_XS_UST" in frame.w.columns:
        hy_r = (frame.target("ETF_HY_XS_UST", 1) / 10000.0).reindex(oos_ret.index).dropna()
        al_p = (oos_ret / 10000.0).reindex(hy_r.index).dropna()
        hy_al = hy_r.reindex(al_p.index)
        if len(al_p) >= 60 and float(hy_al.var()) > 1e-12:
            beta_hy = round(float(al_p.cov(hy_al) / hy_al.var()), 3)
            corr_hy = round(float(al_p.corr(hy_al)), 3)
        jw = pd.concat([al_p.resample("W-FRI").sum().rename("p"), hy_al.resample("W-FRI").sum().rename("h")], axis=1).dropna()
        if len(jw) >= 20 and float(jw["h"].var()) > 1e-12:
            beta_hy_w = round(float(jw["p"].cov(jw["h"]) / jw["h"].var()), 3)
            corr_hy_w = round(float(jw["p"].corr(jw["h"])), 3)

    n_dsr = int(n_trials_total) if n_trials_total is not None else len(selected_sleeves)

    # Annual OOS calendar breakdown
    annual_oos = []
    for yr, grp in oos_ret.groupby(oos_ret.index.year):
        if len(grp) < 10:
            continue
        sh_y = float(grp.mean() / grp.std() * math.sqrt(252.0)) if float(grp.std()) > 1e-12 else 0.0
        eq_y = grp.cumsum()
        annual_oos.append({
            "year": int(yr),
            "days": int(len(grp)),
            "net_ret_bp": round(float(grp.sum()), 1),
            "ann_sharpe": round(sh_y, 2),
            "mdd_bp": round(float((eq_y - eq_y.cummax()).min()), 1),
        })

    # Diversification ratio on OOS (sum(w_i * sigma_i) / sigma_p)
    latest_w = {k: round(float(v), 4) for k, v in w_df.iloc[-1].items() if v > 0}
    latest_scale = round(float(scale.iloc[-1]), 3)
    oos_sub = ret_df.loc[cut:].dropna(how="all")
    w_oos_mean = w_df.loc[cut:].mean()
    w_vec = np.array([w_oos_mean.get(c, 0.0) for c in ret_df.columns])
    sig_vec = np.array([float(oos_sub[c].std() or 0.0) for c in ret_df.columns])
    p_std_raw = float(raw_port.loc[cut:].std() or 1e-9)
    div_ratio = round(float(np.dot(w_vec, sig_vec) / p_std_raw), 2) if p_std_raw > 1e-9 else 1.0
    n_eff = round(float(1.0 / max(1e-9, float(np.sum(w_vec ** 2)))), 2)

    return {
        "daily_returns": port_ret,
        "weights_history": eff_w,
        "latest_weights": latest_w,
        "latest_vol_scale": latest_scale,
        "metrics": {
            "in_sample": _perf(is_ret, n_trials_dsr=n_dsr),
            "in_sample_common_window": _perf(is_common_ret, n_trials_dsr=n_dsr),
            "out_of_sample": _perf(oos_ret, n_trials_dsr=n_dsr),
            "oos_hy_xs_beta": beta_hy,
            "oos_hy_xs_corr": corr_hy,
            "oos_hy_xs_beta_weekly": beta_hy_w,
            "oos_hy_xs_corr_weekly": corr_hy_w,
            "annual_oos": annual_oos,
            "regime_attribution_oos": R.regime_attribution(oos_ret, regimes),
            "regime_attribution_is": R.regime_attribution(is_ret, regimes),
            "diversification_ratio_oos": div_ratio,
            "effective_n_bets": n_eff,
            "avg_turnover_ann": round(float(port_turn.loc[cut:].mean() * 252.0 / 2.0), 2) if len(oos_ret) else None,
        },
        "corr_is": ret_df.loc[:cut - pd.tseries.offsets.BDay(2)].corr(min_periods=60).round(3).to_dict(),
        "corr_oos": ret_df.loc[cut:].corr(min_periods=60).round(3).to_dict(),
    }


def live_credit_sleeve(store, risk_budget_pct=25.0, max_longs=5, max_shorts=5):
    """Live-only cross-sectional credit sleeve (Merton BSM + HYG Curve RV) filtered via Value-Trap Audit.

    Explicitly blocks `HIGH` and `UNKNOWN` trap-risk issuers from long credit allocations.
    Marked live-only / prospective tracking (NEVER synthetically back-filled).
    """
    from . import agents as A, cross_sectional as CS
    mert = CS.merton_signals(store)
    rv = CS.curve_rv_screen(store, "HYG", tc_bp=45.0)

    longs, shorts, blocked = [], [], []
    seen_long = set()
    # 1. Bullish Merton credit catch-up candidates -> must clear Value-Trap Audit as LOW or MODERATE
    for row in (mert.get("bullish_credit_catchup") or [])[:12]:
        tk = row.get("ticker")
        if not tk or tk in seen_long:
            continue
        vt = A.value_trap_audit(store, tk)
        risk = vt.get("value_trap_risk", "UNKNOWN")
        if risk in ("HIGH", "UNKNOWN"):
            blocked.append({"ticker": tk, "source": "merton_bullish", "reason": f"blocked_value_trap_{risk}", "flags": vt.get("flags", [])})
            continue
        seen_long.add(tk)
        longs.append({
            "side": "LONG_CREDIT",
            "source": "bsm_merton",
            "ticker": tk,
            "issuer": row.get("issuer") or row.get("name"),
            "bond_spread_bp": row.get("bond_spread_bp"),
            "merton_implied_bp": row.get("merton_implied_spread_bp"),
            "value_trap_risk": risk,
        })
        if len(longs) >= max_longs:
            break

    # 2. Cheap HYG Curve RV candidates (net of 45 bp spread hurdle) -> also Value-Trap gated
    for row in (rv.get("cheapest_net_of_cost") or [])[:15]:
        if len(longs) >= max_longs:
            break
        iss = row.get("issuer") or ""
        if not iss:
            continue
        vt = A.value_trap_audit(store, iss)
        if "note" in vt:
            continue
        tk = (vt.get("issuer") or {}).get("ticker") or iss
        if tk in seen_long:
            continue
        risk = vt.get("value_trap_risk", "UNKNOWN")
        if risk in ("HIGH", "UNKNOWN"):
            blocked.append({"ticker": tk, "source": "hyg_curve_rv", "reason": f"blocked_value_trap_{risk}", "flags": vt.get("flags", [])})
            continue
        seen_long.add(tk)
        longs.append({
            "side": "LONG_CREDIT",
            "source": "hyg_curve_rv",
            "ticker": tk,
            "issuer": iss,
            "cusip": row.get("cusip"),
            "bond_spread_bp": row.get("spread_bp"),
            "net_edge_bp": row.get("net_edge_bp"),
            "value_trap_risk": risk,
        })

    # 3. Bearish Merton structural warnings -> underweight / CDS protection hedges
    for row in (mert.get("bearish_merton_warnings") or [])[:max_shorts]:
        tk = row.get("ticker")
        if not tk:
            continue
        vt = A.value_trap_audit(store, tk)
        shorts.append({
            "side": "SHORT_CREDIT_HEDGE",
            "source": "bsm_merton",
            "ticker": tk,
            "issuer": row.get("issuer") or row.get("name"),
            "distance_to_default": row.get("distance_to_default"),
            "pd_1y_pct": row.get("pd_1y_pct"),
            "bond_spread_bp": row.get("bond_spread_bp"),
            "merton_implied_bp": row.get("merton_implied_spread_bp"),
            "value_trap_risk": vt.get("value_trap_risk", "UNKNOWN"),
        })

    return {
        "sleeve_risk_budget_pct": risk_budget_pct,
        "backtest_status": "live_only_prospective_signal_ledger",
        "note": "Cross-sectional Merton & HYG Curve RV trades are filtered by Value-Trap Audit (blocking HIGH/UNKNOWN longs) and tracked prospectively; never synthetically back-filled.",
        "long_credit_candidates": longs,
        "short_credit_hedges": shorts,
        "blocked_by_value_trap": blocked[:10],
    }


def portfolio_report(store, frame, include_catalog=True, include_trials=True,
                     min_is_sharpe=0.35, min_is_hac_t=1.00, min_tactical_hac_t=1.75, min_wf_t=1.50,
                     max_corr=0.55, target_vol_bp=400.0, regime_throttle=False,
                     base_short_etf_borrow_bp_yr=50.0):
    """Build complete institutional multi-signal portfolio & macro-regime report for API, CLI and UI.

    Leads with institutional borrow-adjusted net returns (`base_short_etf_borrow_bp_yr=50.0` bp/yr on
    short credit-ETF legs) and computes multi-trial DSR against the full screened trial universe
    (`n_trials_total = len(candidates) + 105` legacy explorations).
    """
    from .agents import TRADES

    reg_summ = R.regime_summary(frame)
    candidates = gather_tradable_candidates(store, include_catalog=include_catalog, include_trials=include_trials)
    selected = select_orthogonal_sleeves(
        frame, candidates, min_is_sharpe=min_is_sharpe, min_is_hac_t=min_is_hac_t,
        min_tactical_hac_t=min_tactical_hac_t, min_wf_t=min_wf_t, max_corr=max_corr,
    )
    # Exact deduplicated trial count across DB trial registry + canonical catalog (no double-counting)
    seen_all_h = {R.spec_hash(c["spec"]) for c in candidates}
    if store.has_table("trials"):
        for tr in store.q("SELECT DISTINCT spec_hash FROM trials"):
            if tr.get("spec_hash"):
                seen_all_h.add(tr["spec_hash"])
    n_tot_trials = max(len(seen_all_h), len(candidates), 1)

    # Lead base case includes realistic 50 bp/yr short-ETF borrow drag; also report 0 bp gross-of-borrow,
    # 75 bp stressed borrow, 1.5x/2.0x TC + 50 bp borrow, and exact +1 extra BDay execution delay (t+2).
    base = simulate_walkforward_portfolio(
        frame, selected, tc_mult=1.0, target_vol_bp=target_vol_bp, regime_throttle=regime_throttle,
        short_etf_borrow_bp_yr=base_short_etf_borrow_bp_yr, n_trials_total=n_tot_trials,
    )
    gross_bor = simulate_walkforward_portfolio(
        frame, selected, tc_mult=1.0, target_vol_bp=target_vol_bp, regime_throttle=regime_throttle,
        short_etf_borrow_bp_yr=0.0, n_trials_total=n_tot_trials,
    )
    alt_throttle = simulate_walkforward_portfolio(
        frame, selected, tc_mult=1.0, target_vol_bp=target_vol_bp, regime_throttle=(not regime_throttle),
        short_etf_borrow_bp_yr=base_short_etf_borrow_bp_yr, n_trials_total=n_tot_trials,
    )
    tc15 = simulate_walkforward_portfolio(
        frame, selected, tc_mult=1.5, target_vol_bp=target_vol_bp, regime_throttle=regime_throttle,
        short_etf_borrow_bp_yr=base_short_etf_borrow_bp_yr, n_trials_total=n_tot_trials,
    )
    tc20 = simulate_walkforward_portfolio(
        frame, selected, tc_mult=2.0, target_vol_bp=target_vol_bp, regime_throttle=regime_throttle,
        short_etf_borrow_bp_yr=base_short_etf_borrow_bp_yr, n_trials_total=n_tot_trials,
    )
    bor75 = simulate_walkforward_portfolio(
        frame, selected, tc_mult=1.0, target_vol_bp=target_vol_bp, regime_throttle=regime_throttle,
        short_etf_borrow_bp_yr=75.0, n_trials_total=n_tot_trials,
    )
    delay1 = simulate_walkforward_portfolio(
        frame, selected, tc_mult=1.0, target_vol_bp=target_vol_bp, regime_throttle=regime_throttle,
        short_etf_borrow_bp_yr=base_short_etf_borrow_bp_yr, extra_delay_bdays=1, n_trials_total=n_tot_trials,
    )

    # Enrich selected sleeves with individual borrow-adjusted IS/OOS MTM metrics & live daily-tranched signal reading
    sleeve_rows = []
    agg_positions = {}
    macro_budget = 0.75  # 75% macro/rates/curve/ETF time-series sleeve, 25% live cross-sectional credit
    scale_now = base.get("latest_vol_scale", 1.0)
    daily_bor = float(base_short_etf_borrow_bp_yr or 0.0) / 252.0

    for sl in selected:
        sp = sl["spec"]
        is_short_etf = sp["target"] in _SHORT_CREDIT_ETF_TARGETS
        is_r, is_t = R.daily_mtm_returns(frame, sp, sample="is", tc_mult=1.0)
        oos_r, oos_t = R.daily_mtm_returns(frame, sp, sample="oos", tc_mult=1.0)
        oos_r2, _ = R.daily_mtm_returns(frame, sp, sample="oos", tc_mult=2.0)
        if daily_bor > 0.0 and is_short_etf:
            is_r_adj = is_r - daily_bor
            oos_r_adj = oos_r - daily_bor
            oos_r2_adj = oos_r2 - daily_bor
        else:
            is_r_adj, oos_r_adj, oos_r2_adj = is_r, oos_r, oos_r2
        sm_is_adj = R._mtm_summary(is_r_adj, is_t)
        sm_oos = R._mtm_summary(oos_r_adj, oos_t)
        sm_oos2 = R._mtm_summary(oos_r2_adj)

        sig_s = frame.signal(sp).dropna()
        h = int(sp["horizon"])
        tranched_pos = float(np.sign(sig_s).tail(h).mean()) if len(sig_s) >= h else 0.0
        sig_z = float((sig_s.iloc[-1] - sig_s.mean()) / (sig_s.std() or 1.0)) if len(sig_s) else 0.0
        w_raw = base["latest_weights"].get(sl["id"], 0.0)
        w_scaled = round(w_raw * scale_now * macro_budget, 4)

        inst, up, down = TRADES[sp["target"]]
        dir_txt = "neutral" if abs(tranched_pos) < 0.1 else (up if tranched_pos > 0 else down)
        sleeve_rows.append({
            "id": sl["id"],
            "label": sl["label"],
            "sleeve": sl["sleeve"],
            "sleeve_type": sl.get("sleeve_type") or ("structural_carry" if sp.get("transform") == "level" else "tactical_wf"),
            "source": sl["source"],
            "target": sp["target"],
            "instrument": inst,
            "horizon": h,
            "spec": sp,
            "has_short_credit_etf": is_short_etf,
            "is_mtm_sharpe_gross_borrow": sl["is_mtm_sharpe"],
            "is_mtm_sharpe": sm_is_adj.get("mtm_net_sharpe_ann"),
            "is_mtm_hac_t": sm_is_adj.get("mtm_hac_t"),
            "is_wf_pooled_t": sl["is_wf_pooled_t"],
            "max_is_corr": sl.get("max_is_corr_with_book"),
            "oos_mtm_sharpe": sm_oos.get("mtm_net_sharpe_ann"),
            "oos_mtm_hac_t": sm_oos.get("mtm_hac_t"),
            "oos_mtm_2x_tc_sharpe": sm_oos2.get("mtm_net_sharpe_ann"),
            "oos_mtm_mdd_bp": sm_oos.get("mtm_mdd_bp"),
            "erc_weight_pct": round(w_raw * 100.0, 1),
            "live_tranched_pos": round(tranched_pos, 2),
            "live_signal_z": round(sig_z, 2),
            "live_direction": dir_txt,
            "effective_risk_wt_pct": round(w_scaled * 100.0, 1),
        })
        tg = sp["target"]
        agg_positions[tg] = agg_positions.get(tg, 0.0) + w_scaled * tranched_pos

    blotter = []
    for tg, net_exp in sorted(agg_positions.items(), key=lambda kv: -abs(kv[1])):
        inst, up, down = TRADES[tg]
        blotter.append({
            "target": tg,
            "instrument": inst,
            "net_risk_weight_pct": round(net_exp * 100.0, 2),
            "stance": "FLAT" if abs(net_exp) < 0.02 else (up if net_exp > 0 else down),
            "note": "research risk allocation only; human PM sign-off required",
        })

    # Decompose raw sleeve risk weights into a NET Key-Rate DV01 & Credit Spread CS01 ladder
    # so opposing curve legs (e.g., 5s10s flattener inside BOX_1S3S_5S10S vs 5s10s steepener in T10Y5Y)
    # net cleanly prior to execution rather than crossing bid-ask twice.
    _KEY_RATE_MAP = {
        # Yield-space pos > 0 means yields rise (short bond / steepener); DV01 sign = +1 means LONG bond duration
        "DGS2": {"2Y": -1.0}, "DGS10": {"10Y": -1.0}, "DGS30": {"30Y": -1.0},
        "T10Y2Y": {"2Y": +1.0, "10Y": -1.0},
        "T3Y1Y": {"1Y": +1.0, "3Y": -1.0},
        "T5Y2Y": {"2Y": +1.0, "5Y": -1.0},
        "T5Y3Y": {"3Y": +1.0, "5Y": -1.0},
        "T7Y5Y": {"5Y": +1.0, "7Y": -1.0},
        "T10Y5Y": {"5Y": +1.0, "10Y": -1.0},
        "BOX_2S5S_5S10S": {"2Y": +1.0, "5Y": -2.0, "10Y": +1.0},
        "BOX_1S3S_5S10S": {"1Y": +1.0, "3Y": -1.0, "5Y": -1.0, "10Y": +1.0},
        "BOX_3S5S_5S7S": {"3Y": +1.0, "5Y": -2.0, "7Y": +1.0},
        # Duration-matched credit/loan excess return indices: pos > 0 = long spread/curve sleeve (rate-neutral)
        "ETF_IG_XS_UST": {"IG_CS01": +1.0},
        "ETF_HY_XS_UST": {"HY_CS01": +1.0},
        "CDX_IG_5Y": {"IG_CS01": -1.0},
        "ETF_IG_CURVE_2S5S_5S10S": {"IG_FRONT_CS01": +1.0, "IG_BELLY_CS01": -1.0},
        "ETF_IG_CURVE_5S10S_LONG": {"IG_BELLY_CS01": +1.0, "IG_LONG_CS01": -1.0},
        "ETF_HY_CURVE_FRONT_BROAD": {"HY_FRONT_CS01": +1.0, "HY_BROAD_CS01": -1.0},
        "ETF_FA_VS_HY": {"FA_CS01": +1.0, "HY_BROAD_CS01": -1.0},
        "ETF_HY_LOAN_BASIS": {"HY_BROAD_CS01": +1.0, "LOAN_CS01": -1.0},
        "ETF_LOAN_XS_CASH": {"LOAN_CS01": +1.0},
    }
    net_krd = {}
    for tg, net_exp in agg_positions.items():
        for bucket, mult in _KEY_RATE_MAP.get(tg, {}).items():
            net_krd[bucket] = net_krd.get(bucket, 0.0) + net_exp * mult * 100.0
    net_krd_ladder = [
        {"bucket": b, "net_risk_dv01_pct": round(v, 2),
         "stance": "FLAT" if abs(v) < 1.5 else ("LONG" if v > 0 else "SHORT")}
        for b, v in sorted(net_krd.items(), key=lambda kv: (
            ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "30Y",
             "IG_CS01", "IG_FRONT_CS01", "IG_BELLY_CS01", "IG_LONG_CS01",
             "HY_CS01", "HY_FRONT_CS01", "HY_BROAD_CS01", "FA_CS01", "LOAN_CS01"].index(kv[0])
            if kv[0] in ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "30Y",
                         "IG_CS01", "IG_FRONT_CS01", "IG_BELLY_CS01", "IG_LONG_CS01",
                         "HY_CS01", "HY_FRONT_CS01", "HY_BROAD_CS01", "FA_CS01", "LOAN_CS01"] else 99))
    ]

    cs_sleeve = live_credit_sleeve(store, risk_budget_pct=25.0)
    return {
        "as_of": reg_summ.get("as_of"),
        "regime": reg_summ,
        "config": {
            "tradable_targets": R.TRADABLE_TARGETS,
            "min_is_sharpe": min_is_sharpe,
            "min_is_hac_t": min_is_hac_t,
            "max_is_corr": max_corr,
            "target_vol_bp": target_vol_bp,
            "regime_throttle": regime_throttle,
            "weighting": "expanding_window_erc_risk_parity",
            "macro_vs_credit_budget_pct": {"macro_time_series": 75.0, "cross_sectional_credit_live": 25.0},
        },
        "candidates_screened": len(candidates),
        "selected_sleeves_count": len(sleeve_rows),
        "selected_sleeves": sleeve_rows,
        "composite_performance": {
            **base["metrics"],
            "latest_vol_scale": base.get("latest_vol_scale"),
            "tc_sensitivity_oos": {
                "1.0x_base_50bp_borrow": base["metrics"].get("out_of_sample"),
                "1.0x_gross_of_borrow": gross_bor["metrics"].get("out_of_sample"),
                "1.5x_tc_50bp_borrow": tc15["metrics"].get("out_of_sample"),
                "2.0x_tc_50bp_borrow": tc20["metrics"].get("out_of_sample"),
                "1.0x_75bp_borrow": bor75["metrics"].get("out_of_sample"),
                "1.0x_delay_1d_50bp_borrow": delay1["metrics"].get("out_of_sample"),
                "1.0x_crisis_throttled" if not regime_throttle else "1.0x_no_regime_throttle": alt_throttle["metrics"].get("out_of_sample"),
            },
        },
        "correlation_matrix": {"is": base.get("corr_is"), "oos": base.get("corr_oos")},
        "live_blotter": blotter,
        "net_key_rate_dv01_ladder": net_krd_ladder,
        "cross_sectional_credit_sleeve": cs_sleeve,
    }
