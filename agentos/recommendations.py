"""Unified Institutional Fixed-Income & Credit Trade Recommendation Engine.

Generates deduplicated, RBAC-gated, PM-ready Trade Memos across four desk archetypes:
  1. MACRO_RATES_BOX_ERC   : Net key-rate DV01 multi-desk ERC composite rebalance (backtested 1976-2026)
  2. CREDIT_ETF_CURVE_BASIS: Self-financing duration-matched HY/IG credit curve & loan carry sleeves (backtested 2009-2026)
  3. SINGLE_NAME_CURVE     : Performing corporate credit curve steepeners/flatteners/boxes with exact CUSIPs & CS01 ratios (live/prospective)
  4. TMT_REFI_RV_PAIR      : Leveraged cash-flow TMT post-refi / cheap RV long vs value-trap / HYG hedge (live/prospective)

Every recommendation requires human PM approval (no agent or module has order-routing authority) and
persists cleanly into `trade_memos` (superseding prior duplicate pending memos for the same archetype/key).
"""
import json

from . import agents as A, credit_desk as CD, portfolio as P, research as R
from .store import now


_ETF_HEDGE_LEGS = {
    "ETF_HY_CURVE_FRONT_BROAD": [
        {"role": "long_leg", "instrument": "SJNK (0-5Y HY ETF)", "weight": "+1.59x notional",
         "ust_hedge": "short 1.40x SHY + 0.19x IEI (~2.2y dur-matched)"},
        {"role": "short_leg", "instrument": "HYG (Broad HY ETF)", "weight": "-1.00x notional",
         "ust_hedge": "long 0.29x IEF + 0.71x SHY (~3.5y dur-matched)"},
    ],
    "ETF_IG_CURVE_5S10S_LONG": [
        {"role": "long_leg", "instrument": "VCIT (5-10Y IG ETF)", "weight": "+2.03x notional",
         "ust_hedge": "short 0.85x IEI + 1.18x IEF (~6.2y dur-matched)"},
        {"role": "short_leg", "instrument": "VCLT (10Y+ IG ETF)", "weight": "-1.00x notional",
         "ust_hedge": "long 0.48x IEF + 0.52x TLT (~12.6y dur-matched)"},
    ],
    "ETF_IG_CURVE_2S5S_5S10S": [
        {"role": "long_leg", "instrument": "VCSH (1-5Y IG ETF)", "weight": "+2.30x notional",
         "ust_hedge": "short 1.56x SHY + 0.74x IEI (~2.7y dur-matched)"},
        {"role": "short_leg", "instrument": "VCIT (5-10Y IG ETF)", "weight": "-1.00x notional",
         "ust_hedge": "long 0.42x IEI + 0.58x IEF (~6.2y dur-matched)"},
    ],
    "ETF_FA_VS_HY": [
        {"role": "long_leg", "instrument": "ANGL (Fallen Angel HY ETF)", "weight": "+1.00x notional"},
        {"role": "short_leg", "instrument": "HYG (Broad HY ETF)", "weight": "-1.00x notional"},
        {"role": "dur_hedge", "instrument": "0.30x (short IEF / long SHY)", "weight": "hedges ~1.3y ANGL-HYG dur gap"},
    ],
    "ETF_LOAN_XS_CASH": [
        {"role": "long_leg", "instrument": "BKLN (Senior Leveraged Loan ETF)", "weight": "+1.00x notional"},
        {"role": "funding_leg", "instrument": "Overnight SOFR / DFF cash financing", "weight": "-1.00x notional"},
    ],
}


def generate_desk_recommendations(store, frame, max_curves=3, max_tmt=2):
    """Build structured, real-data trade recommendations across all 4 institutional desk archetypes."""
    port = P.portfolio_report(store, frame)
    curves = CD.single_name_credit_curves(store, limit=25, performing_only=True, corporates_only=True, audit_top=25)
    tmt = CD.tmt_refi_rv_screen(store)
    as_of = port.get("as_of") or curves.get("as_of")

    recs = []
    cp = port.get("composite_performance") or {}
    is_m = cp.get("in_sample") or {}
    oos_m = cp.get("out_of_sample") or {}
    tc_map = cp.get("tc_sensitivity_oos") or {}
    tc2 = tc_map.get("2.0x_tc_50bp_borrow") or tc_map.get("2.0x_tc") or {}
    reg = (port.get("regime") or {}).get("current") or {}

    # 1. Archetype 1: Multi-Desk ERC Net Key-Rate DV01 Rebalance (backtested 1976-2026)
    krd_active = [x for x in (port.get("net_key_rate_dv01_ladder") or []) if x["stance"] != "FLAT"]
    recs.append({
        "memo_key": "MACRO_RATES_BOX_ERC::COMPOSITE",
        "archetype": "MACRO_RATES_BOX_ERC",
        "validation_status": "walk_forward_backtested_1976_2026",
        "title": f"[Desk ERC] {port['selected_sleeves_count']}-Sleeve Multi-Desk Net-DV01 Rebalance ({as_of})",
        "as_of": as_of,
        "legs": [
            {"role": "net_dv01_bucket", "bucket": x["bucket"], "stance": x["stance"],
             "net_risk_dv01_pct": x["net_risk_dv01_pct"]}
            for x in krd_active
        ],
        "hedge_ratio": f"Netted across {port['selected_sleeves_count']} ERC sleeves (Div Ratio {cp.get('diversification_ratio_oos')}x, Eff N {cp.get('effective_n_bets')})",
        "entry_exit": {
            "as_of": as_of,
            "macro_regime": reg.get("composite"),
            "vol_scale": cp.get("latest_vol_scale"),
            "rebalance_rule": "Monthly expanding-window ERC covariance update + daily 1/h signal tranching (zero OOS peeking).",
            "active_sleeves": [
                {"id": s["id"], "type": s["sleeve_type"], "target": s["target"],
                 "erc_wt_pct": s["erc_weight_pct"], "live_dir": s["live_direction"],
                 "oos_sr": s["oos_mtm_sharpe"]}
                for s in port.get("selected_sleeves") or []
            ],
        },
        "proof_card": {
            "in_sample": is_m,
            "out_of_sample": oos_m,
            "oos_2x_tc_sharpe": tc2.get("ann_sharpe"),
            "diversification_ratio_oos": cp.get("diversification_ratio_oos"),
            "effective_n_bets": cp.get("effective_n_bets"),
            "annual_oos": cp.get("annual_oos"),
            "regime_attribution_oos_vol": (cp.get("regime_attribution_oos") or {}).get("vol_regime"),
        },
        "catalyst_audit": {"note": "Multi-desk macro/rates/ETF composite; no single-name credit event risk."},
        "kill_criteria": (
            f"Cut gross risk 50% if rolling 60d net drawdown exceeds 1.5x OOS MDD ({oos_m.get('mdd_bp')} bp), "
            f"or halt on SOFR repo dispersion > 25 bp / PM revocation."
        ),
    })

    # 2. Archetype 2: Duration-Matched Credit ETF Curve & Loan Carry Sleeves (backtested 2009-2026)
    def _directed_etf_legs(tg_key, pos_val):
        base_legs = _ETF_HEDGE_LEGS[tg_key]
        if abs(float(pos_val or 0.0)) < 0.1:
            return [{"role": "flat", "instrument": tg_key, "weight": "0.00x (signal neutral)"}]
        if float(pos_val) > 0:
            return base_legs
        flipped = []
        for lg in base_legs:
            r = lg["role"]
            new_r = "short_leg" if r == "long_leg" else ("long_leg" if r == "short_leg" else r)
            w = lg["weight"]
            if w.startswith("+"):
                w = "-" + w[1:]
            elif w.startswith("-"):
                w = "+" + w[1:]
            flipped.append({**lg, "role": new_r, "weight": w})
        return flipped

    for sl in port.get("selected_sleeves") or []:
        tg = sl["target"]
        if tg not in _ETF_HEDGE_LEGS:
            continue
        meta = R.TARGET_META.get(tg, {})
        recs.append({
            "memo_key": f"CREDIT_ETF_CURVE_BASIS::{tg}",
            "archetype": "CREDIT_ETF_CURVE_BASIS",
            "validation_status": "walk_forward_backtested_2009_2026",
            "title": f"[Credit ETF] {sl['instrument']} — {sl['live_direction']}",
            "as_of": as_of,
            "legs": _directed_etf_legs(tg, sl.get("live_tranched_pos", 1.0)),
            "hedge_ratio": f"Self-financing modified-duration matched (gross TC model {meta.get('tc_bp')} bp one-way; note short ETF borrow fee ~30-75 bp/yr)",
            "entry_exit": {
                "as_of": as_of,
                "sleeve_type": sl["sleeve_type"],
                "erc_weight_pct": sl["erc_weight_pct"],
                "effective_risk_wt_pct": sl["effective_risk_wt_pct"],
                "live_direction": sl["live_direction"],
                "exit_rule": "Review quarterly if split-half trailing 2y net Sharpe turns negative or ETF borrow cost exceeds 100 bp/yr.",
            },
            "proof_card": {
                "is_mtm_sharpe": sl["is_mtm_sharpe"],
                "is_mtm_hac_t": sl["is_mtm_hac_t"],
                "oos_mtm_sharpe": sl["oos_mtm_sharpe"],
                "oos_mtm_hac_t": sl["oos_mtm_hac_t"],
                "oos_mtm_2x_tc_sharpe": sl["oos_mtm_2x_tc_sharpe"],
                "oos_mtm_mdd_bp": sl["oos_mtm_mdd_bp"],
            },
            "catalyst_audit": {"note": "Diversified ETF basket; no single-issuer default concentration."},
            "kill_criteria": f"Stop if trailing 60d drawdown exceeds 1.5x OOS MDD ({sl.get('oos_mtm_mdd_bp')} bp) or ETF borrow squeeze occurs.",
        })

    # 3. Archetype 3: Performing Single-Name Credit Curve Steepeners / Flatteners (enriched & gated by FINRA TRACE when cached)
    from . import trace_pricing as TP
    perf_curves = curves.get("performing_curve_recommendations") or []
    det_map = {}
    if store.has_table("trace_bond_detail"):
        for dr in store.q("SELECT cusip, symbol, coupon, maturity, callable, rating_sp, rating_moodys FROM trace_bond_detail"):
            det_map[dr["cusip"]] = dr
    blocked_trace = []
    for c in perf_curves:
        if sum(1 for x in recs if x["archetype"] == "SINGLE_NAME_CURVE") >= max_curves:
            break
        tr = c["best_dv01_curve_trade"]
        fl, bl = tr["front_leg"], tr["back_leg"]
        tk = c.get("ticker") or c["cusip6"]
        trace_bt = None
        if store.has_table("trace_bond_hist"):
            bt_res = TP.trace_single_name_curve_backtest(store, [{
                "ticker": tk, "cls": c["cls"], "segment": tr["segment"], "direction": tr["direction"],
                "front_cusip": fl["cusip"], "back_cusip": bl["cusip"], "cs01_ratio": tr["cs01_ratio_front_per_back"],
            }])
            if bt_res.get("results"):
                trace_bt = bt_res["results"][0]
        if trace_bt is not None and (trace_bt.get("net_sharpe_on_gross") or 0.0) <= 0.0:
            blocked_trace.append({"ticker": tk, "segment": tr["segment"], "direction": tr["direction"],
                                  "trace_net_sharpe": trace_bt.get("net_sharpe_on_gross"),
                                  "reason": "negative_daily_trace_backtest_sharpe"})
            continue
        val_scope = "finra_trace_daily_backtested" if trace_bt else "live_prospective_only_not_backtested"
        recs.append({
            "memo_key": f"SINGLE_NAME_CURVE::{c['cusip6']}::{c['cls']}::{tr['segment']}",
            "archetype": "SINGLE_NAME_CURVE",
            "validation_status": val_scope,
            "title": f"[Single-Name Curve] {tk} ({c['cls']}) {tr['segment']} {tr['direction']} (+{tr['gross_notional_carry_roll_bp_yr']} bp/yr on gross notional)",
            "as_of": curves.get("as_of"),
            "legs": [
                {"role": "front_bond", "cusip": fl["cusip"], "spread_bp": fl["spread_bp"],
                 "mod_duration": fl["mod_duration"], "price": fl["price"], "ytw": fl["ytw"],
                 "cs01_weight": f"{tr['cs01_ratio_front_per_back']}x notional",
                 "finra_detail": det_map.get(fl["cusip"])},
                {"role": "back_bond", "cusip": bl["cusip"], "spread_bp": bl["spread_bp"],
                 "mod_duration": bl["mod_duration"], "price": bl["price"], "ytw": bl["ytw"],
                 "cs01_weight": "1.00x notional",
                 "finra_detail": det_map.get(bl["cusip"])},
            ],
            "hedge_ratio": f"CS01-neutral ({tr['cs01_ratio_front_per_back']}x front per 1.0x back; rating bucket {c['cls']})",
            "entry_exit": {
                "as_of": curves.get("as_of"),
                "segment": tr["segment"],
                "curve_slope_bp": tr["slope_bp"],
                "net_spread_carry_bp_yr": tr.get("net_spread_carry_bp_yr"),
                "net_curvature_roll_bp_yr": tr.get("net_curvature_roll_bp_yr"),
                "dv01_neutral_carry_roll_bp_yr": tr["dv01_neutral_carry_roll_bp_yr"],
                "gross_notional_carry_roll_bp_yr": tr.get("gross_notional_carry_roll_bp_yr"),
                "est_cash_round_trip_hurdle_bp": 45.0 if c["cls"] == "HY" else 20.0,
                "cds_30d_mm": c.get("cds_30d_mm"),
                "entry_rule": "Verify same seniority (1L vs Sr Unsecured) & TRACE quote depth on both CUSIPs before execution.",
            },
            "proof_card": {
                "validation_scope": val_scope,
                "finra_trace_backtest": trace_bt,
                "issuer_avg_spread_bp": c["avg_spread_bp"],
                "n_performing_bonds": c["n_bonds"],
                "dur_span": c["dur_span"],
                "s_1s3s_bp": c["s_1s3s_bp"], "s_2s5s_bp": c["s_2s5s_bp"],
                "s_3s5s_bp": c["s_3s5s_bp"], "s_5s7s_bp": c["s_5s7s_bp"], "s_5s10s_bp": c["s_5s10s_bp"],
            },
            "catalyst_audit": {"value_trap_risk": c.get("value_trap_risk"), "performing_filter": "passed (spread<800bp, non-callable, single rating bucket)"},
            "kill_criteria": "Cut if curve inverts > 50 bp against position, Value-Trap Risk escalates to HIGH, or 8-K Item 2.04/LME news hits.",
        })

    # 4. Archetype 4: Leveraged Cash-Flow TMT Refinancing RV Pairs (prospective live-only)
    tmt_iss = tmt.get("issuers") or []
    long_cands = [
        r for r in tmt_iss
        if r["refi_stage"] in ("POST_REFI_COMPRESSION", "CASH_FLOW_TMT_RV_CHEAP")
        or (r["refi_stage"] == "PRE_REFI_MATURITY_WALL" and (r.get("rv_residual_bp") or 0) >= 25.0 and r.get("value_trap_risk") in ("LOW", "MODERATE"))
    ]
    short_hedges = [r for r in tmt_iss if r["refi_stage"] == "VALUE_TRAP_HEDGE" and r.get("ltm_fcf_mm") is not None and r["ltm_fcf_mm"] < 0 and r["median_spread_bp"] < 1500.0]
    hedge_ref = short_hedges[0] if short_hedges else None
    for r in long_cands[:max_tmt]:
        tk = r["ticker"] or str(r["cik"])
        short_leg = (
            {"role": "pair_hedge_or_index", "instrument": f"Short duration-matched HYG (or Value-Trap pair hedge vs {hedge_ref['ticker']} CUSIP {hedge_ref['rep_cusip']})",
             "hedge_issuer_fcf_mm": hedge_ref["ltm_fcf_mm"], "hedge_spread_bp": hedge_ref["median_spread_bp"]}
            if hedge_ref else
            {"role": "index_hedge", "instrument": "Short duration-matched HYG / CDX.NA.HY beta hedge"}
        )
        recs.append({
            "memo_key": f"TMT_REFI_RV_PAIR::{tk}",
            "archetype": "TMT_REFI_RV_PAIR",
            "validation_status": "live_prospective_only_not_backtested",
            "title": f"[TMT Refi RV] Long {tk} ({r['refi_stage']}) +{r['rv_residual_bp']} bp cheap vs Peers (FCF +${r['ltm_fcf_mm']}M)",
            "as_of": tmt.get("as_of"),
            "legs": [
                {"role": "long_cash_flow_tmt", "ticker": tk, "issuer": r["issuer"], "cusip": r.get("rep_cusip"),
                 "spread_bp": r["median_spread_bp"], "fair_spread_bp": r["fair_spread_bp"],
                 "rv_residual_bp": r["rv_residual_bp"], "mod_duration": r["median_dur"],
                 "price": r.get("rep_price"), "ytw": r.get("rep_ytw")},
                short_leg,
            ],
            "hedge_ratio": f"CS01-matched vs HYG/CDX ({r['median_dur']}y dur); verify covenant package & secured priority",
            "entry_exit": {
                "as_of": tmt.get("as_of"),
                "refi_stage": r["refi_stage"],
                "days_since_refi_8k": r["days_since_refi"],
                "wall_24m_pct": r["wall_24m_pct"],
                "exit_rule": "Take profit when spread compresses to TMT peer OLS fair value (rv_residual <= 0 bp) or 90d post-refi.",
            },
            "proof_card": {
                "validation_scope": "prospective_live_only",
                "tmt_peer_model": tmt.get("peer_model"),
                "pit_net_leverage": r["net_leverage"],
                "pit_ltm_ebitda_mm": r["ltm_ebitda_mm"],
                "pit_ltm_fcf_mm": r["ltm_fcf_mm"],
                "pit_interest_coverage": r["interest_coverage"],
                "pit_cash_st_debt": r["cash_st_debt"],
            },
            "catalyst_audit": {"value_trap_risk": r["value_trap_risk"], "stress_8k_204_12m": r["stress_8k_204"]},
            "kill_criteria": "Cut immediately if LTM FCF turns negative, spread widens > 75 bp vs HYG, or LME/8-K Item 2.04 distress hits.",
        })

    return {
        "as_of": as_of,
        "count": len(recs),
        "by_archetype": {
            a: sum(1 for x in recs if x["archetype"] == a)
            for a in ("MACRO_RATES_BOX_ERC", "CREDIT_ETF_CURVE_BASIS", "SINGLE_NAME_CURVE", "TMT_REFI_RV_PAIR")
        },
        "blocked_by_trace_backtest": blocked_trace,
        "recommendations": recs,
    }


def sync_desk_trade_memos(store, frame, run_id="desk_engine", max_curves=3, max_tmt=2):
    """Persist deduplicated desk recommendations into `trade_memos` for RBAC human PM sign-off.

    Supersedes stale pending memos with the same `memo_key` (or duplicate pending legacy trial memos)
    so the PM approval queue stays clean, current, and free of conflicting duplicates.
    """
    bundle = generate_desk_recommendations(store, frame, max_curves=max_curves, max_tmt=max_tmt)
    saved = []

    # Deduplicate any pre-existing identical pending_approval memos per trial_id (keep latest)
    dups = store.q(
        "SELECT id, trial_id FROM trade_memos WHERE status='pending_approval' AND trial_id IS NOT NULL ORDER BY id DESC"
    )
    seen_tr = set()
    superseded = 0
    for r in dups:
        if r["trial_id"] in seen_tr:
            store.x("UPDATE trade_memos SET status='superseded' WHERE id=?", (r["id"],))
            superseded += 1
        else:
            seen_tr.add(r["trial_id"])

    # Supersede all prior pending_approval desk-engine memos (trial_id IS NULL) so dropped/stale issuers
    # (e.g., curves that rotated out of the top-N performing list) never linger in the PM approval queue.
    stale_desk = store.q("SELECT id FROM trade_memos WHERE status='pending_approval' AND trial_id IS NULL")
    for row in stale_desk:
        store.x("UPDATE trade_memos SET status='superseded' WHERE id=?", (row["id"],))
        superseded += 1

    for rec in bundle["recommendations"]:
        mkey = rec["memo_key"]
        ee = {**rec["entry_exit"], "memo_key": mkey, "archetype": rec["archetype"],
              "validation_status": rec["validation_status"]}
        mid = store.x(
            "INSERT INTO trade_memos(run_id,trial_id,title,legs,hedge_ratio,entry_exit,proof_card,catalyst_audit,kill_criteria,status,created) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, None, rec["title"], json.dumps(rec["legs"]), rec["hedge_ratio"],
             json.dumps(ee), json.dumps(rec["proof_card"]), json.dumps(rec["catalyst_audit"]),
             rec["kill_criteria"], "pending_approval", now()),
        )
        saved.append({"memo_id": mid, "memo_key": mkey, "archetype": rec["archetype"], "title": rec["title"]})

    return {
        "as_of": bundle["as_of"],
        "superseded_duplicates": superseded,
        "memos_queued": len(saved),
        "by_archetype": bundle["by_archetype"],
        "saved": saved,
    }
