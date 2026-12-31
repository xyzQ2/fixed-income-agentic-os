"""The four agents and the orchestrator that runs one autonomous research cycle.

knowledge  : reads unstructured text -> typed credit events -> bitemporal knowledge graph
researcher : generates hypotheses, explores in-sample, submits; revises on feedback (memory = trial registry)
evaluator  : independent critic with OOS access; can veto a statistical pass, never promote a fail
briefer    : turns approved/pending signals + market state + KG into a PM-facing signal brief
No agent has a trading, order or external-write tool.
"""
import json, uuid


from . import research as R
from .credit import credit_intel
from .data import THEMES, ingest_all
from .kernel import Agent, Tool, obj, run_agent
from .store import now

EVENT_TYPES = ["guidance_cut", "guidance_raise", "earnings_beat", "earnings_miss", "debt_issuance", "refinancing",
               "liability_management", "rating_downgrade", "rating_upgrade", "m_and_a", "lbo", "covenant_change",
               "default_or_distress", "exec_departure", "litigation_regulatory", "capex_announcement", "layoffs",
               "shareholder_return", "central_bank_policy", "macro_data", "fiscal_policy", "other"]
SPEC = R.SPEC_SCHEMA
# target -> (instrument, trade when the signal says the target RISES, trade when it says it FALLS)
TRADES = {
    "CDX_IG_5Y": ("CDX.NA.IG 5Y", "buy protection (short credit)", "sell protection (long credit)"),
    "BAMLC0A0CM": ("IG cash credit, e.g. LQD vs duration-matched Treasuries", "underweight IG spread", "overweight IG spread"),
    "BAMLC0A3CA": ("single-A cash credit", "underweight A spread", "overweight A spread"),
    "BAMLC0A4CBBB": ("BBB cash credit", "underweight BBB spread", "overweight BBB spread"),
    "BAA10Y": ("Baa corporates vs 10Y UST", "underweight credit", "overweight credit"),
    "AAA10Y": ("Aaa corporates vs 10Y UST", "underweight credit", "overweight credit"),
    "BAMLH0A0HYM2": ("HY cash credit (HY OAS)", "underweight HY spread", "overweight HY spread"),
    "BAMLH0A1HYBB": ("BB-rated HY credit (HYBB vs UST)", "underweight BB spread", "overweight BB spread"),
    "BAMLH0A2HYB": ("Single-B HY credit", "underweight Single-B spread", "overweight Single-B spread"),
    "BAMLH0A3HYC": ("CCC & Lower HY credit", "underweight CCC spread", "overweight CCC spread"),
    "HY_CCC_BB_SPREAD": ("CCC vs BB HY quality spread", "up-in-quality (long BB / short CCC)", "down-in-quality (long CCC / short BB)"),
    "HY_IG_OAS_SPREAD": ("HY vs IG spread (HYG vs LQD duration-hedged)", "up-in-quality (long IG / short HY)", "compression (long HY / short IG)"),
    "SOFR_SPREAD_10Y": ("10Y USD SOFR swap spread", "wideners (pay 10Y swap / long 10Y UST)", "tighteners (receive 10Y swap / short 10Y UST)"),
    "ETF_HY_XS_UST": ("Duration-hedged HY excess return (HYG vs IEF/SHY)", "long HY excess return", "short HY excess return"),
    "ETF_IG_XS_UST": ("Duration-hedged IG excess return (LQD vs IEF/TLT)", "long IG excess return", "short IG excess return"),
    "ETF_IG_CURVE_2S5S_5S10S": ("IG credit curve 1-5Y vs 5-10Y (VCSH_XS vs VCIT_XS)", "IG credit steepener (long front / short belly)", "IG credit flattener (short front / long belly)"),
    "ETF_IG_CURVE_5S10S_LONG": ("IG credit curve 5-10Y vs 10Y+ (VCIT_XS vs VCLT_XS)", "IG belly-long steepener", "IG belly-long flattener"),
    "ETF_HY_CURVE_FRONT_BROAD": ("HY credit curve 0-5Y vs broad HY (SJNK_XS vs HYG_XS)", "HY credit steepener (long front / short broad)", "HY credit flattener (short front / long broad)"),
    "ETF_FA_VS_HY": ("Fallen Angel vs Broad HY basis (ANGL vs HYG)", "long Fallen Angels / short broad HY", "short Fallen Angels / long broad HY"),
    "ETF_HY_LOAN_BASIS": ("HY Bond vs Leveraged Loan cash-matched basis (HYG_XS vs BKLN-SHY)", "long HY bonds / short loans", "short HY bonds / long loans"),
    "ETF_LOAN_XS_CASH": ("Senior Leveraged Loans vs Cash (BKLN vs DFF/SOFR)", "long leveraged loans vs cash", "short leveraged loans vs cash"),
    "DGS2": ("2Y UST", "short duration", "long duration"), "DGS10": ("10Y UST", "short duration", "long duration"),
    "DGS30": ("30Y UST", "short duration", "long duration"), "T10Y2Y": ("UST 2s10s", "steepener", "flattener"),
    "T3Y1Y": ("UST 1s3s", "1s3s steepener", "1s3s flattener"),
    "T5Y2Y": ("UST 2s5s", "2s5s steepener", "2s5s flattener"),
    "T5Y3Y": ("UST 3s5s", "3s5s steepener", "3s5s flattener"),
    "T7Y5Y": ("UST 5s7s", "5s7s steepener", "5s7s flattener"),
    "T10Y5Y": ("UST 5s10s", "5s10s steepener", "5s10s flattener"),
    "BOX_2S5S_5S10S": ("UST 2s5s/5s10s box (short 5Y fly)", "2s5s steepener + 5s10s flattener", "2s5s flattener + 5s10s steepener"),
    "BOX_1S3S_5S10S": ("UST 1s3s/5s10s box", "1s3s steepener + 5s10s flattener", "1s3s flattener + 5s10s steepener"),
    "BOX_3S5S_5S7S": ("UST 3s5s/5s7s box (short 5Y fly)", "3s5s steepener + 5s7s flattener", "3s5s flattener + 5s7s steepener"),
}
DIRECTIONS = ["positive", "negative", "neutral"]


def _stats(row, key):
    return json.loads(row[key]) if row.get(key) else None


# ----------------------------------------------------------------------------- knowledge agent
def knowledge_agent(store, run_id, max_docs):
    seen = {"n": 0}

    def next_documents(limit):
        limit = max(1, min(int(limit), 40, max_docs - seen["n"]))
        if seen["n"] >= max_docs:
            return {"documents": [], "note": "document budget for this cycle reached; finish"}
        docs = store.q("SELECT id, source, title, valid_time FROM docs "
                       "WHERE source IN ('news','gdelt','finnhub','polygon','x_social') AND processed=0 "
                       "ORDER BY valid_time DESC LIMIT ?", (limit,))
        seen["n"] += len(docs)
        return {"documents": docs, "remaining_unprocessed": store.q(
            "SELECT count(*) n FROM docs WHERE source IN ('news','gdelt','finnhub','polygon','x_social') AND processed=0")[0]["n"] - len(docs)}

    def list_entities():
        return {"issuers": store.q("SELECT id, label FROM nodes WHERE type='issuer'"), "themes": list(THEMES),
                "event_types": EVENT_TYPES}

    def add_events(events, processed_doc_ids):
        issuers = {r["id"] for r in store.q("SELECT id FROM nodes WHERE type='issuer'")}
        added = []
        for e in events:
            doc = store.q("SELECT * FROM docs WHERE id=?", (e["doc_id"],))
            if not doc or e["event_type"] not in EVENT_TYPES:
                continue
            d, eid = doc[0], "event:" + e["doc_id"]
            conf = max(0.0, min(1.0, float(e["confidence"])))
            direction = e["credit_direction"] if e["credit_direction"] in DIRECTIONS else "neutral"
            store.node(eid, "event", d["title"], event_type=e["event_type"], credit_direction=direction,
                       confidence=conf, date=d["valid_time"][:10], url=d["url"], extractor="llm")
            for i in e["issuers"]:
                if i in issuers:
                    store.edge(i, "affected_by", eid, confidence=conf, valid_time=d["valid_time"], source_doc=d["id"])
            for t in e["themes"]:
                if t in THEMES:
                    store.edge(eid, "about", f"theme:{t}", confidence=conf, valid_time=d["valid_time"], source_doc=d["id"])
            added.append(eid)
        store.x("UPDATE docs SET processed=1 WHERE id=?", [(i,) for i in processed_doc_ids], many=True)
        return {"events_added": len(added), "docs_marked_processed": len(processed_doc_ids)}

    ev = obj({"doc_id": {"type": "string"}, "event_type": {"type": "string", "enum": EVENT_TYPES},
              "issuers": {"type": "array", "items": {"type": "string"}, "description": "issuer node ids, e.g. issuer:37996"},
              "themes": {"type": "array", "items": {"type": "string", "enum": list(THEMES)}},
              "credit_direction": {"type": "string", "enum": DIRECTIONS},
              "confidence": {"type": "number", "description": "0..1"}})
    tools = [
        Tool("list_entities", "Known issuer node ids, theme taxonomy and event taxonomy (call first).", obj({}), list_entities),
        Tool("next_documents", "Fetch the next batch of unprocessed news headlines.",
             obj({"limit": {"type": "integer", "description": "1-40"}}), next_documents),
        Tool("add_events", "Write typed credit events to the knowledge graph and mark the batch processed. "
             "Only extract events stated in the headline; skip noise (list it in processed_doc_ids only).",
             obj({"events": {"type": "array", "items": ev}, "processed_doc_ids": {"type": "array", "items": {"type": "string"}}}),
             add_events),
    ]
    system = ("You are the Knowledge agent of a fixed-income research OS at a regulated asset manager. "
              "Turn news headlines into TYPED credit events (not sentiment) linked to known issuers and macro themes. "
              "Be conservative: confidence reflects how explicit the headline is; never invent issuers outside "
              "list_entities. Every document you read must end up in processed_doc_ids. Stop when next_documents "
              "returns none, then reply with a two-line summary.")
    return Agent("knowledge", system, tools, effort="low", max_turns=12, token_budget=250_000)


# ----------------------------------------------------------------------------- evaluator agent
def evaluator_verdict(store, llm, run_id, spec, rationale, mechanism, ev, feedback=True):
    """Two passes so the holdout cannot leak through free text (a prompt-only rule leaked in a live run):
    1. evaluator     sees everything incl. OOS -> binding decision + internal critique (never shown to researcher)
    2. evaluator_is  sees only IS stats + which gates passed -> the only text the researcher receives."""
    out = {}

    def record_verdict(decision, critique):
        out.update(decision=decision, critique=critique)
        return {"recorded": True}

    def record_feedback(feedback):
        out["feedback"] = feedback
        return {"recorded": True}

    system = ("You are the independent Evaluator (model-risk second line) of a fixed-income research OS. "
              "Judge a hypothesis on: economic mechanism plausibility, look-ahead or leakage risk, regime fragility, "
              "sample size, and the statistical gates (already computed, binding). You may reject a hypothesis that "
              "passed the gates; you can never promote one that failed (the system enforces this). "
              "Call record_verdict exactly once.")
    goal = json.dumps({"spec": spec, "rationale": rationale, "mechanism": mechanism, "evaluation": ev}, default=str)
    run_agent(store, llm, Agent("evaluator", system, [Tool(
        "record_verdict", "Record your binding verdict and internal critique (model-risk file only).",
        obj({"decision": {"type": "string", "enum": ["promote", "reject"]}, "critique": {"type": "string"}}),
        record_verdict)], effort="low", max_turns=3, token_budget=60_000), goal, run_id)
    out.setdefault("decision", "reject")
    out.setdefault("critique", "evaluator returned no verdict")
    if not feedback:  # re-evaluation: no researcher is waiting for feedback
        return {**out, "feedback": ""}

    public = {"spec": spec, "rationale": rationale, "mechanism": mechanism, "in_sample": ev["is"],
              "hurdle_t": ev["hurdle_t"], "n_trials": ev["n_trials"],
              **R.researcher_view(ev["gates"], ev["pass"] and out["decision"] == "promote")}
    run_agent(store, llm, Agent("evaluator_is", (
        "You give research feedback to the Research agent of a fixed-income research OS. You see only in-sample "
        "evidence, the in-sample gates and whether the hypothesis was promoted. Comment on mechanism, robustness checks worth running in-sample, and "
        "trial-count discipline. Call record_feedback exactly once."), [Tool(
        "record_feedback", "Record feedback for the researcher.", obj({"feedback": {"type": "string"}}), record_feedback)],
        effort="low", max_turns=3, token_budget=40_000), json.dumps(public, default=str), run_id)
    out.setdefault("feedback", "")
    return out


# ----------------------------------------------------------------------------- researcher agent
def _researcher_status(row):
    """A registry row as the researcher may see it: no holdout gates, no veto-vs-gate distinction."""
    if row["kind"] != "submitted":
        return {"status": "explored"}
    v = json.loads(row["verdict"]) if row.get("verdict") else {}
    promoted = row["status"] in ("pending_approval", "approved", "rejected_by_human")
    out = R.researcher_view(v.get("gates"), promoted)
    if row["status"] in ("approved", "rejected_by_human"):
        out["human_review"] = row["status"]
    return out


def researcher_agent(store, llm, frame, run_id, max_submissions, tradable_only=True):
    sub = {"n": 0}
    target_list = R.TRADABLE_TARGETS if tradable_only else R.TARGETS
    spec_schema = R.TRADABLE_SPEC_SCHEMA if tradable_only else R.SPEC_SCHEMA

    def n_trials():
        return store.q("SELECT count(DISTINCT spec_hash) n FROM trials")[0]["n"]

    def log_is(spec, rationale=""):
        h = R.spec_hash(spec)
        prior = store.q("SELECT * FROM trials WHERE spec_hash=? ORDER BY id LIMIT 1", (h,))
        if prior:
            return h, _stats(prior[0], "is_stats"), True
        st = R.backtest(frame, spec, "is")
        store.x("INSERT INTO trials(run_id,spec_hash,family,spec,kind,is_stats,rationale,status,created) "
                "VALUES(?,?,?,?,?,?,?,?,?)", (run_id, h, R.family(spec), json.dumps(spec), "explore",
                                              json.dumps(st), rationale, "explored", now()))
        return h, st, False

    def list_universe():
        rng = {sid: (str(s.first_valid_index().date()), str(s.last_valid_index().date()))
               for sid, s in frame.w.items() if s.first_valid_index() is not None}  # None: not ingested yet
        return {"features": {k: {"desc": v, "history": rng.get(k)} for k, v in R.FEATURES.items()},
                "targets": {t: rng.get(t) for t in target_list}, "tradable_only": tradable_only,
                "transforms": R.TRANSFORMS, "windows": R.WINDOWS,
                "horizons_bdays": R.HORIZONS, "target_definition": "forward change in bp over horizon",
                "current_regime": R.regime_summary(frame).get("current"),
                "holdout": f"fixed 2021-01-01 OOS cutoff (or last {int(R.OOS_FRACTION * 100)}% for short histories); you only ever see IS",
                "submissions_left_this_cycle": max_submissions - sub["n"]}

    def kg_context(node_id):
        nb = store.q("SELECT e.src, e.rel, e.dst, e.confidence, e.valid_time, n.label, n.type FROM edges e "
                     "JOIN nodes n ON n.id = CASE WHEN e.src=? THEN e.dst ELSE e.src END "
                     "WHERE e.src=? OR e.dst=? ORDER BY e.valid_time DESC LIMIT 40", (node_id, node_id, node_id))
        return {"node": store.q("SELECT * FROM nodes WHERE id=?", (node_id,)), "neighbors": nb,
                "theme_pressure_14d": theme_pressure(store, 14)}

    def trial_history(limit):
        rows = store.q("SELECT id, family, spec, kind, is_stats, status, verdict FROM trials ORDER BY id DESC LIMIT ?",
                       (max(1, min(int(limit), 60)),))
        return {"total_distinct_specs_tested": n_trials(), "current_hurdle_t": R.hurdle(n_trials() + 1),
                "trials": [{"id": r["id"], "family": r["family"], "kind": r["kind"], "spec": json.loads(r["spec"]),
                            "is_stats": _stats(r, "is_stats"), **_researcher_status(r)} for r in rows]}

    def suggest_families():
        return {"thompson_draw": R.thompson(store.q("SELECT family, is_stats FROM trials"), targets=target_list),
                "note": "families with more IS successes get sampled more often; explore orthogonal sleeves (rates, curve, carry_roll, liquid credit ETFs/CDX)"}

    def backtest_in_sample(spec):
        spec = R.validate(spec, tradable_only=tradable_only)
        h, st, cached = log_is(spec)
        return {"spec_hash": h, "in_sample": st, "cached": cached, "distinct_specs_tested": n_trials(),
                "hurdle_t_now": R.hurdle(n_trials())}

    def submit_hypothesis(spec, rationale, mechanism):
        if sub["n"] >= max_submissions:
            return {"error": "submission budget for this cycle exhausted; stop and summarise"}
        spec = R.validate(spec, tradable_only=tradable_only)
        h, _, _ = log_is(spec, rationale)
        prior = store.q("SELECT * FROM trials WHERE spec_hash=? AND kind='submitted'", (h,))
        if prior:  # OOS is evaluated once per spec, ever
            return {**_researcher_status(prior[0]), "note": "already evaluated; the holdout is not re-used"}
        submitted = [json.loads(r["spec"]) for r in store.q("SELECT spec FROM trials WHERE kind='submitted'")]
        twin = R.same_signal(frame, spec, submitted)
        if twin:
            return {"result": "refused", "note": "this signal is effectively the same as one already tested on the "
                    f"holdout for {spec['target']} (correlation >= 0.95); the holdout is not re-used", "same_as": twin}
        sub["n"] += 1
        approved = [json.loads(r["spec"]) for r in store.q("SELECT spec FROM trials WHERE status IN ('approved','pending_approval')")]
        ev = R.evaluate(frame, spec, n_trials(), approved)
        # record the holdout result before any model call, so a failed evaluator cannot free the spec for another look
        store.x("UPDATE trials SET kind='submitted', oos_stats=?, rationale=?, status='evaluating' WHERE spec_hash=?",
                (json.dumps(ev), f"{rationale}\nMechanism: {mechanism}", h))
        try:
            v = evaluator_verdict(store, llm, run_id, spec, rationale, mechanism, ev)
        except Exception as e:  # fail closed: no verdict means no promotion
            v = {"decision": "reject", "critique": f"evaluator failed ({type(e).__name__}: {e}); not promoted", "feedback": ""}
        status = "rejected" if not ev["pass"] else ("pending_approval" if v["decision"] == "promote" else "vetoed")
        store.x("UPDATE trials SET verdict=?, critique=?, status=? WHERE spec_hash=?",
                (json.dumps({"gates": ev["gates"], "evaluator": v["decision"]}), v["critique"], status, h))
        return {**R.researcher_view(ev["gates"], status == "pending_approval"),
                "evaluator_feedback": v["feedback"], "submissions_left": max_submissions - sub["n"]}

    tools = [
        Tool("list_universe", "Whitelisted features, liquid tradable targets, transforms, windows, horizons, current macro regime and data history.", obj({}), list_universe),
        Tool("kg_context", "Knowledge-graph neighbourhood of a node (e.g. theme:ai_capex, issuer:37996, series:BAA10Y) "
             "plus 14-day theme pressure from typed news events.", obj({"node_id": {"type": "string"}}), kg_context),
        Tool("trial_history", "Your research memory: past trials, IS stats, verdicts, and the current deflated hurdle.",
             obj({"limit": {"type": "integer"}}), trial_history),
        Tool("suggest_families", "Thompson-sampling allocator over tradable hypothesis families.", obj({}), suggest_families),
        credit_tool(store),
        Tool("backtest_in_sample", "In-sample walk-forward test of a spec. Every distinct spec counts as a trial "
             "and raises the significance hurdle for everything.", obj({"spec": spec_schema}), backtest_in_sample),
        Tool("submit_hypothesis", "Submit a spec to the independent evaluator (one-shot holdout test + critique). "
             "Limited per cycle.", obj({"spec": spec_schema, "rationale": {"type": "string"},
                                        "mechanism": {"type": "string", "description": "economic channel, 1-3 sentences"}}),
             submit_hypothesis),
    ]
    system = (
        "You are the autonomous Research agent of an institutional fixed-income & credit research OS at a regulated asset manager. "
        "Goal: discover robust, orthogonal, economically-motivated predictive signals strictly on the 21 LIQUID TRADABLE "
        "instruments (Treasury yields DGS2/DGS10/DGS30; curve slopes T10Y2Y, T3Y1Y, T5Y2Y, T5Y3Y, T7Y5Y, T10Y5Y; "
        "DV01-neutral curve boxes BOX_1S3S_5S10S, BOX_2S5S_5S10S, BOX_3S5S_5S7S; CDX_IG_5Y; duration-matched credit ETFs "
        "ETF_IG_XS_UST, ETF_HY_XS_UST, ETF_IG_CURVE_2S5S_5S10S, ETF_IG_CURVE_5S10S_LONG, ETF_HY_CURVE_FRONT_BROAD, "
        "ETF_FA_VS_HY, ETF_HY_LOAN_BASIS, and ETF_LOAN_XS_CASH), using rates, curve, carry/roll decay (CR_DECAY_*), "
        "inflation/TIPS, CDS, flow, FINRA TRACE, equity, stress and macro features. Aim for orthogonal 0.4-0.6 Sharpe "
        "sleeves that combine well in a risk-budgeted ERC portfolio (Gate 4 evaluates phase-invariant daily-tranched HAC "
        "t >= 1.50 net of realistic leg-scaled costs). CDS and FINRA TRACE start 2023-2024, so only short windows/horizons "
        "have enough history there. In-sample results include an anchored walk-forward check that must hold up. Use "
        "trial_history and suggest_families to avoid repeating dead ends, backtest_in_sample to explore deliberately "
        "(not grid search). You never see out-of-sample numbers or which holdout gates failed. Finish with a short summary.")
    return Agent("researcher", system, tools, effort="high", max_turns=30, token_budget=600_000)


def credit_tool(store):
    return Tool("credit_intel", "Issuer- and bond-level IG and HY credit context (live, not backtested). section: "
                "cds = single-name CDS names with the most new trading and unusual volume vs their 60-day average, last 5 "
                "days (DTCC public trades; gross, direction unknown); "
                "flows = IG and HY fund cash %, monthly creations/redemptions, and months of redemptions covered by cash (SEC N-PORT); "
                "positioning = an active fund's issuer weights vs its benchmark proxy (USIG for IG, USHY for HY) and their quarterly change; "
                "bonds = bond-level evaluated price changes between the last two N-PORT periods; "
                "etf_flows = daily ETF creations/redemptions (1d/5d/20d, USD mm) from issuer websites; "
                "etf_activity = issuers ETFs net bought/sold (change in par between daily holdings files); "
                "bond_spreads = per-bond YTW spread over the full Treasury curve, call-risk flags and cheap/rich vs sector median (iShares daily); "
                "new_issues = recent primary supply (bonds by iShares Effective Date, with 144A flag); "
                "hy_term = HY spread & YTW term structure across iBonds HY maturity ladder (IBHG-IBHL); "
                "funding = NY Fed SOFR repo dispersion, Primary Dealer HY/IG/UST inventory, and DTCC SOFR OIS swap curve & spreads; "
                "ratings = daily ETF-implied rating tiers (AAA-A, BBB, BB, B/CCC, Fallen Angels, CLO) and rating transitions; "
                "fundamentals = SEC EDGAR XBRL PIT credit screen (net leverage, interest coverage, leverage deterioration; query IG or HY); "
                "social = live PIT news & X/social catalyst feed across Finnhub, Massive/Polygon, GDELT and X (optional query filter); "
                "merton = equity-to-credit Merton lead-lag divergence screen on real equity & bond YTW spreads; "
                "curve_rv = cheap/rich bond YTW spread RV vs (sector, rating_tier, duration) net of realistic bid-ask; "
                "alpha_radar = unified cross-sectional alpha radar (Merton, curve RV, forced flows, fundamental deterioration); "
                "issuers = largest issuers held, with equity ticker, SEC CIK, industry and index weights (query IG or HY); "
                "issuer = one issuer's funds, rating tiers, PIT XBRL fundamentals, 8-K filings, news/social and CDS trading (query = ticker, CUSIP or name).",
                obj({"section": {"type": "string", "enum": ["cds", "flows", "positioning", "bonds", "etf_flows", "etf_activity",
                                                            "bond_spreads", "new_issues", "hy_term", "funding",
                                                            "ratings", "fundamentals", "social", "merton", "curve_rv",
                                                            "alpha_radar", "issuers", "issuer"]},
                     "fund": {"type": "string", "description": "optional fund ticker. IG: USIG, LQD, IGIB, IGSB, VCIT, PIGIX, VFIDX. "
                              "HY: USHY, HYG, HYBB, HYDB, HYGH, FALN, ANGL, JNK, SJNK, SRLN, SHYG, IBHG-IBHL, VWEHX, PHIYX, PRHYX"},
                     "query": {"type": "string", "description": "issuers: IG or HY; issuer: ticker, CUSIP or name"}}),
                lambda section, fund=None, query=None: credit_intel(store, section, fund, query))


# ----------------------------------------------------------------------------- briefing agent
def theme_pressure(store, days):
    """Live-only: typed news events by theme and credit direction. NOT backtestable (news history ~days)."""
    import pandas as pd
    cut = (pd.Timestamp.today().normalize() - pd.Timedelta(days=int(days))).strftime("%Y-%m-%d")
    rows = store.q("SELECT e.dst theme, n.props FROM edges e JOIN nodes n ON n.id=e.src "
                   "WHERE e.rel='about' AND e.valid_time >= ?", (cut,))
    out = {}
    for r in rows:
        d = json.loads(r["props"]).get("credit_direction")
        d = d if d in DIRECTIONS else "neutral"
        out.setdefault(r["theme"], {"positive": 0, "negative": 0, "neutral": 0})[d] += 1
    return out


def trade_idea(spec, signal, z):
    """Map a live signal to an instrument and direction with the backtested rule (position = sign of the signal),
    abstaining when the signal is unremarkable against its history. A research idea for a human, never an order."""
    inst, up, down = TRADES[spec["target"]]
    if abs(z) < 0.5 or signal == 0:
        return f"{inst}: no trade (signal within 0.5 sd of its history)"
    return f"{inst}: {up if signal > 0 else down}, horizon {spec['horizon']} business days"


def live_signals(store, frame):
    out = []
    for r in store.q("SELECT id, spec, status, oos_stats FROM trials WHERE status IN ('approved','pending_approval')"):
        spec = json.loads(r["spec"])
        s = frame.signal(spec).dropna()
        if s.empty:
            continue
        # rank-IC backtest compares against the signal's full history, so the view is relative to that
        z = float((s.iloc[-1] - s.mean()) / (s.std() or 1))
        oos = json.loads(r["oos_stats"] or "{}").get("oos", {})
        out.append({"trial_id": r["id"], "status": r["status"], "family": R.family(spec), "spec": spec,
                    "as_of": str(s.index[-1].date()), "signal": round(float(s.iloc[-1]), 3), "signal_z_hist": round(z, 2),
                    "implied": f"{spec['target']} {'above' if z > 0 else 'below'}-typical change over {spec['horizon']}bd",
                    "trade_idea": trade_idea(spec, float(s.iloc[-1]), z), "oos_ic": oos.get("ic"), "oos_spread_bp": oos.get("spread_bp"),
                    "oos_sharpe_ann": oos.get("sharpe_ann"),
                    "walk_forward": {k: v for k, v in (json.loads(r["oos_stats"] or "{}").get("is", {}).get("walk_forward") or {}).items()
                                     if k != "by_fold"}})
    return out


# FINRA yields ~100 series; the snapshot shows these, the rest stay research features.
FINRA_HEADLINE = {"FINRA_SNT_IG_NETCUSTBUY", "FINRA_SNT_HY_NETCUSTBUY", "FINRA_S144_HY_NETCUSTBUY",
                  "FINRA_BRD_IG_ADVMINUSDEC", "FINRA_BRD_IG_TOTALVOLUME", "FINRA_B144_IG_TOTALVOLUME",
                  "FINRA_TSY_NOM_D2CSHARE"}


def market_snapshot(frame):
    w = frame.w.dropna(how="all").tail(260)
    out = {}
    for sid in R.FEATURES:
        if sid.startswith("FINRA_") and sid not in FINRA_HEADLINE:
            continue
        s = w[sid].dropna()
        if len(s) > 21 and sid not in R.COUNTS:
            d = float(s.iloc[-1] - s.iloc[-21])  # only %-quoted series convert to bp; the rest change in their own units
            out[sid] = {"last": round(float(s.iloc[-1]), 3),
                        **({"chg_20d_bp": round(d * 100, 1)} if "%" in R.FEATURES[sid] else {"chg_20d": round(d, 3)}),
                        "z_1y": round(float((s.iloc[-1] - s.mean()) / (s.std() or 1)), 2), "as_of": str(s.index[-1].date())}
    return out


# ----------------------------------------------------------------------------- Phase 4: Value-Trap Audit, Trade Memos & Anomaly Agent
VALUE_TRAP_KEYWORDS = (
    "uptier", "liability management", "lme", "drop-down", "dropdown", "covenant breach",
    "default", "bankruptcy", "chapter 11", "restructuring", "distressed exchange",
    "going concern", "lbo", "leveraged buyout", "downgrade", "sec investigation", "litigation",
)


# Material SEC Form 8-K credit-distress items (separates bankruptcy/default/impairment/delisting/restatement
# from routine Item 5.02 executive/director governance departures that fire across most large-cap issuers).
MATERIAL_8K_ITEMS = ("1.03", "2.04", "2.06", "3.01", "4.02")
MATERIAL_8K_TAGS = ("distress", "restructuring", "impairment", "bankruptcy", "default", "delisting", "non_reliance")


def value_trap_audit(store, query):
    """Deterministic catalyst & value-trap screening audit for an issuer (ticker, CUSIP or name).

    Fails closed to `UNKNOWN` when neither US-GAAP PIT XBRL fundamentals nor SEC 8-K filings exist
    (e.g., foreign private issuers filing 20-F/6-K under IFRS), preventing missing-data false-LOW passes.
    Separates material credit-distress 8-K items (1.03, 2.04, 2.06, 3.01, 4.02) from routine Item 5.02
    governance departures.
    """
    from . import refdata, social
    prof = refdata.issuer_profile(store, query)
    if "note" in prof:
        return prof
    flags = []
    fn = prof.get("xbrl_fundamentals_pit") or {}
    filings_8k = prof.get("filings_8k") or []
    has_pit_coverage = bool(fn) or bool(filings_8k)

    if fn.get("net_leverage") is not None and fn["net_leverage"] >= 6.0:
        flags.append(f"high_net_leverage ({fn['net_leverage']}x)")
    if fn.get("leverage_chg_qoq") is not None and fn["leverage_chg_qoq"] >= 1.0:
        flags.append(f"leverage_spike (+{fn['leverage_chg_qoq']}x QoQ)")
    if fn.get("interest_coverage") is not None and fn["interest_coverage"] < 2.0:
        flags.append(f"weak_interest_coverage ({fn['interest_coverage']}x)")
    if fn.get("cash_st_debt") is not None and fn["cash_st_debt"] < 0.5:
        flags.append(f"tight_liquidity (cash/ST-debt={fn['cash_st_debt']}x)")

    # Market-implied credit distress check: non-callable secondary spread >= 1000 bp, OR low dollar price
    # (< 70) paired with wide credit spread (>= 500 bp) ON THE SAME BOND — avoids falsely flagging low-coupon 30Y IG bonds.
    c6 = (prof.get("issuer") or {}).get("cusip6")
    mkt_distressed = False
    if c6 and store.has_table("bond_spread_hist"):
        br = store.q(
            "SELECT avg(spread_bp) sp, min(price) min_px, "
            "max(CASE WHEN price < 70.0 AND spread_bp >= 500.0 THEN 1 ELSE 0 END) same_bond_dist "
            "FROM bond_spread_hist "
            "WHERE substr(cusip,1,6)=? AND call_risk=0 AND asof=(SELECT max(asof) FROM bond_spread_hist)",
            (c6,),
        )
        if br and br[0]["sp"] is not None:
            sp_val = float(br[0]["sp"])
            min_px = float(br[0]["min_px"]) if br[0]["min_px"] is not None else 100.0
            if sp_val >= 1000.0 or int(br[0]["same_bond_dist"] or 0) == 1:
                mkt_distressed = True
                flags.append(f"distressed_market_pricing (avg_sp={sp_val:.0f}bp, min_px={min_px:.1f})")

    distress_8k, governance_8k = [], []
    for f in filings_8k:
        tl = (f.get("title") or "").lower()
        its = str(f.get("items") or "")
        is_mat = any(code in its for code in MATERIAL_8K_ITEMS) or any(k in tl for k in MATERIAL_8K_TAGS)
        if is_mat:
            distress_8k.append(f)
        elif "5.02" in its or "exec_departure" in tl:
            governance_8k.append(f)
    if distress_8k:
        flags.append(f"recent_8k_distress ({len(distress_8k)} material filings)")

    # Scan tagged news + live social feed for LME/covenant/default keywords
    issuer_news = list(prof.get("news") or [])
    q_name = prof["issuer"].get("ticker") or prof["issuer"].get("name") or query
    extra_soc = social.social_feed(store, query=q_name, days=14, limit=15).get("items") or []
    seen_t, hits = set(), []
    for item in issuer_news + extra_soc:
        t = item.get("title") or ""
        if t in seen_t:
            continue
        seen_t.add(t)
        tl = t.lower()
        matched = [kw for kw in VALUE_TRAP_KEYWORDS if kw in tl]
        if matched:
            hits.append({"date": item.get("date") or item.get("valid_time"), "source": item.get("source"),
                         "title": t, "keywords": matched})
    if hits:
        flags.append(f"catalyst_red_flags ({len(hits)} articles/posts)")

    if not has_pit_coverage and not hits and not mkt_distressed:
        risk = "UNKNOWN"
        flags.append("insufficient_pit_coverage (no US-GAAP XBRL or 8-K filings; e.g. foreign IFRS issuer)")
    elif mkt_distressed or len(flags) >= 2 or any("catalyst_red_flags" in f or "8k_distress" in f for f in flags):
        risk = "HIGH"
    elif flags:
        risk = "MODERATE"
    else:
        risk = "LOW"
    return {
        "issuer": prof["issuer"],
        "value_trap_risk": risk,
        "coverage_status": "covered" if has_pit_coverage else "unknown_no_usgaap_8k",
        "flags": flags,
        "xbrl_fundamentals_pit": fn,
        "etf_implied_ratings": prof.get("etf_implied_ratings"),
        "distress_8k_filings": distress_8k[:5],
        "governance_8k_notes": governance_8k[:5],
        "catalyst_keyword_hits": hits[:8],
        "pit_note": "experimental deterministic live screening context only; never fed into historical backtests",
    }


def build_trade_memo(store, frame, trial_id, run_id="manual", catalyst_query=None):
    """Build and persist a structured PM-ready Trade Memo with Walk-Forward Proof Card for a submitted/approved trial."""
    rows = store.q("SELECT * FROM trials WHERE id=?", (int(trial_id),))
    if not rows:
        raise ValueError(f"trial {trial_id} not found")
    tr = rows[0]
    spec = json.loads(tr["spec"])
    ev = json.loads(tr["oos_stats"] or "{}")
    is_, oos = ev.get("is") or {}, ev.get("oos") or {}
    meta = R.TARGET_META.get(spec["target"], {"duration": 1.0, "tc_bp": 5.0})
    s = frame.signal(spec).dropna()
    sig_val = float(s.iloc[-1]) if not s.empty else 0.0
    z_val = float((sig_val - s.mean()) / (s.std() or 1.0)) if not s.empty else 0.0
    inst, up, down = TRADES[spec["target"]]
    direction_txt = up if sig_val > 0 else down
    legs = [
        {"role": "primary", "instrument": inst, "direction": direction_txt,
         "target_series": spec["target"], "horizon_bdays": spec["horizon"]},
        {"role": "rate_hedge", "instrument": "Duration-matched UST / SOFR swap",
         "duration_years": meta["duration"], "est_one_way_tc_bp": meta["tc_bp"]},
    ]
    proof_card = {
        "in_sample": {
            "n": is_.get("n"), "ic": is_.get("ic"), "t": is_.get("t"), "hac_t": is_.get("hac_t"),
            "gross_sharpe_ann": is_.get("sharpe_ann"), "net_sharpe_ann": is_.get("net_sharpe_ann"),
            "tranched_net_sharpe_ann": is_.get("tranched_net_sharpe_ann"),
            "max_drawdown_bp": is_.get("max_drawdown_bp"), "dsr": is_.get("dsr"),
            "pbo_cscv": is_.get("pbo"), "split_mode": is_.get("split_mode"),
            "pub_lag_bdays": is_.get("pub_lag_bdays"), "regimes": is_.get("regimes"),
            "walk_forward": {k: v for k, v in (is_.get("walk_forward") or {}).items() if k != "by_fold"},
        },
        "out_of_sample": {
            "n": oos.get("n"), "ic": oos.get("ic"), "t": oos.get("t"), "hac_t": oos.get("hac_t"),
            "gross_sharpe_ann": oos.get("sharpe_ann"), "net_sharpe_ann": oos.get("net_sharpe_ann"),
            "tranched_net_sharpe_ann": oos.get("tranched_net_sharpe_ann"),
            "net_return_ann_pct": oos.get("net_return_ann_pct"),
            "cost_drag_ann_bp": oos.get("cost_drag_ann_bp"),
            "avg_tc_stress_mult": oos.get("avg_tc_stress_mult"),
            "max_drawdown_bp": oos.get("max_drawdown_bp"), "dsr": oos.get("dsr"),
            "split_mode": oos.get("split_mode"), "regimes": oos.get("regimes"),
        },
        "gates": ev.get("gates"),
        "hurdle_t": ev.get("hurdle_t"),
        "n_trials": ev.get("n_trials"),
        "marginal_sharpe_delta": ev.get("marginal_sharpe_delta"),
    }
    entry_exit = {
        "as_of": str(s.index[-1].date()) if not s.empty else None,
        "signal_value": round(sig_val, 3), "signal_z_hist": round(z_val, 2),
        "entry_rule": f"|signal_z| >= 0.5 on {spec['feature']} ({spec['transform']}, {spec['window']}d)",
        "exit_rule": f"Signal sign flip or {spec['horizon']}-business-day horizon expiry",
        "trade_idea": trade_idea(spec, sig_val, z_val),
    }
    catalyst = value_trap_audit(store, catalyst_query) if catalyst_query else {"note": "index/macro trade; no single-issuer trap audit requested"}
    kill_criteria = (
        f"Stop/kill if rolling 60d live net P&L breaches 1.5x historical OOS max drawdown "
        f"({oos.get('max_drawdown_bp')} bp), if SOFR_DISPERSION > 25 bp funding stress triggers, "
        f"or upon PM revocation."
    )
    # Supersede any prior pending_approval memo for the same trial_id to prevent duplicate conflicting memos
    store.x("UPDATE trade_memos SET status='superseded' WHERE trial_id=? AND status='pending_approval'", (int(trial_id),))
    title = f"[Trial #{trial_id}] {inst} — {direction_txt} ({spec['horizon']}bd)"
    mid = store.x(
        "INSERT INTO trade_memos(run_id,trial_id,title,legs,hedge_ratio,entry_exit,proof_card,catalyst_audit,kill_criteria,status,created) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, int(trial_id), title, json.dumps(legs), f"DV01-neutral (mod dur ~{meta['duration']}y)",
         json.dumps(entry_exit), json.dumps(proof_card), json.dumps(catalyst), kill_criteria, "pending_approval", now()))
    return {"memo_id": mid, "title": title, "status": "pending_approval", "proof_card": proof_card, "entry_exit": entry_exit}


def anomaly_agent(store, frame, run_id):
    """Agent 1 of the 5-agent Hedge-Fund Pod: Data & Market-Anomaly Agent."""
    tools = [
        Tool("market_snapshot", "Latest levels, 20d changes and 1y z-scores across rates, spreads, OFR stress, funding and flows.",
             obj({}), lambda: market_snapshot(frame)),
        credit_tool(store),
    ]
    system = (
        "You are the Data & Market-Anomaly Agent of a fixed-income hedge-fund research pod. "
        "Inspect funding/SOFR dispersion, Primary Dealer HY inventory, daily rating transitions / Fallen Angels, "
        "30-day 144A primary supply, ETF par-flow extremes, and cross-sectional Merton/curve RV dislocations. "
        "Emit a concise, structured anomaly memo highlighting the top 3-5 actionable market dislocations and any stale/missing feeds."
    )
    return Agent("anomaly", system, tools, effort="low", max_turns=6, token_budget=100_000)


def briefing_agent(store, frame, run_id):
    brief = {}

    def write_brief(markdown):
        brief["md"] = markdown
        store.x("UPDATE runs SET summary=? WHERE id=?", (markdown, run_id))
        return {"saved": True}

    def emit_trade_memo(trial_id, catalyst_query=None):
        return build_trade_memo(store, frame, trial_id, run_id=run_id, catalyst_query=catalyst_query)

    def sync_desk_memos():
        from .recommendations import sync_desk_trade_memos
        return sync_desk_trade_memos(store, frame, run_id=run_id)

    def portfolio_summary():
        from .portfolio import portfolio_report
        rep = portfolio_report(store, frame)
        return {
            "as_of": rep["as_of"], "regime": rep["regime"]["current"],
            "selected_sleeves": rep["selected_sleeves"],
            "composite_performance": {k: rep["composite_performance"].get(k) for k in ("in_sample", "out_of_sample", "diversification_ratio_oos", "effective_n_bets")},
            "net_key_rate_dv01_ladder": rep["net_key_rate_dv01_ladder"],
        }

    def credit_desk_summary():
        from . import credit_desk as CD
        cv = CD.single_name_credit_curves(store, limit=10)
        tmt = CD.tmt_refi_rv_screen(store)
        return {
            "performing_curves": cv.get("performing_curve_recommendations", [])[:6],
            "performing_boxes": cv.get("performing_box_recommendations", [])[:6],
            "tmt_stage_counts": tmt.get("stage_counts"),
            "tmt_top_candidates": [r for r in tmt.get("issuers", []) if r["refi_stage"] != "MONITOR"][:10],
        }

    tools = [
        credit_tool(store),
        Tool("live_signals", "Current readings of approved and pending-approval hypotheses, each with a trade idea.", obj({}),
             lambda: live_signals(store, frame)),
        Tool("portfolio_summary", "Multi-desk expanding-window ERC portfolio, net key-rate DV01 ladder, and PIT macro regime.", obj({}),
             portfolio_summary),
        Tool("credit_desk_summary", "Performing single-name corporate credit curves (DV01-neutral carry+roll, CUSIPs) and leveraged cash-flow TMT refinancing RV.", obj({}),
             credit_desk_summary),
        Tool("market_snapshot", "Latest level, 20d change and 1y z-score of every market, CDS, flow and macro series.", obj({}),
             lambda: market_snapshot(frame)),
        Tool("theme_pressure", "Typed-event counts by theme and credit direction over the last N days (live-only, "
             "not backtested).", obj({"days": {"type": "integer"}}), lambda days: theme_pressure(store, days)),
        Tool("recent_research", "This cycle's trials and verdicts.", obj({}),
             lambda: store.q("SELECT id, family, status, critique FROM trials WHERE run_id=? AND kind='submitted'", (run_id,))),
        Tool("value_trap_audit", "Run deterministic value-trap & catalyst check (8-K distress, PIT XBRL leverage/coverage, "
             "market distress pricing, live news/X LME keywords) on a specific issuer ticker, CUSIP or name.",
             obj({"query": {"type": "string"}}), lambda query: value_trap_audit(store, query)),
        Tool("emit_trade_memo", "Build and queue a structured PM Trade Memo with Walk-Forward Proof Card for a promoted trial.",
             obj({"trial_id": {"type": "integer"}, "catalyst_query": {"type": "string"}}), emit_trade_memo),
        Tool("sync_desk_memos", "Generate and queue deduplicated PM Trade Memos across all 4 desk archetypes (Macro ERC net-DV01, "
             "duration-matched Credit ETF curves, performing Single-Name credit curves, and TMT refinancing RV pairs).",
             obj({}), sync_desk_memos),
        Tool("write_brief", "Save the final signal brief (markdown).", obj({"markdown": {"type": "string"}}), write_brief),
    ]
    system = ("You are the Trade Structuring & PM Brief agent. Write a concise IG and HY credit brief for fixed-income PMs: market "
              "state (spreads vs Treasuries, CDX, SOFR funding/swap spreads, Primary Dealer inventory, OFR stress), multi-desk ERC "
              "portfolio & net key-rate DV01 ladder (call portfolio_summary), performing single-name corporate credit curves & "
              "leveraged cash-flow TMT refinancing RV (call credit_desk_summary), rating migrations / Fallen Angels, "
              "cross-sectional Merton & curve RV dislocations (audit candidates with value_trap_audit), live signals, "
              "net-of-cost walk-forward & holdout proof, approval status, typed events by theme, research outcomes, and caveats. "
              "Call sync_desk_memos once to queue deduplicated PM Trade Memos across all 4 desk archetypes, and emit_trade_memo "
              "for any newly promoted pending_approval trial. Clearly separate backtested sleeves from live/prospective credit RV "
              "recommendations, label pending_approval ones NOT yet approved by a human, and say they are research ideas, not orders. "
              "Call write_brief once.")
    return Agent("briefer", system, tools, effort="medium", max_turns=10, token_budget=180_000)


def record_live_ledger(store, frame):
    """Append immutable live forward paper-trading calls for approved/pending trials and mark matured calls to market.
    Solves the LLM pretraining-cutoff verification problem by tracking true out-of-time realized performance."""
    import pandas as pd
    if not store.has_table("signal_ledger"):
        return {"recorded": 0, "marked": 0}
    trials = store.q("SELECT id, spec, status FROM trials WHERE status IN ('approved','pending_approval')")
    recorded = 0
    for r in trials:
        spec = json.loads(r["spec"])
        s = frame.signal(spec).dropna()
        if s.empty:
            continue
        dt = s.index[-1]
        dt_str = str(dt.date())
        val = float(s.iloc[-1])
        z = float((val - s.mean()) / (s.std() or 1.0))
        pos = 0.0 if (abs(z) < 0.5 or val == 0.0) else (1.0 if val > 0 else -1.0)
        tgt_s = frame.w[spec["target"]].dropna() if spec["target"] in frame.w else pd.Series(dtype=float)
        lvl = float(tgt_s.loc[:dt].iloc[-1]) if not tgt_s.loc[:dt].empty else None
        before = store.q("SELECT 1 FROM signal_ledger WHERE date=? AND trial_id=?", (dt_str, r["id"]))
        if not before:
            store.x(
                "INSERT OR IGNORE INTO signal_ledger(date,trial_id,target,position,signal_val,signal_z,"
                "target_level,fwd_ret_bp,net_ret_bp,status,recorded) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (dt_str, r["id"], spec["target"], pos, round(val, 4), round(z, 3), lvl, None, None, r["status"], now()))
            recorded += 1

    # Mark matured open entries (horizon business days elapsed) against realized market closes
    open_rows = store.q("SELECT l.*, t.spec FROM signal_ledger l JOIN trials t ON t.id=l.trial_id WHERE l.net_ret_bp IS NULL")
    marked = 0
    for row in open_rows:
        spec = json.loads(row["spec"])
        h = spec["horizon"]
        dt = pd.Timestamp(row["date"])
        y = frame.target(spec["target"], h)
        if dt not in y.index or pd.isna(y.loc[dt]):
            continue
        dy = float(y.loc[dt])
        pos = float(row["position"])
        meta = R.TARGET_META.get(spec["target"], {"kind": "rate_pct", "duration": 1.0, "tc_bp": 0.0})
        is_tr = meta["kind"] == "tr_index"
        is_ml = bool(meta.get("multi_leg", False))
        dur_v = frame.duration_series(spec["target"]).loc[dt] if dt in frame.w.index else meta["duration"]
        dur = float(dur_v) if pd.notna(dur_v) else float(meta["duration"])
        conv_v = frame.convexity_series(spec["target"]).loc[dt] if dt in frame.w.index else 0.0
        conv = float(conv_v) if pd.notna(conv_v) else (dur * (dur + 1.0))
        tc_v = frame.tc_series(spec["target"]).loc[dt] if dt in frame.w.index else meta["tc_bp"]
        tc = float(tc_v) if pd.notna(tc_v) else float(meta["tc_bp"])
        carry_v = frame.carry_series(spec["target"], h).loc[dt] if dt in frame.w.index else 0.0
        carry = float(carry_v) if pd.notna(carry_v) else 0.0
        c_bp = 0.0 if is_tr else (-pos * carry)
        conv_bp = 0.0 if (is_tr or is_ml) else (-pos * 0.5 * conv * (dy ** 2) / 10000.0)
        fwd_bp = round(pos * dy * dur + conv_bp + c_bp, 2)
        net_bp = round(fwd_bp - (2.0 * tc if pos != 0 else 0.0), 2)
        store.update("UPDATE signal_ledger SET fwd_ret_bp=?, net_ret_bp=? WHERE date=? AND trial_id=? AND net_ret_bp IS NULL",
                     (fwd_bp, net_bp, row["date"], row["trial_id"]))
        marked += 1
    return {"recorded": recorded, "marked": marked}


def ledger_summary(store, limit=100):
    """Return forward live paper-trading ledger entries and aggregate realized performance."""
    if not store.has_table("signal_ledger"):
        return {"entries": [], "summary": {"total_calls": 0, "matured": 0}}
    rows = store.q("SELECT * FROM signal_ledger ORDER BY date DESC, trial_id DESC LIMIT ?", (int(limit),))
    matured = [r for r in rows if r["net_ret_bp"] is not None and r["position"] != 0]
    cum_net = round(sum(r["net_ret_bp"] for r in matured), 2) if matured else 0.0
    hit = round(sum(1 for r in matured if r["net_ret_bp"] > 0) / len(matured), 3) if matured else None
    return {
        "summary": {
            "total_calls": len(rows),
            "matured_active_calls": len(matured),
            "cum_net_ret_bp": cum_net,
            "realized_hit_rate": hit,
        },
        "entries": rows,
    }


# ----------------------------------------------------------------------------- orchestrator
def run_cycle(store, llm, run_id=None, submissions=3, docs=60, ingest=True, offline=False, pod=False):
    run_id = run_id or uuid.uuid4().hex[:10]
    store.x("INSERT OR REPLACE INTO runs(id,kind,status,started) VALUES(?,?,?,?)", (run_id, "cycle", "running", now()))
    try:
        if ingest:
            store.audit(run_id, "orchestrator", "ingest", ingest_all(store, offline=offline))
        frame = R.Frame(store)
        if pod:  # 5-agent Hedge-Fund Pod adds the Data & Market-Anomaly Agent ahead of Knowledge/Research
            an = anomaly_agent(store, frame, run_id)
            run_agent(store, llm, an, f"Run daily data/market-anomaly scan for {now()[:10]}.", run_id)
        k = knowledge_agent(store, run_id, docs)
        run_agent(store, llm, k, f"Process up to {docs} unprocessed news documents into typed events.", run_id)
        r = researcher_agent(store, llm, frame, run_id, submissions)
        run_agent(store, llm, r, f"Run one research cycle. You have {submissions} submissions. Today is {now()[:10]}.", run_id)
        b = briefing_agent(store, frame, run_id)
        run_agent(store, llm, b, "Write today's fixed-income signal brief.", run_id)
        store.audit(run_id, "orchestrator", "ledger", record_live_ledger(store, frame))
        status = "done"
    except Exception as e:
        store.audit(run_id, "orchestrator", "error", {"error": f"{type(e).__name__}: {e}"})
        status = "error"
    _finish(store, run_id, status)
    return run_id


def _finish(store, run_id, status):
    usage = {}  # summed from the audit trail so nested agents (evaluator) are included
    for r in store.q("SELECT agent, payload FROM audit WHERE run_id=? AND kind='llm'", (run_id,)):
        u = usage.setdefault(r["agent"], {})
        for k, v in json.loads(r["payload"])["usage"].items():
            u[k] = u.get(k, 0) + v
    store.x("UPDATE runs SET status=?, finished=?, usage=? WHERE id=?", (status, now(), json.dumps(usage), run_id))


def reevaluate(store, llm, reason, run_id=None, brief=True):
    """Re-score holdout-tested trials after a fix to the evaluation pipeline.
    Outcome-independent by construction: every trial no person has decided yet, once, in id order, with the
    hurdle from its original submission. Previous results go to the audit first; the researcher is not involved."""
    run_id = run_id or uuid.uuid4().hex[:10]
    store.x("INSERT INTO runs(id,kind,status,started) VALUES(?,?,?,?)", (run_id, "reevaluation", "running", now()))
    status = "done"
    try:
        frame = R.Frame(store)
        for t in store.q("SELECT * FROM trials WHERE kind='submitted' AND status NOT IN ('approved','rejected_by_human') ORDER BY id"):
            spec, old = json.loads(t["spec"]), json.loads(t["oos_stats"])
            # duplicate gate: only signals promoted before this one, with their statuses after this re-evaluation
            earlier = [json.loads(r["spec"]) for r in store.q(
                "SELECT spec FROM trials WHERE id<? AND status IN ('approved','pending_approval')", (t["id"],))]
            ev = R.evaluate(frame, spec, old["n_trials"], earlier)
            ev["reevaluated"] = {"at": now(), "reason": reason,
                                 "previous": {k: old.get(k) for k in ("is", "oos", "hurdle_t", "gates")}}
            store.audit(run_id, "orchestrator", "reevaluation", {"trial_id": t["id"], "reason": reason, "previous": {
                k: t[k] for k in ("is_stats", "oos_stats", "verdict", "critique", "status")}})
            store.x("UPDATE trials SET is_stats=?, oos_stats=?, status='evaluating' WHERE id=?",
                    (json.dumps(ev["is"]), json.dumps(ev), t["id"]))
            note = ("[Re-evaluation: " + reason + ". The rationale below was written at submission and quotes the "
                    "earlier figures; judge the figures in 'evaluation'.]\n")
            try:
                v = evaluator_verdict(store, llm, run_id, spec, note + (t["rationale"] or ""), "", ev, feedback=False)
            except Exception as e:  # fail closed, as in submission
                v = {"decision": "reject", "critique": f"evaluator failed ({type(e).__name__}: {e}); not promoted"}
            st = "rejected" if not ev["pass"] else ("pending_approval" if v["decision"] == "promote" else "vetoed")
            store.x("UPDATE trials SET verdict=?, critique=?, status=? WHERE id=?",
                    (json.dumps({"gates": ev["gates"], "evaluator": v["decision"]}), v["critique"], st, t["id"]))
        if brief:
            run_agent(store, llm, briefing_agent(store, frame, run_id), "Write today's fixed-income signal brief.", run_id)
    except Exception as e:
        store.audit(run_id, "orchestrator", "error", {"error": f"{type(e).__name__}: {e}"})
        status = "error"
    _finish(store, run_id, status)
    return run_id


def agency_report(store, run_id=None):
    """Evidence that behaviour is model-directed, computed from the audit trail."""
    w, a = ("WHERE run_id=?", (run_id,)) if run_id else ("", ())
    rows = store.q(f"SELECT id, run_id, agent, kind, payload FROM audit {w} ORDER BY id", a)
    calls = [(r["id"], r["agent"], json.loads(r["payload"])) for r in rows if r["kind"] == "tool"]
    runs = {r["id"]: r["run_id"] for r in rows}
    recovered = sum(1 for i, ag, p in calls if p["is_error"] and any(
        j > i and ag2 == ag and runs[j] == runs[i] and q["name"] == p["name"] and not q["is_error"] for j, ag2, q in calls))
    seqs = {}
    for _, ag, p in calls:
        seqs.setdefault(ag, []).append(p["name"])
    subs = [(i, p) for i, ag, p in calls if p["name"] == "submit_hypothesis"]
    revisions = []
    for (i0, p0), (i1, p1) in zip(subs, subs[1:]):
        try:
            o = json.loads(p0["output"])
            st = o.get("result") or o.get("status")  # older recorded runs used "status"
        except (ValueError, AttributeError):
            continue
        if st in ("rejected", "vetoed", "not_promoted") and p1["input"]["spec"] != p0["input"]["spec"]:
            revisions.append({"rejected_audit_id": i0, "revised_audit_id": i1,
                              "changed": sorted(k for k in p1["input"]["spec"] if p1["input"]["spec"][k] != p0["input"]["spec"].get(k))})
    return {
        "tool_sequence_by_agent": seqs,
        "goal_directed": [{"audit_id": r["id"], "agent": r["agent"]} for r in rows if r["kind"] == "goal"],
        "autonomous_tool_choices": len(calls),
        "tool_errors_returned_to_model": sum(1 for _, _, p in calls if p["is_error"]),
        "tool_errors_then_recovered": recovered,
        "memory_reads": sum(1 for _, _, p in calls if p["name"] in ("trial_history", "kg_context", "recent_research")),
        "allocator_calls": sum(1 for _, _, p in calls if p["name"] == "suggest_families"),
        "in_sample_explorations": sum(1 for _, _, p in calls if p["name"] == "backtest_in_sample"),
        "submissions": len(subs),
        "revisions_after_rejection": revisions,
        "evaluator_vetoes": store.q("SELECT count(*) n FROM trials WHERE status='vetoed'")[0]["n"],
        "refusals": sum(1 for r in rows if r["kind"] == "refusal"),
    }
