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
    "DGS2": ("2Y UST", "short duration", "long duration"), "DGS10": ("10Y UST", "short duration", "long duration"),
    "DGS30": ("30Y UST", "short duration", "long duration"), "T10Y2Y": ("UST 2s10s", "steepener", "flattener"),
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
        docs = store.q("SELECT id, title, valid_time FROM docs WHERE source='news' AND processed=0 "
                       "ORDER BY valid_time DESC LIMIT ?", (limit,))
        seen["n"] += len(docs)
        return {"documents": docs, "remaining_unprocessed": store.q(
            "SELECT count(*) n FROM docs WHERE source='news' AND processed=0")[0]["n"] - len(docs)}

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


def researcher_agent(store, llm, frame, run_id, max_submissions):
    sub = {"n": 0}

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
                "targets": {t: rng.get(t) for t in R.TARGETS}, "transforms": R.TRANSFORMS, "windows": R.WINDOWS,
                "horizons_bdays": R.HORIZONS, "target_definition": "forward change in bp over horizon",
                "holdout": f"last {int(R.OOS_FRACTION * 100)}% of joint history is held out; you only ever see IS",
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
        return {"thompson_draw": R.thompson(store.q("SELECT family, is_stats FROM trials")),
                "note": "families with more IS successes get sampled more often; explore others too"}

    def backtest_in_sample(spec):
        spec = R.validate(spec)
        h, st, cached = log_is(spec)
        return {"spec_hash": h, "in_sample": st, "cached": cached, "distinct_specs_tested": n_trials(),
                "hurdle_t_now": R.hurdle(n_trials())}

    def submit_hypothesis(spec, rationale, mechanism):
        if sub["n"] >= max_submissions:
            return {"error": "submission budget for this cycle exhausted; stop and summarise"}
        spec = R.validate(spec)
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
        Tool("list_universe", "Whitelisted features, targets, transforms, windows, horizons and data history.", obj({}), list_universe),
        Tool("kg_context", "Knowledge-graph neighbourhood of a node (e.g. theme:ai_capex, issuer:37996, series:BAA10Y) "
             "plus 14-day theme pressure from typed news events.", obj({"node_id": {"type": "string"}}), kg_context),
        Tool("trial_history", "Your research memory: past trials, IS stats, verdicts, and the current deflated hurdle.",
             obj({"limit": {"type": "integer"}}), trial_history),
        Tool("suggest_families", "Thompson-sampling allocator over hypothesis families.", obj({}), suggest_families),
        credit_tool(store),
        Tool("backtest_in_sample", "In-sample walk-forward test of a spec. Every distinct spec counts as a trial "
             "and raises the significance hurdle for everything.", obj({"spec": SPEC}), backtest_in_sample),
        Tool("submit_hypothesis", "Submit a spec to the independent evaluator (one-shot holdout test + critique). "
             "Limited per cycle.", obj({"spec": SPEC, "rationale": {"type": "string"},
                                        "mechanism": {"type": "string", "description": "economic channel, 1-3 sentences"}}),
             submit_hypothesis),
    ]
    system = (
        "You are the autonomous Research agent of a fixed-income research OS at a regulated asset manager. "
        "Goal: discover robust, economically-motivated predictive signals for investment-grade and high-yield credit spreads (IG and HY "
        "cash OAS, CDX IG), Treasury yields and the curve, using rates, CDS, flow, FINRA TRACE breadth and customer "
        "flow, equity, macro, regulatory and filing features. CDS and basis series start mid-2024 and FINRA TRACE "
        "late 2023, so only short windows and horizons have enough history there. In-sample results include an anchored walk-forward check that must hold up (it fails when "
        "there is too little history to run it). You choose what to investigate. Use trial_history (memory) and suggest_families to avoid "
        "repeating dead ends, kg_context for current themes and events, backtest_in_sample to explore. "
        "Every in-sample look raises the deflated hurdle, so explore deliberately (a handful of specs per idea), "
        "not by grid search. Submit only specs you believe will clear the gates; when one is not promoted, read the "
        "in-sample gates and feedback and revise the idea, not just the parameters. You never see out-of-sample "
        "numbers or which holdout gates failed, and near-copies of a tested signal are refused. Finish with a short summary of what you learned and what to try next cycle.")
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
                "bond_spreads = per-bond spread over the Treasury curve and cheap/rich vs sector median (iShares daily); "
                "issuers = largest issuers held, with equity ticker, SEC CIK, industry and index weights (query IG or HY); "
                "issuer = one issuer's funds, 8-K filings, news and CDS trading (query = ticker, CUSIP or name).",
                obj({"section": {"type": "string", "enum": ["cds", "flows", "positioning", "bonds", "etf_flows", "etf_activity",
                                                            "bond_spreads", "issuers", "issuer"]},
                     "fund": {"type": "string", "description": "optional fund ticker. IG: USIG, LQD, IGIB, IGSB, VCIT, PIGIX, VFIDX. "
                              "HY: USHY, HYG, JNK, SJNK, SHYG, VWEHX, PHIYX, PRHYX, AHITX, OHYFX, FAGIX, SPHIX, LHYAX, MWHYX"},
                     "query": {"type": "string", "description": "issuers: IG or HY; issuer: ticker, CUSIP or name"}}),
                lambda section, fund=None, query=None: credit_intel(store, section, fund, query))


# ----------------------------------------------------------------------------- briefing agent
def theme_pressure(store, days):
    """Live-only: typed news events by theme and credit direction. NOT backtestable (news history ~days)."""
    rows = store.q("SELECT e.dst theme, n.props FROM edges e JOIN nodes n ON n.id=e.src "
                   "WHERE e.rel='about' AND e.valid_time >= date('now', ?)", (f"-{int(days)} day",))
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
FINRA_HEADLINE = {"FINRA_SNT_IG_NETCUSTBUY", "FINRA_SNT_HY_NETCUSTBUY", "FINRA_BRD_IG_ADVMINUSDEC",
                  "FINRA_BRD_IG_TOTALVOLUME", "FINRA_B144_IG_TOTALVOLUME"}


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


def briefing_agent(store, frame, run_id):
    brief = {}

    def write_brief(markdown):
        brief["md"] = markdown
        store.x("UPDATE runs SET summary=? WHERE id=?", (markdown, run_id))
        return {"saved": True}

    tools = [
        credit_tool(store),
        Tool("live_signals", "Current readings of approved and pending-approval hypotheses, each with a trade idea.", obj({}),
             lambda: live_signals(store, frame)),
        Tool("market_snapshot", "Latest level, 20d change and 1y z-score of every market, CDS, flow and macro series.", obj({}),
             lambda: market_snapshot(frame)),
        Tool("theme_pressure", "Typed-event counts by theme and credit direction over the last N days (live-only, "
             "not backtested).", obj({"days": {"type": "integer"}}), lambda days: theme_pressure(store, days)),
        Tool("recent_research", "This cycle's trials and verdicts.", obj({}),
             lambda: store.q("SELECT id, family, status, critique FROM trials WHERE run_id=? AND kind='submitted'", (run_id,))),
        Tool("write_brief", "Save the final signal brief (markdown).", obj({"markdown": {"type": "string"}}), write_brief),
    ]
    system = ("You are the Briefing agent. Write a concise IG and HY credit brief for fixed-income PMs: market "
              "state (spreads vs Treasuries, CDX, equity-credit correlation, macro), single-name CDS activity, fund "
              "flows and cash vs redemptions, active positioning vs benchmark (IG funds vs USIG, HY funds "
              "vs USHY), the largest issuers and any with notable 8-K filings, news or CDS trading (credit_intel issuer), notable bond moves, live signals with "
              "their trade ideas, walk-forward and holdout evidence and approval status, typed events by theme, research "
              "outcomes, and caveats. Trade ideas come only from live_signals: label pending_approval ones NOT yet "
              "approved by a human, and say they are research ideas, not orders. Label news theme pressure and "
              "credit_intel as live context, not backtested. Call write_brief once.")
    return Agent("briefer", system, tools, effort="medium", max_turns=8, token_budget=150_000)


# ----------------------------------------------------------------------------- orchestrator
def run_cycle(store, llm, run_id=None, submissions=3, docs=60, ingest=True, offline=False):
    run_id = run_id or uuid.uuid4().hex[:10]
    store.x("INSERT OR REPLACE INTO runs(id,kind,status,started) VALUES(?,?,?,?)", (run_id, "cycle", "running", now()))
    try:
        if ingest:
            store.audit(run_id, "orchestrator", "ingest", ingest_all(store, offline=offline))
        frame = R.Frame(store)
        k = knowledge_agent(store, run_id, docs)
        run_agent(store, llm, k, f"Process up to {docs} unprocessed news documents into typed events.", run_id)
        r = researcher_agent(store, llm, frame, run_id, submissions)
        run_agent(store, llm, r, f"Run one research cycle. You have {submissions} submissions. Today is {now()[:10]}.", run_id)
        b = briefing_agent(store, frame, run_id)
        run_agent(store, llm, b, "Write today's fixed-income signal brief.", run_id)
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
