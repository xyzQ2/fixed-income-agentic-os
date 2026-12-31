"""Offline tests: data snapshots + scripted (replay) LLM. Run: python -m pytest -q"""
import json
import math
import sqlite3

import httpx
import pandas as pd
import pytest

from agentos import data as D, research as R
from agentos import agents as A
from agentos.agents import agency_report, knowledge_agent, researcher_agent, theme_pressure
from agentos.data import ingest_all
from agentos.kernel import Agent, Tool, obj, run_agent
from agentos.llm import LLM
from agentos.store import Store

GOOD = {"target": "T10Y2Y", "horizon": 60, "feature": "T10Y2Y", "transform": "level_z", "window": 250,
        "direction": -1, "regime": None}
BAD = {"target": "BAA10Y", "horizon": 20, "feature": "VIXCLS", "transform": "change_z", "window": 20,
       "direction": -1, "regime": None}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    if not (D.SNAP / "fred_DGS2.csv").exists():
        pytest.skip("needs the downloaded data: run `python3 -m agentos ingest` first")
    s = Store(str(tmp_path_factory.mktemp("db") / "t.db"))
    ingest_all(s, offline=True)
    return s, R.Frame(s)


def cassette(tmp_path, turns):
    p = tmp_path / "c.jsonl"
    p.write_text("".join(json.dumps({"agent": a, "turn": t}) + "\n" for a, t in turns))
    return LLM("replay", cassette=str(p))


def call(name, inp, i):
    return {"text": "", "tool_calls": [{"id": f"t{i}", "name": name, "input": inp}], "stop": "tool_use"}


def test_validate_rejects_injection():
    with pytest.raises(ValueError):
        R.validate({**GOOD, "feature": "__import__('os')"})
    with pytest.raises(ValueError):
        R.validate({**GOOD, "regime": {"feature": "VIXCLS", "transform": "level_z", "window": 60, "op": "==", "threshold": 1}})


@pytest.mark.parametrize("bad", [{**GOOD, "window": 250.0}, {**GOOD, "direction": True}, {**GOOD, "note": "x"},
                                 {k: v for k, v in GOOD.items() if k != "regime"},
                                 {**GOOD, "regime": {"feature": "VIXCLS", "transform": "level_z", "window": 60, "op": ">", "threshold": 1, "x": 1}},
                                 {**GOOD, "regime": {"feature": "VIXCLS", "transform": "level_z", "window": 60, "op": ">", "threshold": True}}])
def test_validate_blocks_respellings_that_would_change_the_hash(bad):
    with pytest.raises(ValueError):  # each would otherwise be a "new" spec with its own holdout look
        R.validate(bad)


def test_same_signal_catches_vacuous_filter_and_flip(env):
    _, f = env
    vacuous = {**GOOD, "regime": {"feature": "VIXCLS", "transform": "level_z", "window": 250, "op": ">", "threshold": -99}}
    assert R.same_signal(f, vacuous, [GOOD]) == GOOD
    assert R.same_signal(f, {**GOOD, "direction": 1}, [GOOD]) == GOOD
    assert R.same_signal(f, {**GOOD, "target": "DGS10"}, [GOOD]) is None  # other target: a different hypothesis


def test_fred_features_lag_one_business_day(env):
    _, f = env
    x, d = f.w["DGS2"], f.transform("DGS2", "change", 5)
    t = d.dropna().index[-1]
    assert d[t] == pytest.approx((x.shift(1)[t] - x.shift(6)[t]) * 100)


def test_in_sample_never_touches_holdout(env):
    _, f = env
    _, cut = f.split(GOOD)
    st = R.backtest(f, GOOD, "is")
    # last IS sample date + horizon (label end) must be strictly before the OOS cut (embargo)
    assert pd.Timestamp(st["end"]) + pd.tseries.offsets.BDay(GOOD["horizon"]) <= cut
    assert pd.Timestamp(R.backtest(f, GOOD, "oos")["start"]) >= cut


def test_hurdle_rises_with_trials():
    assert R.hurdle(1) < R.hurdle(10) < R.hurdle(100)


def test_kernel_reports_tool_errors_and_ungranted_tools(env, tmp_path):
    s, _ = env
    llm = cassette(tmp_path, [("a", call("boom", {}, 1)), ("a", call("not_granted", {}, 2)),
                              ("a", {"text": "done", "tool_calls": [], "stop": "end_turn"})])
    ag = Agent("a", "sys", [Tool("boom", "x", obj({}), lambda: 1 / 0)])
    assert run_agent(s, llm, ag, "goal", "r0") == "done"
    tools = [json.loads(r["payload"]) for r in s.q("SELECT payload FROM audit WHERE run_id='r0' AND kind='tool'")]
    assert [t["is_error"] for t in tools] == [True, True]
    assert "PermissionError" in tools[1]["output"]
    rep = agency_report(s, "r0")
    assert rep["tool_errors_returned_to_model"] == 2 and rep["tool_errors_then_recovered"] == 0


def test_truncated_tool_call_is_not_executed(env, tmp_path):
    s, _ = env
    ran = []
    llm = cassette(tmp_path, [("a", {**call("act", {}, 1), "stop": "max_tokens"}),
                              ("a", {"text": "done", "tool_calls": [], "stop": "end_turn"})])
    run_agent(s, llm, Agent("a", "sys", [Tool("act", "x", obj({}), lambda: ran.append(1))]), "goal", "r_trunc")
    out = json.loads(s.q("SELECT payload FROM audit WHERE run_id='r_trunc' AND kind='tool'")[0]["payload"])
    assert not ran and out["is_error"] and "Not executed" in out["output"]


def test_audit_is_append_only(env):
    s, _ = env
    s.audit("r_x", "a", "note", {"x": 1})
    for sql in ("UPDATE audit SET payload='{}'", "DELETE FROM audit"):
        with pytest.raises(sqlite3.DatabaseError):
            s.x(sql)


def test_edges_keep_first_known_time(env, monkeypatch):
    s, _ = env
    import agentos.store as st
    monkeypatch.setattr(st, "now", lambda: "2001-01-01T00:00:00")
    s.edge("x:a", "rel", "x:b", confidence=0.5)
    monkeypatch.setattr(st, "now", lambda: "2099-01-01T00:00:00")
    s.edge("x:a", "rel", "x:b", confidence=0.9)
    e = s.q("SELECT * FROM edges WHERE src='x:a'")[0]
    assert e["known_time"] == "2001-01-01T00:00:00" and e["confidence"] == 0.9 and e["valid_time"] is None


def test_unknown_credit_direction_is_stored_as_neutral(env):
    s, _ = env
    s.x("INSERT INTO docs(id,source,title,url,valid_time,known_time) VALUES('news:t1','news','h','https://x',?,?)",
        (st_now := __import__("agentos.store", fromlist=["now"]).now(), st_now))
    tools = {t.name: t.fn for t in knowledge_agent(s, "r_k", 5).tools}
    tools["add_events"]([{"doc_id": "news:t1", "event_type": "other", "issuers": [], "themes": ["inflation"],
                          "credit_direction": "bogus", "confidence": 0.5}], ["news:t1"])
    assert json.loads(s.q("SELECT props FROM nodes WHERE id='event:news:t1'")[0]["props"])["credit_direction"] == "neutral"
    assert theme_pressure(s, 14)["theme:inflation"]["neutral"] >= 1


def test_failed_download_is_reported_as_stale(monkeypatch):
    if not (D.SNAP / "fred_DGS2.csv").exists():
        pytest.skip("needs the downloaded data: run `python3 -m agentos ingest` first")
    def boom(*a, **k):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(D.httpx, "get", boom)
    D.STALE.clear()
    assert D.fetch("https://example.invalid/x", "fred_DGS2.csv")
    assert D.STALE == ["fred_DGS2.csv"]


def test_research_loop_gates_holdout_and_revision(env, tmp_path):
    s, f = env
    llm = cassette(tmp_path, [
        ("researcher", call("trial_history", {"limit": 10}, 1)),
        ("researcher", call("backtest_in_sample", {"spec": BAD}, 2)),
        ("researcher", call("submit_hypothesis", {"spec": BAD, "rationale": "r", "mechanism": "m"}, 3)),
        ("evaluator", call("record_verdict", {"decision": "promote", "critique": "c"}, 4)),
        ("evaluator", {"text": "ok", "tool_calls": [], "stop": "end_turn"}),
        ("researcher", call("submit_hypothesis", {"spec": BAD, "rationale": "again", "mechanism": "m"}, 5)),
        ("researcher", call("submit_hypothesis", {"spec": GOOD, "rationale": "revised", "mechanism": "m"}, 6)),
        ("evaluator", call("record_verdict", {"decision": "reject", "critique": "c2"}, 7)),
        ("evaluator", {"text": "ok", "tool_calls": [], "stop": "end_turn"}),
        ("researcher", {"text": "summary", "tool_calls": [], "stop": "end_turn"}),
    ])
    ag = researcher_agent(s, llm, f, "r1", max_submissions=2, tradable_only=False)
    assert run_agent(s, llm, ag, "go", "r1") == "summary"
    t = {json.loads(r["spec"])["feature"]: r for r in s.q("SELECT * FROM trials WHERE run_id='r1'")}
    # evaluator said promote but the statistical gates failed -> code keeps it rejected
    assert t["VIXCLS"]["status"] == "rejected"
    # explored then submitted spec counted once in the registry
    assert s.q("SELECT count(*) n FROM trials WHERE spec_hash=?", (R.spec_hash(BAD),))[0]["n"] == 1
    outs = [json.loads(r["payload"]) for r in s.q("SELECT payload FROM audit WHERE run_id='r1' AND kind='tool'")]
    subs = [o for o in outs if o["name"] == "submit_hypothesis"]
    assert "already evaluated" in subs[1]["output"]  # holdout used once per spec
    # nothing holdout-derived beyond the promoted / not-promoted bit reaches the researcher
    seen = [o["output"] for o in outs if o["name"] in ("submit_hypothesis", "trial_history")]
    seen += [json.loads(r["payload"])["goal"] for r in s.q("SELECT payload FROM audit WHERE run_id='r1' AND agent='evaluator_is' AND kind='goal'")]
    assert len(seen) == 6 and all("oos" not in x.lower() and "vetoed" not in x for x in seen)
    assert json.loads(subs[0]["output"])["result"] == "not_promoted"
    rep = agency_report(s, "r1")
    assert rep["revisions_after_rejection"] and rep["memory_reads"] == 1 and rep["submissions"] == 3


def test_openai_compatible_adapter_roundtrip():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        if len(seen) == 1:
            return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "f", "arguments": '{"x": 1}'}}]}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})

    http = httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler))
    sess = LLM("openai_compat", model="m", http=http).session("a", "sys", [{"name": "f", "description": "d", "input_schema": obj({"x": {"type": "integer"}})}])
    t = sess.send(user_text="hi")
    assert t.tool_calls == [{"id": "c1", "name": "f", "input": {"x": 1}}]
    assert sess.send(tool_results=[{"id": "c1", "content": "1"}]).text == "ok"
    assert seen[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "1"}


def test_human_gate(env, monkeypatch):
    s, _ = env
    monkeypatch.setenv("AGENTOS_DB", s.db.execute("PRAGMA database_list").fetchone()[2])
    monkeypatch.setenv("AGENTOS_PROVIDER", "replay")  # if the cycle check below ever regresses, no live model call
    import importlib
    from fastapi.testclient import TestClient
    import agentos.api as api
    importlib.reload(api)
    c = TestClient(api.app, base_url="http://localhost")
    assert TestClient(api.app, base_url="http://attacker.example").get("/api/runs").status_code == 400  # DNS rebinding
    tid = s.x("INSERT INTO trials(spec_hash,family,spec,kind,status) VALUES('h','f',?,'submitted','pending_approval')",
              (json.dumps(GOOD),))
    assert c.post(f"/api/trials/{tid}/review", json={"reviewer": "", "decision": "approve"}).status_code == 422
    assert c.post(f"/api/trials/{tid}/review", json={"reviewer": "PM", "decision": "reject"}).status_code == 422  # no note
    # Another web page can send text/plain, form or untyped (Blob) bodies without a CORS preflight: none may write.
    for url, body in ((f"/api/trials/{tid}/review", {"reviewer": "x", "decision": "approve"}), ("/api/cycle", {})):
        for ct in ("text/plain", "application/x-www-form-urlencoded", None):
            r = c.build_request("POST", url, content=json.dumps(body), headers={"Origin": "http://attacker.example"})
            r.headers.pop("Content-Type", None)
            if ct:
                r.headers["Content-Type"] = ct
            assert c.send(r).status_code == 403, (url, ct)
    assert c.post(f"/api/trials/{tid}/review", json={"reviewer": "x", "decision": "approve"},
                  headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert s.q("SELECT status FROM trials WHERE id=?", (tid,))[0]["status"] == "pending_approval"
    assert c.post(f"/api/trials/{tid}/review", json={"reviewer": "PM", "decision": "approve"}).json()["status"] == "approved"
    assert c.post(f"/api/trials/{tid}/review", json={"reviewer": "PM", "decision": "approve"}).status_code == 409
    assert any(x["trial_id"] == tid for x in c.get("/api/signals").json()["signals"])


def test_failed_evaluator_fails_closed_and_keeps_holdout_used(env, tmp_path, monkeypatch):
    s, f = env
    spec = {**GOOD, "target": "DGS10"}

    def boom(*a, **k):
        raise RuntimeError("model API down")
    monkeypatch.setattr(A, "evaluator_verdict", boom)
    llm = cassette(tmp_path, [("researcher", call("submit_hypothesis", {"spec": spec, "rationale": "r", "mechanism": "m"}, 1)),
                              ("researcher", call("submit_hypothesis", {"spec": spec, "rationale": "r", "mechanism": "m"}, 2)),
                              ("researcher", {"text": "end", "tool_calls": [], "stop": "end_turn"})])
    run_agent(s, llm, researcher_agent(s, llm, f, "r_fail", 3), "go", "r_fail")
    row = s.q("SELECT * FROM trials WHERE spec_hash=?", (R.spec_hash(spec),))[0]
    assert row["kind"] == "submitted" and row["status"] in ("rejected", "vetoed") and row["oos_stats"]
    outs = [json.loads(r["payload"])["output"] for r in s.q("SELECT payload FROM audit WHERE run_id='r_fail' AND kind='tool'")]
    assert "already evaluated" in outs[1]


def test_openai_compat_length_and_bad_arguments():
    def handler(req):
        return httpx.Response(200, json={"choices": [{"finish_reason": "length", "message": {
            "role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "f", "arguments": '{"x": 1'}}]}}]})
    http = httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler))
    t = LLM("openai_compat", model="m", http=http).session("a", "sys", []).send(user_text="hi")
    assert t.stop == "max_tokens" and "__invalid_arguments__" in t.tool_calls[0]["input"]


def test_reevaluation_keeps_history_uses_original_hurdle_and_fails_closed(env, tmp_path, monkeypatch):
    # Mechanics-only test: stub backtest metrics so calendar drift never breaks re-evaluation gate assertions;
    # hurdle(n_trials) and real signal redundancy(frame, spec, earlier) still execute un-mocked.
    _orig_bt = R.backtest
    def _stub_bt(frame, spec, sample, n_trials=1):
        base = _orig_bt(frame, spec, sample, n_trials=n_trials)
        if sample == "is":
            return {**base, "t": 4.0, "walk_forward": {"folds": 5, "pooled_t": 3.0, "pct_folds_positive": 1.0}}
        return {**base, "n": 40, "ic": 0.35, "t": 2.3, "hac_t": 2.1, "net_sharpe_ann": 0.9,
                "tranched_net_sharpe_ann": 0.8, "mtm_net_sharpe_ann": 0.85, "mtm_hac_t": 2.0}
    monkeypatch.setattr(R, "backtest", _stub_bt)
    s = Store(str(tmp_path / "re.db"))
    src = env[0].q("SELECT sid, date, value FROM series")
    s.x("INSERT INTO series VALUES(?,?,?)", [(r["sid"], r["date"], r["value"]) for r in src], many=True)
    a = {"target": "DGS2", "horizon": 20, "feature": "DGS2", "transform": "change", "window": 60, "direction": 1, "regime": None}
    b = {**a, "target": "T10Y2Y", "direction": -1}  # same input, flipped: one bet with a
    old = {"n_trials": 3, "is": {}, "oos": {"ic": 9.0}, "hurdle_t": 1.0, "gates": {}}
    ins = "INSERT INTO trials(spec_hash,family,spec,kind,oos_stats,rationale,status) VALUES(?,?,?,'submitted',?,'r',?)"
    ta = s.x(ins, ("a", "f", json.dumps(a), json.dumps(old), "pending_approval"))
    tb = s.x(ins, ("b", "f", json.dumps(b), json.dumps(old), "pending_approval"))
    tc = s.x(ins, ("c", "f", json.dumps({**a, "target": "DGS10"}), json.dumps(old), "approved"))  # decided by a person
    promote = [("evaluator", call("record_verdict", {"decision": "promote", "critique": "ok"}, 1)),
               ("evaluator", {"text": "", "tool_calls": [], "stop": "end_turn"})]
    rid = A.reevaluate(s, cassette(tmp_path, promote * 2), "pipeline fix", brief=False)
    row = {t["id"]: t for t in s.q("SELECT * FROM trials")}
    ev_a, ev_b = json.loads(row[ta]["oos_stats"]), json.loads(row[tb]["oos_stats"])
    assert ev_a["hurdle_t"] == R.hurdle(3) and ev_a["reevaluated"]["previous"]["oos"]["ic"] == 9.0
    assert ev_a["gates"]["not_redundant"] and row[ta]["status"] == "pending_approval"  # not compared with itself
    assert not ev_b["gates"]["not_redundant"] and row[tb]["status"] == "rejected"     # duplicate of the earlier a
    assert row[tc]["status"] == "approved" and json.loads(row[tc]["oos_stats"]) == old
    prev = [x["payload"] for x in s.q("SELECT payload FROM audit WHERE run_id=? AND kind='reevaluation'", (rid,))]
    assert len(prev) == 2 and all('"status": "pending_approval"' in p for p in prev)
    assert s.q("SELECT status FROM runs WHERE id=?", (rid,))[0]["status"] == "done"

    def boom(*args, **kw):
        raise RuntimeError("model API down")
    monkeypatch.setattr(A, "evaluator_verdict", boom)
    A.reevaluate(s, cassette(tmp_path, []), "again", brief=False)
    assert s.q("SELECT status FROM trials WHERE id=?", (ta,))[0]["status"] == "vetoed"  # no verdict, no promotion


# ----------------------------------------------------------------------------- IG credit layer
from agentos import credit as C


def test_entity_key_matches_name_variants_and_keeps_isins():
    assert C.entity_key("ORACLE CORPORATION") == C.entity_key("Oracle Corp.") == "ORACLE"
    assert C.entity_key("US617446HD43", "US617446HD43") == "US617446HD43"
    assert C.entity_key(None, "9F9652") == "9F9652"


def test_dtcc_parsers_pick_on_the_run_index_and_net_single_names():
    cftc = pd.DataFrame({"Action type": ["NEWT", "NEWT", "NEWT", "NEWT", "TERM"],
                         "UPI FISN": ["NA/CDS Corp Idx", "NA/CDS Corp Idx", "NA/CDS Corp Idx", "NA/CDS Idx Swt", "NA/CDS Corp Idx"],
                         "UPI Underlier Name": ["CDX.NA.IG", "CDX.NA.IG", "CDX.NA.IG", "CDX.NA.IG", "CDX.NA.IG"],
                         "Expiration Date": ["2031-12-20", "2031-12-20", "2036-12-20", "2031-12-20", "2031-12-20"],
                         "Spread-Leg 1": ["0.0059", "0.0061", "0.0098", "0.0012", "0.0070"],
                         "Notional amount-Leg 1": ["10,000,000", "50,000,000+", "5,000,000", "1,000,000", "9,000,000"],
                         "Notional currency-Leg 1": ["USD"] * 5})
    cftc = pd.concat([cftc, cftc.iloc[[0]].assign(**{"Spread-Leg 1": "0.0060"})])  # three on-the-run prints needed
    (row,) = C._parse_cftc(cftc, "2026-12-09")
    assert row[1] == "IG" and row[2] == "2031-12-20" and abs(row[3] - 60.0) < 1e-6 and row[4] == 75.0  # swaption, TERM excluded
    sec = pd.DataFrame({"Action type": ["NEWT", "TERM", "NEWT"], "UPI FISN": ["NA/CDS Corp SN Sr"] * 3,
                        "Underlying Asset Name": ["ORACLE CORPORATION", "Oracle Corp.", "Whirlpool Corporation"],
                        "Underlier ID-Leg 1": ["x", "y", "z"], "Notional amount-Leg 1": ["5,000,000+", "2,000,000", "3,000,000"],
                        "Notional currency-Leg 1": ["USD", "USD", "USD"]})
    got = {r[1]: r for r in C._parse_sec(sec, "2026-12-09")}
    assert got["ORACLE"][2:] == (5.0, 2.0, 2) and got["WHIRLPOOL"][2] == 3.0


def test_parse_nport_reads_holdings_cash_and_flows():
    xml = b"""<edgarSubmission xmlns="http://www.sec.gov/edgar/nport"><formData>
      <genInfo><seriesName>F</seriesName><seriesId>S1</seriesId><repPdDate>2026-08-31</repPdDate></genInfo>
      <fundInfo><netAssets>1000</netAssets><cshNotRptdInCorD>5</cshNotRptdInCorD>
        <returnInfo><mon1Flow redemption="10" reinvestment="0" sales="30"/></returnInfo></fundInfo>
      <invstOrSecs>
        <invstOrSec><name>AFLAC</name><lei>L1</lei><title>Aflac 3.6 2030</title><cusip>001055BJ0</cusip>
          <identifiers><isin value="US001055BJ00"/></identifiers><balance>100</balance><units>PA</units>
          <valUSD>95</valUSD><pctVal>9.5</pctVal><assetCat>DBT</assetCat><issuerCat>CORP</issuerCat>
          <debtSec><maturityDt>2030-04-01</maturityDt><annualizedRt>3.6</annualizedRt></debtSec></invstOrSec>
        <invstOrSec><name>BlackRock Cash</name><cusip>066922519</cusip><balance>20</balance><units>NS</units>
          <valUSD>20</valUSD><pctVal>2</pctVal><assetCat>STIV</assetCat></invstOrSec>
        <invstOrSec><name>SL collateral</name><cusip>066922477</cusip><balance>500</balance><units>NS</units>
          <valUSD>500</valUSD><pctVal>50</pctVal><assetCat>STIV</assetCat>
          <securityLending><cashCollateralCondition cashCollateralVal="500" isCashCollateral="Y"/></securityLending></invstOrSec>
      </invstOrSecs></formData></edgarSubmission>"""
    p = C.parse_nport(xml)
    assert p["period"] == "2026-08-31" and p["cash_usd"] == 25  # securities-lending collateral is not cash and p["flows"]["mon1"]["sales"] == 30
    h = p["holdings"][0]
    assert h["isin"] == "US001055BJ00" and h["par"] == 100 and h["issuer_cat"] == "CORP" and h["coupon"] == 3.6 and p["holdings"][1]["par"] is None


def test_walk_forward_stays_inside_in_sample(env):
    _, f = env
    start, cut = f.split(GOOD)
    wf = R.backtest(f, GOOD, "is")["walk_forward"]
    assert wf["folds"] == R.WF_FOLDS and all(pd.Timestamp(x["test_start"]) < cut for x in wf["by_fold"])
    assert "walk_forward_holds" in R.evaluate(f, GOOD, 1, [])["gates"]


def test_trade_idea_maps_direction_and_abstains_near_zero():
    assert "buy protection" in A.trade_idea({"target": "CDX_IG_5Y", "horizon": 5}, 0.3, 1.2)
    assert "flattener" in A.trade_idea({"target": "T10Y2Y", "horizon": 20}, -2.0, 1.0)  # sign of signal, as backtested
    assert "no trade" in A.trade_idea({"target": "DGS10", "horizon": 20}, 5.0, 0.1)


def test_etf_parsers_and_flow_math(tmp_path):
    from agentos import etf as E
    ish = (b'iShares X\nFund Holdings as of,"Dec 10, 2026"\nInception Date,"Jul 22, 2002"\nShares Outstanding,"1,000.00"\n'
           b'Stock,"-"\n\nName,Sector,Asset Class,Market Value,Weight (%),Notional Value,Par Value,CUSIP,ISIN,SEDOL,Price,Location,'
           b'Exchange,Currency,Duration,YTM (%),FX Rate,Maturity,Coupon (%)\n'
           b'"ACME CORP","Banking","Fixed Income","95,000.00","95.0","95,000.00","100,000.00","000000AA1","US000000AA11","-",'
           b'"95.00","United States","-","USD","5.00","5.50","1.00","Jan 01, 2031","4.00"\n\n"The content is for information only."\n')
    asof, shares, hold = E.parse_ishares(ish)
    assert asof == "2026-12-10" and shares == 1000 and len(hold) == 1 and hold[0]["par"] == 100000 and hold[0]["ytm"] == 5.5
    s = Store(str(tmp_path / "e.db")); s.db.executescript(E.SCHEMA)
    s.x("INSERT INTO etf_fund VALUES(?,?,?,?,?,?)", [("F", "2026-12-09", "spdr", 100, 10.0, 1000), ("F", "2026-12-10", "spdr", 150, 10.0, 1500)], many=True)
    assert E.flows(s, ["F"])["F"].iloc[-1] == 50 * 10.0 / 1e6  # change in shares x NAV, USD mm


def test_finra_series_tags_ig_hy_and_derives_net_customer_buying():
    d = "2026-12-11"
    rows = [{"tradeReportDate": d, "tradeType": t, "productCategory": p, "totalVolume": v, "totalTrades": 1}
            for t, p, v in [("investment grade", "customer buy", 100.0), ("investment grade", "customer sell", 70.0),
                            ("church bonds", "customer buy", 5.0)]]
    out = C.finra_series("SNT", "corporateMarketSentiment", rows)
    assert out["FINRA_SNT_IG_NETCUSTBUY"][1].loc[d] == 30.0
    assert not any("CHURCH" in k for k in out) and "FINRA_SNT_IG_CBUY_TOTALVOLUME" in out
    brd = C.finra_series("BRD", "corporateMarketBreadth",
                         [{"tradeReportDate": d, "productCategory": "investment grade", "advances": 9, "declines": 4}])
    assert brd["FINRA_BRD_IG_ADVMINUSDEC"][1].loc[d] == 5


def test_hy_funds_use_the_hy_benchmark_proxy():
    assert C.bench("PHIYX") == "USHY" and C.bench("HYG") == "USHY" and C.bench("PIGIX") == "USIG"
    assert len({v[0] for v in C.FUNDS.values()}) == len(C.FUNDS)  # no fund series twice


def test_issuer_linking_and_news_tagging(tmp_path, monkeypatch):
    from agentos import etf as E, refdata as F
    s = Store(str(tmp_path / "r.db"))
    s.db.executescript(C.SCHEMA + E.SCHEMA)
    rows = [("USHY", "2026-12-11", "345370AB1", None, "FORD MOTOR CO 144A", "Consumer Cyclical", "Fixed Income", 1e6, 2e6, 0.5,
             None, None, None, None, None),
            ("USIG", "2026-12-11", "00206RAA1", None, "AT&T INC", "Communications", "Fixed Income", 1e6, 1e6, 0.4,
             None, None, None, None, None)]
    s.x("INSERT INTO etf_hold(fund,asof,cusip,isin,issuer,sector,asset_class,par,value,weight,price,ytm,duration,maturity,coupon) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows, many=True)
    monkeypatch.setattr(F, "sec_tickers", lambda offline=False: {"F": (37996, "FORD MOTOR CO"), "T": (732717, "AT&T INC.")})
    assert F.figi_root({"data": [{"ticker": "F 6.1 08/19/32", "name": "FORD MOTOR CO"}]}) == ("F", "FORD MOTOR CO")
    assert F.figi_root({"warning": "No identifier found."}) == (None, None)
    F.link(s, offline=True)
    s.x("UPDATE issuer_ref SET figi_ticker='F', mapped='x' WHERE cusip6='345370'")
    F.link(s, offline=True)
    ford = s.q("SELECT * FROM issuer_ref WHERE cusip6='345370'")[0]
    assert (ford["cls"], ford["cik"], ford["name"]) == ("HY", 37996, "FORD MOTOR CO")
    s.x("INSERT INTO docs VALUES('news:1','news',NULL,'Ford Motor recalls trucks','u',NULL,'2026-12-12','2026-12-12',0)")
    s.x("INSERT INTO docs VALUES('news:2','news',NULL,'Ford family buys a boat','u',NULL,'2026-12-12','2026-12-12',0)")
    assert F.tag_news(s) == 1
    assert s.q("SELECT issuer FROM docs WHERE id='news:1'")[0]["issuer"] == "issuer:37996"
    assert F.issuer_profile(s, "F")["held_by"][0]["fund"] == "USHY"


# ----------------------------------------------------------------------------- Phase 1 data layer tests
def test_ishares_ytw_call_risk_144a_and_bond_spread_history(tmp_path):
    from agentos import etf as E, rates as RT
    csv_raw = (
        b'iShares HY\nFund Holdings as of,"Dec 17, 2026"\nInception Date,"Apr 04, 2007"\nShares Outstanding,"100,000.00"\n\n'
        b'Name,Sector,Asset Class,Market Value,Weight (%),Notional Value,Par Value,CUSIP,ISIN,SEDOL,Price,Location,'
        b'Exchange,Currency,Duration,YTM (%),FX Rate,Maturity,Coupon (%),Mod. Duration,Yield to Call (%),'
        b'Yield to Worst (%),Real Duration,Real YTM (%),Market Currency,Accrual Date,Effective Date\n'
        b'"CALLABLE CO 144A","Energy","Fixed Income","105,000.00","50.0","105,000.00","100,000.00","111111AA1","US111111AA11","-",'
        b'"105.00","United States","-","USD","2.00","9.00","1.00","Apr 15, 2032","9.50","3.50","7.80","8.20","2.00","8.20","USD","Dec 01, 2026","Dec 05, 2026"\n'
        b'"NONCALL CO","Energy","Fixed Income","95,000.00","50.0","95,000.00","100,000.00","222222BB2","US222222BB22","-",'
        b'"95.00","Canada","-","USD","5.00","7.50","1.00","Jun 01, 2031","6.50","5.10","-","7.50","5.00","7.50","USD","Jan 15, 2024","Jan 15, 2024"\n'
        b'"IMMINENT CALL CORP","Communications","Fixed Income","10,000.00","5.0","10,000.00","10,000.00","333333CC3","US333333CC33","-",'
        b'"106.00","United States","-","USD","0.03","8.34","1.00","Nov 30, 2029","10.75","2.52","-","-5.00","0.03","-5.00","USD","Nov 12, 2024","Nov 12, 2024"\n'
    )
    asof, shares, hold = E.parse_ishares(csv_raw)
    assert asof == "2026-12-17" and shares == 100000.0 and len(hold) == 3
    assert hold[0]["ytw"] == 8.20 and hold[0]["ytc"] == 7.80 and hold[0]["mod_duration"] == 3.50
    assert hold[0]["effective_date"] == "2026-12-05" and hold[0]["is_144a"] == 1 and hold[1]["is_144a"] == 0

    s = Store(str(tmp_path / "etf_ytw.db"))
    E.ensure_schema(s)
    s.db.executescript(RT.SCHEMA)
    E._store_hold(s, "HYG", asof, hold)
    s.x("INSERT INTO ust_curve_daily VALUES(?,?,?)", [("2026-12-17", 2.0, 4.20), ("2026-12-17", 5.0, 4.50)], many=True)
    sp = E.bond_spreads(s, "HYG")
    assert sp["yield_basis"] == "YTW (fallback YTM)"
    assert sp["bonds"] == 2  # duration=0.03 imminent call excluded
    assert sp["call_risk_bonds"] == 1
    by_c = {r["cusip"]: r for r in sp["cheapest_vs_sector"]}
    # YTW 8.20 - UST 2Y 4.20 = 400 bp (NOT YTM 9.00 - 4.20 = 480 bp)
    assert by_c["111111AA1"]["spread_bp"] == pytest.approx(400.0) and by_c["111111AA1"]["call_risk"] == 1
    assert by_c["222222BB2"]["spread_bp"] == pytest.approx(300.0) and by_c["222222BB2"]["call_risk"] == 0
    assert E.record_bond_spreads(s) == 2
    assert len(s.q("SELECT * FROM bond_spread_hist WHERE fund='HYG'")) == 2
    ni = E.new_issues(s, days=30)
    assert ni["new_issues_count"] == 1 and ni["issues"][0]["cusip"] == "111111AA1" and ni["pct_144a"] == 100.0


def test_vaneck_angl_parsers():
    import io, openpyxl
    from agentos import etf as E
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Daily Holdings (%)  12/17/2026"])
    ws.append([])
    ws.append(["Number", "Holding Name", "Maturity", "Identifier (FIGI)", "Coupon", "Asset Class",
               "Par Value/ Contracts", "Market Value", "Notional Value", "% of Net Assets", "Country", "Currency"])
    ws.append([1, "Nissan Motor Co Ltd 144A", "09/17/2030", "BBG00X7YT6N5", "4.810", "Bond",
               "100,000,000", "$90,000,000.00", " -- ", "3.92%", "Japan", "USD"])
    buf = io.BytesIO()
    wb.save(buf)
    asof, hold = E.parse_vaneck_holdings(buf.getvalue())
    assert asof == "2026-12-17" and len(hold) == 1 and hold[0]["price"] == pytest.approx(90.0) and hold[0]["is_144a"] == 1

    wb2 = openpyxl.Workbook()
    ws2 = wb2.active
    ws2.append(["VanEck ANGL"])
    ws2.append(["Date", "NAV", "Change", "% Change", "Last Trade", "Volume", "Premium/Discount", "% Premium/Discount"])
    ws2.append(["12/18/2026", "26.8939", "0.07", "0.28", "26.89", "1,367,029", "0.00", "-0.01"])
    buf2 = io.BytesIO()
    wb2.save(buf2)
    hist = E.parse_vaneck_hist(buf2.getvalue())
    assert hist == [("2026-12-18", 26.8939, 26.89, -0.01)]


def test_rates_parsers_treasury_nyfed_and_dtcc_sofr():
    from agentos import rates as RT
    csv_raw = b'Date,"1 Mo","2 Yr","10 Yr","30 Yr"\n12/18/2026,4.31,4.81,4.98,5.37\n'
    rows = RT.parse_treasury_csv(csv_raw)
    assert ("2026-12-18", 2.0, "DGS2", 4.81) in rows and ("2026-12-18", 10.0, "DGS10", 4.98) in rows

    sofr_raw = json.dumps({"refRates": [{
        "effectiveDate": "2026-12-17", "percentRate": 4.17, "volumeInBillions": 3257,
        "percentPercentile1": 4.13, "percentPercentile99": 4.24,
    }]}).encode()
    parsed = RT.parse_nyfed_rates(sofr_raw, "SOFR")
    assert parsed["SOFR"].loc["2026-12-17"] == pytest.approx(4.17)
    assert parsed["SOFR_DISPERSION"].loc["2026-12-17"] == pytest.approx(11.0)

    pd_raw = json.dumps({"pd": {"timeseries": [{"asofdate": "2026-12-10", "value": "2500"}]}}).encode()
    assert RT.parse_nyfed_pd(pd_raw).loc["2026-12-10"] == 2500.0

    dtcc = pd.DataFrame({
        "Action type": ["NEWT"] * 5,
        "Notional currency-Leg 1": ["USD"] * 5,
        "UPI FISN": ["NA/Swap OIS USD"] * 5,
        "UPI Underlier Name": ["USD-SOFR-COMPOUND"] * 5,
        "Effective Date": ["2026-12-22", "2026-12-22", "2026-12-22", "2026-12-22", "2028-12-22"],  # last is forward-start
        "Expiration Date": ["2036-12-22", "2036-12-22", "2036-12-22", "2036-12-22", "2038-12-22"],
        "Fixed rate-Leg 1": ["0.0448", "0.0450", "0.0452", None, "0.0600"],
        "Fixed rate-Leg 2": [None, None, None, "0.0450", None],
        "Notional amount-Leg 1": ["50,000,000", "25,000,000+", "25,000,000", "10,000,000", "90,000,000"],
    })
    sw = RT.parse_dtcc_rates(dtcc, "2026-12-18")
    assert len(sw) == 1 and sw[0][1] == "10Y" and sw[0][2] == pytest.approx(4.50) and sw[0][4] == 4


def test_finra_new_datasets_144a_capped_tsy_sec():
    d = "2026-12-11"
    s144 = C.finra_series("S144", "corporate144AMarketSentiment", [
        {"tradeReportDate": d, "tradeType": "high yield", "productCategory": "customer buy", "totalVolume": 200.0},
        {"tradeReportDate": d, "tradeType": "high yield", "productCategory": "customer sell", "totalVolume": 140.0},
    ])
    assert s144["FINRA_S144_HY_NETCUSTBUY"][1].loc[d] == pytest.approx(60.0)

    cap = C.finra_series("CAP", "corporatesAndAgenciesCappedVolume", [
        {"tradeReportDate": d, "gradeCode": "HY", "144AFlag": "Y", "totalVolumeQuantity": 5e9,
         "parGreaterThan25MillionQuantity": 1e9, "totalTradeCount": 120},
    ])
    assert cap["FINRA_CAP_HY_144A_TOTALVOL"][1].loc[d] == pytest.approx(5.0)
    assert cap["FINRA_CAP_HY_144A_BLOCK25M"][1].loc[d] == pytest.approx(1.0)

    tsy = C.finra_series("TSY", "treasuryDailyAggregates", [
        {"tradeDate": d, "productCategory": "Nominal Coupons", "dealerCustomerVolume": 60.0, "atsInterdealerVolume": 40.0},
        {"tradeDate": d, "productCategory": "Nominal Coupons", "dealerCustomerVolume": 20.0, "atsInterdealerVolume": 80.0},
    ])
    assert tsy["FINRA_TSY_NOM_D2CVOL"][1].loc[d] == pytest.approx(80.0)
    assert tsy["FINRA_TSY_NOM_D2CSHARE"][1].loc[d] == pytest.approx(0.4)

    sec = C.finra_series("SEC", "securitizedProductsCappedVolume", [
        {"tradeReportDate": d, "productType": "ABS", "averageTransactionCount": 4200},
    ])
    assert sec["FINRA_SEC_ABS_AVGTRADES"][1].loc[d] == pytest.approx(4200.0)


def test_every_feature_has_family_and_every_target_has_trade():
    missing_fam = [f for f in R.FEATURES if f not in R.FAMILY]
    missing_trade = [t for t in R.TARGETS if t not in A.TRADES]
    assert not missing_fam, f"missing FAMILY entries: {missing_fam}"
    assert not missing_trade, f"missing TRADES entries: {missing_trade}"


def test_schedule_plist_generation():
    import plistlib
    from agentos import schedule as S
    pl = plistlib.loads(S.plist_bytes(9, 0, cadence="sunday", mode="cycle"))
    assert pl["Label"] == S.LABEL and pl["StartCalendarInterval"] == [{"Weekday": 0, "Hour": 9, "Minute": 0}]
    assert "--pod" in pl["ProgramArguments"]
    pl_wd = plistlib.loads(S.plist_bytes(18, 30, cadence="weekdays", mode="ingest"))
    assert len(pl_wd["StartCalendarInterval"]) == 5 and "ingest" in pl_wd["ProgramArguments"]


# ----------------------------------------------------------------------------- Phase 2 ratings, fundamentals & social tests
def test_etf_ratings_fallen_angel_detection_and_nrsro_parser(tmp_path):
    from agentos import etf as E, ratings as RT
    s = Store(str(tmp_path / "rt.db"))
    E.ensure_schema(s)
    # Day 1: ACME is in LQDB (IG BBB), OTHER is in HYBB; Day 2: ACME downgraded into HYBB + FALN (Fallen Angel!)
    rows = [
        ("LQDB", "2026-12-16", "123456AA1", None, "ACME INC", "Industrials", "Fixed Income", 1e6, 1e6, 0.5),
        ("HYBB", "2026-12-16", "888888DD4", None, "OTHER BB", "Energy", "Fixed Income", 1e6, 1e6, 0.5),
        ("QLTA", "2026-12-16", "999999BB2", None, "PRIME CO", "Banking", "Fixed Income", 1e6, 1e6, 0.5),
        ("LQDB", "2026-12-17", "777777EE5", None, "STILL BBB", "Utilities", "Fixed Income", 1e6, 1e6, 0.5),
        ("HYBB", "2026-12-17", "123456AA1", None, "ACME INC", "Industrials", "Fixed Income", 1e6, 1e6, 0.5),
        ("FALN", "2026-12-17", "123456AA1", None, "ACME INC", "Industrials", "Fixed Income", 1e6, 1e6, 0.5),
        ("CLOA", "2026-12-17", "555555CC3", None, "CLO AAA TRANCHE", "Securitized", "Fixed Income", 1e6, 1e6, 0.5),
    ]
    s.x("INSERT INTO etf_hold(fund,asof,cusip,isin,issuer,sector,asset_class,par,value,weight) VALUES(?,?,?,?,?,?,?,?,?,?)",
        rows, many=True)
    res = RT.ingest_ratings(s)
    assert res["etf_tiers"]["dates"] == 2 and res["transitions"]["transitions"] == 1
    tr = s.q("SELECT * FROM rating_transition")[0]
    assert tr["cusip"] == "123456AA1" and tr["prev_tier"] == "IG_BBB" and tr["new_tier"] == "HY_BB" and tr["kind"] == "fallen_angel"
    summ = RT.rating_summary(s)
    tiers = {r["tier"]: r["bonds"] for r in summ["tier_distribution"]}
    assert tiers["HY_BB"] == 1 and tiers["CLO_AAA"] == 1 and summ["top_fallen_angels"][0]["cusip"] == "123456AA1"

    # SEC Rule 17g-7(b) NRSRO ROCR XML parser with statutory lag enforcement
    xml = b"""<ROCR xmlns="http://www.sec.gov/edgar/rocr"><RAN>S&amp;P</RAN>
      <ISD><CUSIP>123456AA1</CUSIP><LEI>LEI123</LEI><OBLIGOR>ACME INC</OBLIGOR>
        <INRD><R>BBB-</R><RAD>2022-01-10</RAD><RAC>AF</RAC><IP>true</IP></INRD>
        <INRD><R>BB+</R><RAD>2023-06-15</RAD><RAC>DG</RAC><IP>true</IP></INRD>
        <INRD><R>Ba2</R><RAD>2024-01-01</RAD><RAC>DG</RAC><IP>false</IP></INRD>
      </ISD></ROCR>"""
    nrsro_rows = RT.parse_nrsro_xml(xml)
    assert len(nrsro_rows) == 3
    assert nrsro_rows[0][5] == 10 and nrsro_rows[1][5] == 11  # BBB- = 10 (IG), BB+ = 11 (HY)
    assert nrsro_rows[1][8] == "2024-06-14"  # +365d issuer-paid statutory lag
    assert nrsro_rows[2][8] == "2025-12-31"  # +730d unsolicited statutory lag


def test_xbrl_fundamentals_strict_pit_and_ratios(tmp_path):
    from agentos import fundamentals as FN
    sample = {
        "cik": 37996,
        "entityName": "TEST CORP",
        "facts": {"us-gaap": {
            "LongTermDebtNoncurrent": {"units": {"USD": [
                {"end": "2025-12-31", "filed": "2026-02-10", "form": "10-K", "val": 800e6},
                {"end": "2026-03-31", "filed": "2026-05-05", "form": "10-Q", "val": 900e6},
            ]}},
            "LongTermDebtCurrent": {"units": {"USD": [
                {"end": "2025-12-31", "filed": "2026-02-10", "form": "10-K", "val": 200e6},
                {"end": "2026-03-31", "filed": "2026-05-05", "form": "10-Q", "val": 200e6},
            ]}},
            "CashAndCashEquivalentsAtCarryingValue": {"units": {"USD": [
                {"end": "2025-12-31", "filed": "2026-02-10", "form": "10-K", "val": 200e6},
                {"end": "2026-03-31", "filed": "2026-05-05", "form": "10-Q", "val": 100e6},
            ]}},
            "OperatingIncomeLoss": {"units": {"USD": [
                {"start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-10", "form": "10-K", "val": 160e6},
            ]}},
            "DepreciationDepletionAndAmortization": {"units": {"USD": [
                {"start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-10", "form": "10-K", "val": 40e6},
            ]}},
            "InterestExpense": {"units": {"USD": [
                {"start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-10", "form": "10-K", "val": 50e6},
            ]}},
        }},
    }
    rows = FN.parse_companyfacts(json.dumps(sample).encode(), 37996, ticker="TST")
    s = Store(str(tmp_path / "fn.db"))
    s.db.executescript(FN.SCHEMA)
    s.x("INSERT OR REPLACE INTO issuer_fundamentals VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows, many=True)
    # Before 2026-02-10 filing date -> strictly unavailable (no look-ahead into 2025-12-31!)
    assert FN.fundamentals_as_of(s, 37996, as_of="2026-01-15") is None
    # After 2026-02-10 filing: Net Debt = 1000-200 = 800, EBITDA = 200 -> Net Lev = 4.0x, Int Cov = 4.0x
    pit1 = FN.fundamentals_as_of(s, 37996, as_of="2026-03-01")
    assert pit1["net_leverage"] == pytest.approx(4.0) and pit1["interest_coverage"] == pytest.approx(4.0)
    assert pit1["cash_st_debt"] == pytest.approx(1.0)


def test_social_parsers_and_gemini_adapter(tmp_path):
    from agentos import social as SO
    g_rows = SO.parse_gdelt(json.dumps({"articles": [
        {"url": "https://ex.com/1", "title": "High yield spreads widen", "seendate": "20261218T140000Z", "domain": "ex.com"}
    ]}).encode())
    assert len(g_rows) == 1 and g_rows[0][1] == "gdelt" and g_rows[0][6] == "2026-12-18T14:00:00"

    f_rows = SO.parse_finnhub(json.dumps([
        {"id": 99, "headline": "Ford issues bonds", "url": "https://fh.com/99", "datetime": 1766000000, "related": "F"}
    ]).encode(), issuer_node="issuer:37996")
    assert len(f_rows) == 1 and f_rows[0][1] == "finnhub" and f_rows[0][2] == "issuer:37996"

    p_rows = SO.parse_polygon(json.dumps({"results": [
        {"id": "p1", "title": "Ford debt upgrade", "article_url": "https://poly.io/1", "tickers": ["F"], "published_utc": "2026-12-18T15:00:00Z"}
    ]}).encode(), ticker_map={"F": 37996})
    assert len(p_rows) == 1 and p_rows[0][2] == "issuer:37996"

    x_rows = SO.parse_x_tweets(json.dumps({
        "data": [{"id": "12345", "text": "HYG spreads tight vs CDX", "author_id": "u1", "created_at": "2026-12-18T16:00:00Z"}],
        "includes": {"users": [{"id": "u1", "username": "creditdesk"}]},
    }).encode())
    assert len(x_rows) == 1 and x_rows[0][1] == "x_social" and "@creditdesk:" in x_rows[0][3]

    # Gemini provider uses OpenAI-compatible chat completions cleanly
    def handler(req):
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "gemini ok"}}]})
    http = httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler))
    t = LLM("gemini", model="gemini-2.5-pro", http=http).session("a", "sys", []).send(user_text="hi")
    assert t.text == "gemini ok"


# ----------------------------------------------------------------------------- Phase 3 & Phase 4 tests
def test_net_of_cost_pnl_dsr_pbo_and_regime_breakdown(env):
    _, f = env
    spec = {"target": "DGS2", "horizon": 20, "feature": "DGS2", "transform": "change", "window": 60,
            "direction": 1, "regime": None}
    ev = R.evaluate(f, spec, n_trials=5, approved_specs=[])
    assert "oos_net_sharpe_positive" in ev["gates"]
    assert ev["is"]["net_sharpe_ann"] is not None and ev["is"]["max_drawdown_bp"] <= 0
    assert ev["is"]["cost_drag_ann_bp"] >= 0 and ev["is"]["dsr"] is not None
    assert 0.0 <= ev["pbo"] <= 1.0
    assert "rising_rates_60d" in ev["is"]["regimes"]
    # DSR falls as trial count rises
    pnl = pd.Series([15.0, -5.0, 20.0, 10.0, -3.0, 18.0, 12.0, -4.0, 22.0, 9.0, 14.0, -2.0] * 3)
    assert R.deflated_sharpe(pnl, 20, n_trials=1) > R.deflated_sharpe(pnl, 20, n_trials=200)


def test_cross_sectional_merton_and_curve_rv(tmp_path):
    from agentos import cross_sectional as CS, etf as E, ratings as RT, refdata as F
    s = Store(str(tmp_path / "cs.db"))
    E.ensure_schema(s)
    s.db.executescript(CS.SCHEMA + RT.SCHEMA + F.SCHEMA)
    # 70 days of declining equity price -> bearish Merton divergence against tight bond spread
    dates = pd.bdate_range("2026-09-01", periods=70)
    prices = [100.0 * (0.994 ** i) for i in range(70)]
    s.x("INSERT INTO equity_price_hist VALUES(?,?,?,?,?)",
        [("STRESS", str(d.date()), p, p, 1e6) for d, p in zip(dates, prices)], many=True)
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,ig_mv,hy_mv) VALUES('111111','STRESS CO','HY','Energy','STRESS',12345,0,5e6)")
    # Curve RV: 6 Energy HY_BB bonds (1 cheap by +150bp, 1 callable excluded)
    spreads = [
        ("2026-12-17", "HYG", "111111AA1", "STRESS CO", "Energy", 98.0, 7.0, 7.0, 3.0, 3.1, 250.0, 0.0, 0, 1, "2024-01-01"),
        ("2026-12-17", "HYG", "222222AA1", "PEER A", "Energy", 97.0, 7.1, 7.1, 3.1, 3.2, 255.0, 5.0, 0, 1, "2024-01-01"),
        ("2026-12-17", "HYG", "333333AA1", "PEER B", "Energy", 97.0, 7.0, 7.0, 2.9, 3.0, 245.0, -5.0, 0, 1, "2024-01-01"),
        ("2026-12-17", "HYG", "444444AA1", "PEER C", "Energy", 97.0, 7.0, 7.0, 3.0, 3.1, 250.0, 0.0, 0, 1, "2024-01-01"),
        ("2026-12-17", "HYG", "555555AA1", "CHEAP CO", "Energy", 90.0, 8.6, 8.6, 3.0, 3.1, 410.0, 160.0, 0, 1, "2024-01-01"),
        ("2026-12-17", "HYG", "666666AA1", "CALLABLE CO", "Energy", 105.0, 9.5, 10.5, 3.0, 3.1, 500.0, 250.0, 1, 1, "2024-01-01"),
    ]
    s.x("INSERT INTO bond_spread_hist VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", spreads, many=True)
    s.x("INSERT INTO bond_rating_tier VALUES(?,?,?,?,?,?,?)",
        [("2026-12-17", r[2], r[2][:6], r[3], "HY_BB", 0, "HYG,HYBB") for r in spreads], many=True)
    m = CS.merton_signals(s)
    assert m["issuers_scored"] == 1 and len(m["bearish_merton_warnings"]) == 1
    rv = CS.curve_rv_screen(s, "HYG", tc_bp=45.0)
    assert rv["bonds_screened"] == 5  # call_risk=1 excluded
    assert rv["cheapest_net_of_cost"][0]["cusip"] == "555555AA1"
    assert rv["cheapest_net_of_cost"][0]["net_edge_bp"] == pytest.approx(115.0)


def test_phase4_value_trap_memo_audit_chain_pg_ddl_and_rbac(env, tmp_path, monkeypatch):
    from agentos import fundamentals as FN, refdata as F, storage_pg as PG
    s = Store(str(tmp_path / "p4.db"))
    s.db.executescript(C.SCHEMA + FN.SCHEMA + F.SCHEMA)
    from agentos import etf as E
    E.ensure_schema(s)
    # Copy series from env so R.Frame works
    s.x("INSERT INTO series VALUES(?,?,?)", [(r["sid"], r["date"], r["value"]) for r in env[0].q("SELECT sid, date, value FROM series")], many=True)
    # Issuer with high leverage + LME news -> HIGH value-trap risk
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,sec_name,ig_mv,hy_mv) VALUES('777777','TRAP CO','HY','Tech','TRAP',99901,'TRAP CORP',0,1e6)")
    s.x("INSERT INTO issuer_fundamentals VALUES(99901,'TRAP','TRAP CORP','2026-09-30','2026-11-01',5e9,1e9,2e8,4.8e9,6e8,4e8,-1e8,8.0,1.5,0.2,-0.02)")
    s.x("INSERT INTO docs VALUES('finnhub:1','finnhub','issuer:99901','TRAP Corp weighs distressed exchange and uptiering LME','https://x','TRAP','2026-12-18','2026-12-18',0)")
    vt = A.value_trap_audit(s, "TRAP")
    assert vt["value_trap_risk"] == "HIGH" and any("high_net_leverage" in x for x in vt["flags"]) and vt["catalyst_keyword_hits"]

    # Build a Trade Memo & verify SHA-256 audit hash chain
    f = R.Frame(s)
    ev = R.evaluate(f, GOOD, n_trials=3, approved_specs=[])
    tid = s.x("INSERT INTO trials(spec_hash,family,spec,kind,is_stats,oos_stats,status) VALUES('h1','f',?,'submitted',?,?,'pending_approval')",
              (json.dumps(GOOD), json.dumps(ev["is"]), json.dumps(ev)))
    memo = A.build_trade_memo(s, f, tid, catalyst_query="TRAP")
    assert memo["status"] == "pending_approval" and memo["proof_card"]["out_of_sample"]["net_sharpe_ann"] is not None
    s.audit("r1", "briefer", "memo", {"memo_id": memo["memo_id"]})
    assert s.verify_audit_chain()["valid"] is True and s.verify_audit_chain()["checked"] >= 1

    # Postgres/TimescaleDB/pgvector DDL generation
    ddl = PG.full_pg_ddl(enable_timescale=True, enable_pgvector=True)
    assert any("create_hypertable" in x for x in ddl) and any("vector(768)" in x for x in ddl) and any("WORM" in x for x in ddl)

    # RBAC + Revocable approval + Memo review on FastAPI
    monkeypatch.setenv("AGENTOS_DB", str(tmp_path / "p4.db"))
    monkeypatch.setenv("AGENTOS_API_TOKENS", "tok_v:alice:viewer,tok_r:bob:reviewer,tok_a:carol:admin")
    import importlib
    from fastapi.testclient import TestClient
    import agentos.api as api
    importlib.reload(api)
    c = TestClient(api.app, base_url="http://localhost")
    assert c.get("/api/memos").status_code == 401
    assert c.get("/api/memos", headers={"Authorization": "Bearer tok_v"}).status_code == 200
    assert c.post(f"/api/trials/{tid}/review", json={"reviewer": "alice", "decision": "approve"},
                  headers={"Authorization": "Bearer tok_v"}).status_code == 403
    assert c.post(f"/api/trials/{tid}/review", json={"reviewer": "bob", "decision": "approve"},
                  headers={"Authorization": "Bearer tok_r"}).json()["status"] == "approved"
    # Revoke the approved signal
    assert c.post(f"/api/trials/{tid}/revoke", json={"reviewer": "bob", "reason": "regime break"},
                  headers={"Authorization": "Bearer tok_r"}).json()["status"] == "revoked"
    # Review Trade Memo
    assert c.post(f"/api/memos/{memo['memo_id']}/review", json={"reviewer": "bob", "decision": "approve"},
                  headers={"Authorization": "Bearer tok_r"}).json()["status"] == "approved"
    assert c.get("/api/audit/verify", headers={"Authorization": "Bearer tok_v"}).json()["valid"] is True


# ----------------------------------------------------------------------------- Institutional hardening tests
def test_rbac_blocks_reviewer_spoofing_and_sets_security_headers(env, tmp_path, monkeypatch):
    s = Store(str(tmp_path / "rbac.db"))
    s.x("INSERT INTO series VALUES(?,?,?)", [(r["sid"], r["date"], r["value"]) for r in env[0].q("SELECT sid, date, value FROM series")], many=True)
    f = R.Frame(s)
    ev = R.evaluate(f, GOOD, n_trials=2, approved_specs=[])
    tid = s.x("INSERT INTO trials(spec_hash,family,spec,kind,is_stats,oos_stats,status) VALUES('h_sp','f',?,'submitted',?,?,'pending_approval')",
              (json.dumps(GOOD), json.dumps(ev["is"]), json.dumps(ev)))
    monkeypatch.setenv("AGENTOS_DB", str(tmp_path / "rbac.db"))
    monkeypatch.setenv("AGENTOS_API_TOKENS", "tok_r:bob:reviewer,tok_a:carol:admin")
    import importlib
    from fastapi.testclient import TestClient
    import agentos.api as api
    importlib.reload(api)
    c = TestClient(api.app, base_url="http://localhost")
    # Attempting to spoof carol using bob's token is rejected (403)
    bad = c.post(f"/api/trials/{tid}/review", json={"reviewer": "carol", "decision": "approve"},
                 headers={"Authorization": "Bearer tok_r"})
    assert bad.status_code == 403
    # Omitting reviewer binds server-side to authenticated principal 'bob'
    ok = c.post(f"/api/trials/{tid}/review", json={"decision": "approve"},
                headers={"Authorization": "Bearer tok_r"})
    assert ok.status_code == 200 and ok.json()["reviewer"] == "bob"
    assert ok.headers["x-content-type-options"] == "nosniff"
    assert ok.headers["x-frame-options"] == "DENY"
    assert ok.headers["cache-control"] == "no-store"
    # Audit row records 'bob', never spoofed identity
    aud = s.q("SELECT agent FROM audit WHERE kind='review' ORDER BY id DESC LIMIT 1")[0]
    assert aud["agent"] == "bob"


def test_audit_chain_flags_unchained_rows_and_crash_recovery(tmp_path):
    s = Store(str(tmp_path / "aud.db"))
    # Simulate a legacy unchained audit row inserted directly into audit
    s.x("INSERT INTO audit(run_id,agent,kind,payload,ts) VALUES('r0','a','legacy','{}','2026-01-01T00:00:00')")
    s.audit("r1", "a", "chained", {"ok": True})
    v = s.verify_audit_chain()
    assert v["chain_intact"] is True and v["unchained_rows"] == 1 and v["valid"] is False
    # Orphaned run crash recovery
    s.x("INSERT INTO runs(id,kind,status,started) VALUES('orphan1','cycle','running','2026-12-20T00:00:00')")
    assert s.recover_orphaned_runs() == 1
    assert s.q("SELECT status FROM runs WHERE id='orphan1'")[0]["status"] == "aborted_on_restart"


def test_postgres_store_portability_sql_translation_and_migration(tmp_path):
    from agentos import storage_pg as PG
    assert PG.translate_sqlite_sql_for_pg("INSERT OR IGNORE INTO docs VALUES(?,?)") == "INSERT INTO docs VALUES(?,?) ON CONFLICT DO NOTHING"
    rep = PG.translate_sqlite_sql_for_pg(
        "INSERT OR REPLACE INTO series VALUES(?,?,?)", table_columns={"series": ["sid", "date", "value"]})
    assert "ON CONFLICT(sid,date) DO UPDATE SET value=EXCLUDED.value" in rep
    # Exercise full PostgresStore interface via SQLAlchemy engine
    pg_url = f"sqlite:///{tmp_path / 'pg_sim.db'}"
    ps = PG.PostgresStore(pg_url)
    assert ps.has_table("series") and "value" in ps.table_columns("series")
    ps.node("issuer:1", "issuer", "ACME", sector="tech")
    ps.edge("issuer:1", "in_sector", "sector:tech")
    ps.audit("r_pg", "tester", "check", {"x": 1})
    assert ps.verify_audit_chain()["valid"] is True
    # Test full SQLite -> PostgresStore migration helper
    src_path = tmp_path / "src.db"
    src = Store(str(src_path))
    src.x("INSERT INTO series VALUES('DGS10','2026-12-18',4.25)")
    src.node("n1", "theme", "rates")
    counts = PG.migrate_sqlite_to_postgres(str(src_path), f"sqlite:///{tmp_path / 'mig.db'}")
    assert counts["series"] == 1 and counts["nodes"] == 1


def test_pit_pub_lags_fixed_calendar_split_dynamic_pnl_and_tranched_hac(env):
    _, f = env
    assert R.pub_lag("DRTSCILM") == 30
    assert R.pub_lag("PD_HY_CORP") == 7
    assert R.pub_lag("ICSA") == 5
    assert R.pub_lag("DGS10") == 1
    assert R.pub_lag("EDGAR_8K_ALL") == 0
    _, cut, mode = f.split_info(GOOD)
    assert mode == "fixed_calendar_2021" and cut >= pd.Timestamp("2021-01-01")
    ev = R.evaluate(f, GOOD, n_trials=3, approved_specs=[])
    assert ev["is"]["split_mode"] == "fixed_calendar_2021"
    assert ev["is"]["tranched_net_sharpe_ann"] is not None
    assert ev["is"]["hac_t"] is not None
    assert ev["oos"]["tranched_net_sharpe_ann"] is not None
    assert ev["is"]["avg_tc_stress_mult"] >= 1.0
    # Dynamic duration for DGS10 varies with yield regime (higher duration when yields are lower)
    d10 = f.duration_series("DGS10").dropna()
    assert d10.max() > d10.min() + 0.5


def test_exact_bsm_merton_solver_and_cross_sectional_integration(tmp_path):
    from statistics import NormalDist
    from agentos import cross_sectional as CS, etf as E, fundamentals as FN, ratings as RT, refdata as RF
    # Verify exact BSM equity equation holds: E = V*N(d1) - D*exp(-rT)*N(d2)
    E_val, sig_e, D_val, r, T = 10e9, 0.40, 8e9, 0.04, 1.0
    res = CS.solve_merton_bsm(E_val, sig_e, D_val, r=r, T=T)
    assert res["converged"] is True and res["distance_to_default"] > 0
    V, sig_a = res["asset_value"], res["asset_vol_pct"] / 100.0
    nd = NormalDist()
    d1 = (math.log(V / D_val) + (r + 0.5 * sig_a ** 2) * T) / (sig_a * math.sqrt(T))
    d2 = d1 - sig_a * math.sqrt(T)
    E_check = V * nd.cdf(d1) - D_val * math.exp(-r * T) * nd.cdf(d2)
    assert abs(E_check - E_val) / E_val < 1e-4
    # Higher distress (lower equity / higher vol) strictly decreases DD and widens implied spread
    stressed = CS.solve_merton_bsm(3e9, 0.70, 8e9, r=r, T=T)
    assert stressed["distance_to_default"] < res["distance_to_default"]
    assert stressed["merton_implied_spread_bp"] > res["merton_implied_spread_bp"]

    # End-to-end integration with PIT issuer_shares + issuer_fundamentals
    s = Store(str(tmp_path / "bsm.db"))
    E.ensure_schema(s)
    s.executescript(CS.SCHEMA + FN.SCHEMA + RT.SCHEMA + RF.SCHEMA)
    dates = pd.bdate_range("2026-09-01", periods=70)
    # Realistic declining distressed equity path with ~35% annualized volatility (not zero-vol constant decay)
    prices = [25.0 * (0.994 ** i) * (1.0 + 0.025 * math.sin(i * 1.3)) for i in range(70)]
    s.x("INSERT INTO equity_price_hist VALUES(?,?,?,?,?)",
        [("BSMCO", str(d.date()), p, p, 1e6) for d, p in zip(dates, prices)], many=True)
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,ig_mv,hy_mv) VALUES('222222','BSM CORP','HY','Tech','BSMCO',55555,0,5e6)")
    s.x("INSERT INTO issuer_fundamentals VALUES(55555,'BSMCO','BSM CORP','2026-09-30','2026-11-01',6e9,1e9,2e8,5.8e9,7e8,4e8,1e8,8.3,1.75,0.2,0.02)")
    s.x("INSERT INTO issuer_shares VALUES(55555,'2026-09-30','2026-11-01',100000000)")
    s.x("INSERT INTO bond_spread_hist VALUES('2026-12-17','HYG','222222AA1','BSM CORP','Tech',95.0,8.5,8.5,3.5,3.6,350.0,50.0,0,1,'2024-01-01')")
    m = CS.merton_signals(s)
    assert m["bsm_merton_solved"] == 1 and m["equity_proxy_fallback"] == 0
    w = m["bearish_merton_warnings"][0]
    assert w["model"] == "bsm_merton_1974" and w["distance_to_default"] is not None and w["merton_implied_spread_bp"] is not None


def test_forward_signal_ledger_records_and_marks_to_market(env, tmp_path):
    s = Store(str(tmp_path / "led.db"))
    s.x("INSERT INTO series VALUES(?,?,?)", [(r["sid"], r["date"], r["value"]) for r in env[0].q("SELECT sid, date, value FROM series")], many=True)
    f = R.Frame(s)
    spec = {"target": "DGS2", "horizon": 5, "feature": "DGS2", "transform": "change", "window": 20, "direction": 1, "regime": None}
    tid = s.x("INSERT INTO trials(spec_hash,family,spec,kind,status) VALUES('h_led','rates->DGS2',?,'submitted','approved')",
              (json.dumps(spec),))
    # Insert an earlier historical call so mark-to-market has matured data
    past_dt = str(f.w["DGS2"].dropna().index[-30].date())
    s.x("INSERT INTO signal_ledger VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (past_dt, tid, "DGS2", 1.0, 10.0, 1.2, 4.0, None, None, "approved", "2026-01-01T00:00:00"))
    res = A.record_live_ledger(s, f)
    assert res["recorded"] == 1 and res["marked"] == 1
    summ = A.ledger_summary(s)
    assert summ["summary"]["total_calls"] == 2 and summ["summary"]["matured_active_calls"] == 1


# ----------------------------------------------------------------------------- Peer-review remediation tests
def test_xbrl_ltm_ytd_formula_and_qoq_dedup(tmp_path):
    """Verify SEC XBRL interim LTM = FY_prior + YTD_cur - YTD_prior (never skips Q4 or drops YTD D&A)
    and that comparative balance-sheet rows stamped with the same filing date do not corrupt QoQ deltas."""
    from agentos import fundamentals as FN
    sample = {
        "cik": 99910,
        "entityName": "INTERIM TEST CORP",
        "facts": {"us-gaap": {
            "LongTermDebtNoncurrent": {"units": {"USD": [
                {"end": "2025-12-31", "filed": "2026-02-01", "form": "10-K", "val": 1000e6},
                {"end": "2025-12-31", "filed": "2026-11-01", "form": "10-Q", "val": 1000e6},  # comparative row in Q3 10-Q
                {"end": "2026-06-30", "filed": "2026-07-25", "form": "10-Q", "val": 1050e6},
                {"end": "2026-09-30", "filed": "2026-11-01", "form": "10-Q", "val": 1100e6},
            ]}},
            "CashAndCashEquivalentsAtCarryingValue": {"units": {"USD": [
                {"end": "2025-12-31", "filed": "2026-02-01", "form": "10-K", "val": 100e6},
                {"end": "2025-12-31", "filed": "2026-11-01", "form": "10-Q", "val": 100e6},
                {"end": "2026-06-30", "filed": "2026-07-25", "form": "10-Q", "val": 100e6},
                {"end": "2026-09-30", "filed": "2026-11-01", "form": "10-Q", "val": 100e6},
            ]}},
            "OperatingIncomeLoss": {"units": {"USD": [
                {"start": "2025-01-01", "end": "2025-06-30", "filed": "2025-07-25", "form": "10-Q", "val": 80e6},
                {"start": "2025-01-01", "end": "2025-09-30", "filed": "2025-10-25", "form": "10-Q", "val": 120e6},
                {"start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-01", "form": "10-K", "val": 200e6},
                {"start": "2026-01-01", "end": "2026-06-30", "filed": "2026-07-25", "form": "10-Q", "val": 90e6},
                {"start": "2026-01-01", "end": "2026-09-30", "filed": "2026-11-01", "form": "10-Q", "val": 140e6},
            ]}},
            # Cash-flow style YTD-only D&A (no standalone 90d quarters)
            "DepreciationAmortizationAndAccretionNet": {"units": {"USD": [
                {"start": "2025-01-01", "end": "2025-06-30", "filed": "2025-07-25", "form": "10-Q", "val": 40e6},
                {"start": "2025-01-01", "end": "2025-09-30", "filed": "2025-10-25", "form": "10-Q", "val": 60e6},
                {"start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-01", "form": "10-K", "val": 80e6},
                {"start": "2026-01-01", "end": "2026-06-30", "filed": "2026-07-25", "form": "10-Q", "val": 45e6},
                {"start": "2026-01-01", "end": "2026-09-30", "filed": "2026-11-01", "form": "10-Q", "val": 70e6},
            ]}},
        }},
    }
    rows = FN.parse_companyfacts(json.dumps(sample).encode(), 99910, ticker="ITST")
    s = Store(str(tmp_path / "ltm.db"))
    s.executescript(FN.SCHEMA)
    s.x("INSERT OR REPLACE INTO issuer_fundamentals VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows, many=True)
    # Q3'26 LTM EBIT = 200 + 140 - 120 = 220; LTM DA = 80 + 70 - 60 = 90; LTM EBITDA = 310; Net Debt = 1000 -> Lev = 3.23x
    # Q2'26 LTM EBIT = 200 + 90 - 80 = 210; LTM DA = 80 + 45 - 40 = 85; LTM EBITDA = 295; Net Debt = 950 -> Lev = 3.22x
    pit = FN.fundamentals_as_of(s, 99910, as_of="2026-12-01")
    assert pit["period_end"] == "2026-09-30"
    assert pit["ltm_ebitda_mm"] == pytest.approx(310.0)
    assert pit["net_leverage"] == pytest.approx(3.23)
    # QoQ delta compares Q3'26 (3.23) vs Q2'26 (3.22) = +0.01, NOT comparative FY25 (3.21)
    assert pit["leverage_chg_qoq"] == pytest.approx(0.01)


def test_ofr_2d_pub_lag_t10y2y_dv01_and_sensitivity_multipliers(env):
    _, f = env
    assert R.pub_lag("OFR_FSI") == 2 and R.pub_lag("OFR_FSI_CREDIT") == 2
    # T10Y2Y DV01-neutral duration scales with 10Y modified duration (~D10), not D10 - D2
    d10 = f.duration_series("DGS10").dropna()
    d_slope = f.duration_series("T10Y2Y").dropna()
    assert abs(float(d_slope.iloc[-1]) - float(d10.iloc[-1])) < 1e-6
    # Transaction-cost multiplier strictly increases annual cost drag
    spec = {"target": "BAA10Y", "horizon": 20, "feature": "DGS2", "transform": "change", "window": 60, "direction": 1, "regime": None}
    ev1 = R.evaluate(f, spec, n_trials=5, approved_specs=[], tc_mult=1.0)
    ev2 = R.evaluate(f, spec, n_trials=5, approved_specs=[], tc_mult=2.0)
    assert ev2["oos"]["cost_drag_ann_bp"] == pytest.approx(2.0 * ev1["oos"]["cost_drag_ann_bp"], rel=0.02)
    assert ev1["alpha_spending_hurdle_t"] > ev1["hurdle_t"]


def test_value_trap_unknown_for_foreign_ifrs_and_8k_item502_separation(tmp_path):
    from agentos import etf as E, fundamentals as FN, refdata as RF
    s = Store(str(tmp_path / "vt.db"))
    E.ensure_schema(s)
    s.executescript(C.SCHEMA + FN.SCHEMA + RF.SCHEMA)
    # Foreign IFRS issuer (no US-GAAP XBRL, no 8-K filings) -> MUST fail closed as UNKNOWN, never LOW
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,sec_name,ig_mv,hy_mv) VALUES('888888','STELLANTIS NV','HY','Auto','STLA',NULL,'STELLANTIS',0,1e6)")
    vt_for = A.value_trap_audit(s, "STLA")
    assert vt_for["value_trap_risk"] == "UNKNOWN" and vt_for["coverage_status"] == "unknown_no_usgaap_8k"
    # Healthy US issuer with routine Item 5.02 exec departure ONLY -> stays LOW (notes recorded separately)
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,sec_name,ig_mv,hy_mv) VALUES('999999','CLEAN CO','IG','Tech','CLN',88801,'CLEAN CORP',1e6,0)")
    s.x("INSERT INTO issuer_fundamentals VALUES(88801,'CLN','CLEAN CORP','2026-09-30','2026-11-01',2e9,2e8,1e9,1e9,1e9,8e7,5e8,1.0,12.5,5.0,0.25)")
    s.x("INSERT INTO docs VALUES('8k:1','edgar_8k_ref','issuer:88801','CLEAN CORP 8-K items 5.02: exec_departure','https://sec','5.02','2026-10-01','2026-10-01',1)")
    vt_clean = A.value_trap_audit(s, "CLN")
    assert vt_clean["value_trap_risk"] == "LOW" and len(vt_clean["governance_8k_notes"]) == 1 and not vt_clean["distress_8k_filings"]
    # Material distress 8-K item (2.06 impairment / 1.03 bankruptcy) -> triggers HIGH
    s.x("INSERT INTO docs VALUES('8k:2','edgar_8k_ref','issuer:88801','CLEAN CORP 8-K items 2.06: impairment','https://sec','2.06','2026-11-15','2026-11-15',1)")
    vt_mat = A.value_trap_audit(s, "CLN")
    assert vt_mat["value_trap_risk"] == "HIGH" and len(vt_mat["distress_8k_filings"]) == 1


def test_alpha_spending_fwer_hurdle_and_curve_rv_unit():
    # Sum of alpha_k = 6*0.05 / (pi^2 * k^2) strictly bounds sequential FWER <= 5%
    assert R.alpha_spending_hurdle(1) > 1.96
    assert R.alpha_spending_hurdle(105) > R.hurdle(105)
    # Check sequential alpha sum <= 0.05
    s = sum(6.0 * R.ALPHA / ((math.pi ** 2) * (k ** 2)) for k in range(1, 5000))
    assert s <= R.ALPHA + 1e-6


# ----------------------------------------------------------------------------- Tradable portfolio, Gate 4 HAC & PIT regime tests
def test_tradable_only_enforces_liquid_targets_and_carry_roll_features(env):
    _, f = env
    assert len(R.TRADABLE_TARGETS) == 21
    with pytest.raises(ValueError):
        R.validate(BAD, tradable_only=True)  # BAA10Y cash index rejected for live autonomous discovery
    assert R.validate(GOOD, tradable_only=True)["target"] == "T10Y2Y"
    for feat in ("CARRY_UST_2Y", "CARRY_UST_10Y", "ROLL_2S5S", "ROLL_5S10S", "ROLL_10S30S", "UST_FLY_2_5_10",
                 "T3Y1Y", "T5Y2Y", "T5Y3Y", "T7Y5Y", "T10Y5Y", "BOX_2S5S_5S10S", "BOX_1S3S_5S10S", "BOX_3S5S_5S7S",
                 "CR_DECAY_1S3S", "CR_DECAY_2S10S", "CR_DECAY_BOX_1S3S_5S10S", "CR_DECAY_BOX_3S5S_5S7S"):
        assert feat in R.FEATURES and R.FAMILY[feat] == "carry_roll"
        assert feat in f.w.columns and f.w[feat].dropna().shape[0] > 5000
    # Verify strict 1-day PIT lag on derived carry feature and raw level transform
    tr = f.transform("CARRY_UST_10Y", "change", 5).dropna()
    t = tr.index[-1]
    raw = f.w["CARRY_UST_10Y"]
    assert tr[t] == pytest.approx((raw.shift(1)[t] - raw.shift(6)[t]) * 100.0)
    lvl = f.transform("CR_DECAY_1S3S", "level", 20).dropna()
    t2 = lvl.index[-1]
    assert lvl[t2] == pytest.approx(f.w["CR_DECAY_1S3S"].shift(1)[t2])


def test_gate4_daily_tranched_hac_and_daily_mtm_returns(env):
    _, f = env
    assert "oos_hac_t_above_1.5" in R.HOLDOUT_GATES
    t11 = {"feature": "DGS2", "target": "T10Y2Y", "transform": "change", "window": 60, "horizon": 20, "direction": -1, "regime": None}
    ev = R.evaluate(f, t11, n_trials=105, approved_specs=[])
    assert "oos_hac_t_above_1.5" in ev["gates"]
    # With true DV01-neutral carry+roll on T10Y2Y, T#11 OOS MTM Sharpe is modest (+0.05..+0.15) and honestly gated by HAC
    assert isinstance(ev["gates"]["oos_hac_t_above_1.5"], bool)
    assert ev["oos"]["mtm_net_sharpe_ann"] is not None
    # Verify strict causality of daily_mtm_returns: perturbing last 30 days cannot change earlier IS returns
    r_base, _ = R.daily_mtm_returns(f, t11, sample="is")
    w_orig = f.w.copy()
    try:
        f.w.iloc[-30:] = f.w.iloc[-30:] + 5.0
        r_pert, _ = R.daily_mtm_returns(f, t11, sample="is")
        assert (r_base - r_pert).abs().max() < 1e-12
    finally:
        f.w = w_orig


def test_pit_macro_regime_detection_and_attribution(env):
    _, f = env
    reg = R.detect_regimes(f)
    assert {"rate_cycle", "curve_regime", "vol_regime", "regime_label"} <= set(reg.columns)
    summ = R.regime_summary(f)
    assert summ["as_of"] is not None and summ["current"]["rate_cycle"] in ("hiking", "cutting", "on_hold")
    assert summ["current"]["curve_regime"] in ("inverted", "flat", "steep")
    assert summ["current"]["vol_regime"] in ("calm", "elevated", "crisis")
    # Strict causality: perturbing final 20 days of frame cannot alter regime state 40 days earlier
    check_dt = reg.index[-40]
    before_lbl = reg.loc[check_dt, "regime_label"]
    w_orig = f.w.copy()
    try:
        f.w.iloc[-20:] = 99.0
        reg2 = R.detect_regimes(f)
        assert reg2.loc[check_dt, "regime_label"] == before_lbl
    finally:
        f.w = w_orig


def test_walkforward_erc_portfolio_causality_and_api(env, monkeypatch):
    from agentos import portfolio as P
    s, f = env
    rep = P.portfolio_report(s, f, include_catalog=True, include_trials=False)
    assert rep["selected_sleeves_count"] >= 2
    assert rep["composite_performance"]["in_sample"]["ann_sharpe"] > 0
    assert rep["composite_performance"]["out_of_sample"]["ann_sharpe"] is not None
    # Verify ERC weights sum to ~1.0
    w_sum = sum(sl["erc_weight_pct"] for sl in rep["selected_sleeves"])
    assert abs(w_sum - 100.0) < 1.0
    # Strict IS causality: corrupting OOS (post-2021) data MUST produce identical IS selected sleeve IDs
    cands = P.gather_tradable_candidates(s, include_catalog=True, include_trials=False)
    sel_clean = [x["id"] for x in P.select_orthogonal_sleeves(f, cands)]
    w_orig = f.w.copy()
    try:
        f.w.loc["2021-01-01":] = f.w.loc["2021-01-01":] * 0.5 + 3.0
        sel_pert = [x["id"] for x in P.select_orthogonal_sleeves(f, cands)]
        assert sel_clean == sel_pert
    finally:
        f.w = w_orig
    # FastAPI endpoints /api/portfolio and /api/regimes respond 200
    monkeypatch.setenv("AGENTOS_DB", s.db.execute("PRAGMA database_list").fetchone()[2])
    monkeypatch.delenv("AGENTOS_API_TOKENS", raising=False)
    import importlib
    from fastapi.testclient import TestClient
    import agentos.api as api
    importlib.reload(api)
    c = TestClient(api.app, base_url="http://localhost")
    assert c.get("/api/regimes").status_code == 200
    rp = c.get("/api/portfolio")
    assert rp.status_code == 200 and rp.json()["selected_sleeves_count"] >= 2


def test_live_credit_sleeve_blocks_high_and_unknown_value_traps(tmp_path):
    from agentos import cross_sectional as CS, etf as E, fundamentals as FN, portfolio as P, ratings as RT, refdata as RF
    s = Store(str(tmp_path / "cs_port.db"))
    E.ensure_schema(s)
    s.executescript(C.SCHEMA + CS.SCHEMA + FN.SCHEMA + RT.SCHEMA + RF.SCHEMA)
    # 3 issuers in HYG Curve RV: CLEAN (LOW -> allowed), TRAP (HIGH -> blocked), FOREIGN (UNKNOWN -> blocked)
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,sec_name,ig_mv,hy_mv) VALUES"
        "('111111','CLEAN CO','HY','Energy','CLN',10001,'CLEAN CORP',0,5e6),"
        "('222222','TRAP CO','HY','Energy','TRP',10002,'TRAP CORP',0,5e6),"
        "('333333','FOREIGN NV','HY','Energy','FGN',NULL,'FOREIGN NV',0,5e6)")
    s.x("INSERT INTO issuer_fundamentals VALUES"
        "(10001,'CLN','CLEAN CORP','2026-09-30','2026-11-01',2e9,2e8,1e9,1e9,1e9,8e7,5e8,1.0,12.5,5.0,0.25),"
        "(10002,'TRP','TRAP CORP','2026-09-30','2026-11-01',8e9,2e9,1e8,7.9e9,8e8,5e8,-2e8,9.88,1.6,0.05,-0.02)")
    spreads = [
        ("2026-12-17", "HYG", "111111AA1", "CLEAN CO", "Energy", 92.0, 8.5, 8.5, 3.0, 3.1, 400.0, 150.0, 0, 1, "2024-01-01"),
        ("2026-12-17", "HYG", "222222AA1", "TRAP CO", "Energy", 88.0, 9.5, 9.5, 3.0, 3.1, 500.0, 250.0, 0, 1, "2024-01-01"),
        ("2026-12-17", "HYG", "333333AA1", "FOREIGN NV", "Energy", 90.0, 9.0, 9.0, 3.0, 3.1, 450.0, 200.0, 0, 1, "2024-01-01"),
        ("2026-12-17", "HYG", "444444AA1", "PEER A", "Energy", 98.0, 7.0, 7.0, 3.0, 3.1, 250.0, 0.0, 0, 1, "2024-01-01"),
        ("2026-12-17", "HYG", "555555AA1", "PEER B", "Energy", 98.0, 7.0, 7.0, 3.0, 3.1, 250.0, 0.0, 0, 1, "2024-01-01"),
        ("2026-12-17", "HYG", "666666AA1", "PEER C", "Energy", 98.0, 7.0, 7.0, 3.0, 3.1, 250.0, 0.0, 0, 1, "2024-01-01"),
        ("2026-12-17", "HYG", "777777AA1", "PEER D", "Energy", 98.0, 7.0, 7.0, 3.0, 3.1, 250.0, 0.0, 0, 1, "2024-01-01"),
    ]
    s.x("INSERT INTO bond_spread_hist VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", spreads, many=True)
    s.x("INSERT INTO bond_rating_tier VALUES(?,?,?,?,?,?,?)",
        [("2026-12-17", r[2], r[2][:6], r[3], "HY_BB", 0, "HYG,HYBB") for r in spreads], many=True)
    cs = P.live_credit_sleeve(s)
    long_tks = [x["ticker"] for x in cs["long_credit_candidates"]]
    blocked_tks = {x["ticker"]: x["reason"] for x in cs["blocked_by_value_trap"]}
    assert "CLN" in long_tks
    assert "TRP" not in long_tks and blocked_tks.get("TRP") == "blocked_value_trap_HIGH"
    assert "FGN" not in long_tks and blocked_tks.get("FGN") == "blocked_value_trap_UNKNOWN"


def test_single_name_credit_curves_tmt_refi_rv_and_8k_parser(tmp_path):
    from agentos import credit_desk as CD, etf as E, fundamentals as FN, refdata as RF
    s = Store(str(tmp_path / "cd.db"))
    E.ensure_schema(s)
    s.executescript(C.SCHEMA + FN.SCHEMA + RF.SCHEMA)
    # Two TMT issuers: CF_TMT (positive FCF, recent 8-K 2.03 refi -> POST_REFI_COMPRESSION) and TRAP_TMT (negative FCF -> VALUE_TRAP_HEDGE)
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,sec_name,ig_mv,hy_mv) VALUES"
        "('111111','CASHFLOW TELCO','HY','Communications','CFTC',20001,'CASHFLOW TELCO',0,5e6),"
        "('222222','BLEEDING MEDIA','HY','Communications','BLMD',20002,'BLEEDING MEDIA',0,5e6)")
    s.x("INSERT INTO issuer_fundamentals VALUES"
        "(20001,'CFTC','CASHFLOW TELCO','2026-09-30','2026-11-01',5e9,3e8,5e8,4.5e9,1.2e9,3e8,4e8,3.75,4.0,1.67,0.08),"
        "(20002,'BLMD','BLEEDING MEDIA','2026-09-30','2026-11-01',6e9,1e9,2e8,5.8e9,7e8,5e8,-3e8,8.29,1.4,0.20,-0.05)")
    # Multi-bond curve for CFTC spanning 1.5y, 3.0y, 4.5y, 6.5y, 9.0y (1s3s, 2s5s, 3s5s, 5s7s, 5s10s!)
    brows = [
        ("2026-12-24", "HYG", "111111AA1", "CASHFLOW TELCO", "Communications", 99.0, 6.2, 6.2, 1.5, 1.5, 180.0, 0.0, 0, 0, "2024-01-01"),
        ("2026-12-24", "HYG", "111111BB2", "CASHFLOW TELCO", "Communications", 98.0, 6.8, 6.8, 3.0, 3.0, 240.0, 0.0, 0, 0, "2024-01-01"),
        ("2026-12-24", "HYG", "111111CC3", "CASHFLOW TELCO", "Communications", 97.0, 7.4, 7.4, 4.5, 4.5, 310.0, 0.0, 0, 0, "2024-01-01"),
        ("2026-12-24", "HYG", "111111DD4", "CASHFLOW TELCO", "Communications", 96.0, 7.6, 7.6, 6.5, 6.5, 330.0, 0.0, 0, 0, "2024-01-01"),
        ("2026-12-24", "HYG", "111111EE5", "CASHFLOW TELCO", "Communications", 95.0, 7.7, 7.7, 9.0, 9.0, 340.0, 0.0, 0, 0, "2026-10-15"),
        ("2026-12-24", "HYG", "222222AA1", "BLEEDING MEDIA", "Communications", 78.0, 11.5, 11.5, 2.5, 2.5, 720.0, 0.0, 0, 0, "2023-01-01"),
        ("2026-12-24", "HYG", "222222BB2", "BLEEDING MEDIA", "Communications", 75.0, 11.0, 11.0, 5.0, 5.0, 680.0, 0.0, 0, 0, "2023-01-01"),
    ]
    s.x("INSERT INTO bond_spread_hist VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", brows, many=True)
    # Parse real SEC 8-K Item 2.03 refinancing filing for CFTC
    sub_json = json.dumps({"name": "CASHFLOW TELCO", "filings": {"recent": {
        "form": ["8-K", "10-Q"], "filingDate": ["2026-10-20", "2026-11-01"],
        "items": [["1.01", "2.03"], []], "accessionNumber": ["0000020001-26-000010", "0000020001-26-000011"],
    }}}).encode()
    evs = FN.parse_sec_refi_8k(sub_json, 20001, ticker="CFTC")
    assert len(evs) == 1 and evs[0][7] == "debt_issuance_refi"
    s.x("INSERT OR REPLACE INTO refi_events VALUES(?,?,?,?,?,?,?,?,?)", evs, many=True)

    cc = CD.single_name_credit_curves(s, min_bonds=3)
    assert cc["issuers_with_curves"] == 1
    c0 = cc["all_curves"][0]
    assert c0["s_1s3s_bp"] == pytest.approx(60.0) and c0["s_2s5s_bp"] == pytest.approx(130.0)
    assert c0["s_5s10s_bp"] == pytest.approx(30.0) and c0["box_2s5s_5s10s_bp"] == pytest.approx(100.0)
    assert c0["best_roll_down_bp_yr"] > 100.0

    rv = CD.tmt_refi_rv_screen(s)
    by_tk = {r["ticker"]: r for r in rv["issuers"]}
    assert by_tk["CFTC"]["refi_stage"] == "POST_REFI_COMPRESSION"
    assert by_tk["BLMD"]["refi_stage"] == "VALUE_TRAP_HEDGE"


def test_t10y2y_dv01_neutral_carry_and_multi_leg_convexity():
    import numpy as np
    import pandas as pd
    assert "ETF_LOAN_XS_CASH" in R.TRADABLE_TARGETS and len(R.TRADABLE_TARGETS) == 21
    assert R.TARGET_META["T10Y2Y"].get("multi_leg") is True
    assert R.TARGET_META["BOX_1S3S_5S10S"].get("multi_leg") is True
    assert R.TARGET_META["BOX_1S3S_5S10S"]["tc_bp"] >= 6.0
    # Verify single-bond convexity is zeroed when is_multi_leg=True, non-zero on outright bonds
    pos = pd.Series([-1.0, -1.0])
    dy = pd.Series([100.0, -100.0])
    dur = pd.Series([8.0, 8.0])
    z = pd.Series([0.0, 0.0])
    net_outright, _, _ = R._period_net_pnl(pos, dy, dur, z, z, is_tr=False, is_multi_leg=False)
    net_multileg, _, _ = R._period_net_pnl(pos, dy, dur, z, z, is_tr=False, is_multi_leg=True)
    assert float(net_outright.iloc[0] - net_multileg.iloc[0]) > 30.0
    assert float(net_multileg.iloc[0]) == pytest.approx(-800.0)


def test_performing_credit_curve_hygiene_and_distressed_value_trap(tmp_path):
    from agentos import agents as A, credit_desk as CD, etf as E, fundamentals as FN, ratings as RT, refdata as RF
    s = Store(str(tmp_path / "hyg.db"))
    E.ensure_schema(s)
    s.executescript(C.SCHEMA + FN.SCHEMA + RF.SCHEMA + RT.SCHEMA)
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,sec_name,ig_mv,hy_mv) VALUES"
        "('333333','CLEAN IG CO','IG','Technology','CLIG',30001,'CLEAN IG CO',5e6,0),"
        "('444444','DISTRESSED CO','HY','Communications','DIST',30002,'DISTRESSED CO',0,5e6)")
    s.x("INSERT INTO issuer_fundamentals VALUES"
        "(30001,'CLIG','CLEAN IG CO','2026-09-30','2026-11-01',2e9,1e8,5e8,1.5e9,1e9,1e8,6e8,1.5,10.0,5.0,0.30),"
        "(30002,'DIST','DISTRESSED CO','2026-09-30','2026-11-01',2e9,1e8,5e8,1.5e9,1e9,1e8,1e8,1.5,10.0,5.0,0.05)")
    # CLIG has 3 clean IG bonds (incl. one low-coupon long bond at $62 / 135 bp) + 1 stray HY bond + 1 malformed YTW>YTM bond
    # DIST has distressed 1,500 bp bond; SOV has sovereign bond (should be excluded)
    brows = [
        ("2026-12-24", "LQD", "333333AA1", "CLEAN IG CO", "Technology", 99.0, 5.1, 5.1, 1.5, 1.5, 90.0, 0.0, 0, 0, "2024-01-01"),
        ("2026-12-24", "LQD", "333333BB2", "CLEAN IG CO", "Technology", 98.0, 5.4, 5.4, 4.5, 4.5, 120.0, 0.0, 0, 0, "2024-01-01"),
        ("2026-12-24", "LQD", "333333CC3", "CLEAN IG CO", "Technology", 62.0, 5.8, 5.8, 9.0, 9.0, 135.0, 0.0, 0, 0, "2020-01-01"),
        ("2026-12-24", "HYG", "333333HY4", "CLEAN IG CO", "Technology", 90.0, 8.8, 8.8, 4.5, 4.5, 460.0, 0.0, 0, 0, "2024-01-01"),
        ("2026-12-24", "LQD", "333333BD5", "CLEAN IG CO", "Technology", 95.0, 9.5, 8.2, 6.0, 6.0, 480.0, 0.0, 0, 0, "2024-01-01"),
        ("2026-12-24", "HYG", "444444AA1", "DISTRESSED CO", "Communications", 45.0, 22.0, 22.0, 2.0, 2.0, 1500.0, 0.0, 0, 0, "2022-01-01"),
        ("2026-12-24", "EMB", "999999AA1", "REPUBLIC OF TEST", "Sovereign", 85.0, 9.0, 9.0, 2.0, 2.0, 450.0, 0.0, 0, 0, "2022-01-01"),
    ]
    s.x("INSERT INTO bond_spread_hist VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", brows, many=True)
    tiers = [
        ("2026-12-24", "333333AA1", "333333", "CLEAN IG CO", "IG_BBB", 0, "LQD"),
        ("2026-12-24", "333333BB2", "333333", "CLEAN IG CO", "IG_BBB", 0, "LQD"),
        ("2026-12-24", "333333CC3", "333333", "CLEAN IG CO", "IG_BBB", 0, "LQD"),
        ("2026-12-24", "333333HY4", "333333", "CLEAN IG CO", "HY_BB", 0, "HYG"),
        ("2026-12-24", "333333BD5", "333333", "CLEAN IG CO", "IG_BBB", 0, "LQD"),
        ("2026-12-24", "444444AA1", "444444", "DISTRESSED CO", "HY_B_CCC", 0, "HYG"),
    ]
    s.x("INSERT INTO bond_rating_tier VALUES(?,?,?,?,?,?,?)", tiers, many=True)
    cc = CD.single_name_credit_curves(s, min_bonds=3, performing_only=True, corporates_only=True)
    assert cc["issuers_with_curves"] == 1
    c0 = cc["all_curves"][0]
    assert c0["cls"] == "IG" and c0["s_2s5s_bp"] == pytest.approx(30.0) and c0["s_5s10s_bp"] == pytest.approx(15.0)
    # Low-coupon 30Y IG bond ($62, 135 bp) must NOT trigger distressed value trap; 1,500 bp bond MUST trigger HIGH!
    assert A.value_trap_audit(s, "CLIG")["value_trap_risk"] == "LOW"
    assert A.value_trap_audit(s, "DIST")["value_trap_risk"] == "HIGH"


def test_tmt_refi_pit_guard_and_nport_cash_bond_study(tmp_path):
    from agentos import credit_desk as CD, etf as E, fundamentals as FN, refdata as RF
    s = Store(str(tmp_path / "nport_refi.db"))
    E.ensure_schema(s)
    s.executescript(C.SCHEMA + FN.SCHEMA + RF.SCHEMA)
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,sec_name,ig_mv,hy_mv) VALUES"
        "('555555','POS FCF TELCO','HY','Communications','PFT',50001,'POS FCF TELCO',0,5e6),"
        "('666666','NEG FCF MEDIA','HY','Communications','NFM',50002,'NEG FCF MEDIA',0,5e6)")
    s.x("INSERT INTO issuer_fundamentals VALUES"
        "(50001,'PFT','POS FCF TELCO','2025-03-31','2025-05-01',5e9,2e8,5e8,4.5e9,1.2e9,3e8,4e8,3.75,4.0,2.0,0.08),"
        "(50002,'NFM','NEG FCF MEDIA','2025-03-31','2025-05-01',5e9,2e8,2e8,4.8e9,8e8,4e8,-3e8,6.00,2.0,1.0,-0.06)")
    # Add a FUTURE 8-K (2026-12-30) past bond_spread_hist asof (2026-12-24) -> must NOT leak negative days_since_refi!
    s.x("INSERT INTO bond_spread_hist VALUES"
        "('2026-12-24','HYG','555555AA1','POS FCF TELCO','Communications',98.0,7.0,7.0,3.0,3.0,250.0,0.0,0,0,'2024-01-01'),"
        "('2026-12-24','HYG','555555BB2','POS FCF TELCO','Communications',97.0,7.2,7.2,5.0,5.0,270.0,0.0,0,0,'2024-01-01')")
    s.x("INSERT INTO refi_events VALUES"
        "(50001,'PFT','POS FCF TELCO','2026-12-30','8-K','2.03','acc-future','debt_issuance_refi','https://sec.gov/future'),"
        "(50001,'PFT','POS FCF TELCO','2025-06-15','8-K','2.03','acc-pft','debt_issuance_refi','https://sec.gov/pft'),"
        "(50002,'NFM','NEG FCF MEDIA','2025-06-15','8-K','2.03','acc-nfm','debt_issuance_refi','https://sec.gov/nfm')")
    rv = CD.tmt_refi_rv_screen(s)
    pft_row = [r for r in rv["issuers"] if r["ticker"] == "PFT"][0]
    assert pft_row["last_refi_8k"] == "2025-06-15" and pft_row["days_since_refi"] > 0
    # Add N-PORT monthly evaluated bond prices around 2025-06-15: PFT rallies +3 pts, NFM drops -4 pts
    s.x("INSERT INTO nport_hold VALUES"
        "('HYG','2025-05-31','555555AA1',NULL,NULL,'POS FCF TELCO','Bond',1000,920.0,0.5,'2030-01-01',6.5,'DBT','CORP'),"
        "('HYG','2025-08-31','555555AA1',NULL,NULL,'POS FCF TELCO','Bond',1000,950.0,0.5,'2030-01-01',6.5,'DBT','CORP'),"
        "('HYG','2025-05-31','666666AA1',NULL,NULL,'NEG FCF MEDIA','Bond',1000,900.0,0.5,'2030-01-01',7.0,'DBT','CORP'),"
        "('HYG','2025-08-31','666666AA1',NULL,NULL,'NEG FCF MEDIA','Bond',1000,860.0,0.5,'2030-01-01',7.0,'DBT','CORP')")
    nb = CD.nport_bond_refi_event_study(s)
    assert nb["events_analyzed"] == 2
    assert nb["by_cohort"]["positive_fcf_leveraged_tmt"]["mean_bond_px_chg_pts"] == pytest.approx(3.0)
    assert nb["by_cohort"]["negative_fcf_tmt"]["mean_bond_px_chg_pts"] == pytest.approx(-4.0)


def test_unified_desk_recommendations_deduplication_and_net_krd(tmp_path):
    from pathlib import Path
    from agentos import recommendations as REC
    import shutil
    db_src = Path(__file__).parent.parent / "data" / "agentos.db"
    if not db_src.exists():
        pytest.skip("production snapshot db absent")
    db_copy = tmp_path / "rec_test.db"
    shutil.copy2(db_src, db_copy)
    s = Store(str(db_copy))
    f = R.Frame(s)
    r1 = REC.sync_desk_trade_memos(s, f, run_id="test_sync_1")
    r2 = REC.sync_desk_trade_memos(s, f, run_id="test_sync_2")
    assert r1["memos_queued"] >= 4
    assert r2["superseded_duplicates"] >= r1["memos_queued"]
    active = s.q("SELECT id, title, status FROM trade_memos WHERE status='pending_approval' AND trial_id IS NULL")
    assert len(active) == r2["memos_queued"]


def test_linear_curve_zero_net_roll_and_short_etf_borrow_stress(tmp_path):
    """Verify (1) linear single-name credit curve produces exact 0.0 net curvature roll-down
    and (2) short_etf_borrow_bp_yr strictly reduces return on short-ETF credit sleeves."""
    from agentos import credit_desk as CD, etf as E, fundamentals as FN, portfolio as PF, ratings as RT, refdata as RF
    s = Store(str(tmp_path / "lin_curve.db"))
    E.ensure_schema(s)
    s.executescript(C.SCHEMA + FN.SCHEMA + RF.SCHEMA + RT.SCHEMA)
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,sec_name,ig_mv,hy_mv) VALUES('777777','LINEAR CO','IG','Tech','LIN',70001,'LINEAR CO',5e6,0)")
    s.x("INSERT INTO issuer_fundamentals VALUES(70001,'LIN','LINEAR CO','2026-09-30','2026-11-01',2e9,1e8,5e8,1.5e9,1e9,1e8,5e8,1.5,10.0,5.0,0.25)")
    # Strictly linear spread curve: slope = 10 bp/yr across 2.0y -> 4.0y -> 6.0y (100, 120, 140 bp)
    brows = [
        ("2026-12-24", "LQD", "777777AA1", "LINEAR CO", "Tech", 99.0, 5.0, 5.0, 2.0, 2.0, 100.0, 0.0, 0, 0, "2024-01-01"),
        ("2026-12-24", "LQD", "777777BB2", "LINEAR CO", "Tech", 99.0, 5.2, 5.2, 4.0, 4.0, 120.0, 0.0, 0, 0, "2024-01-01"),
        ("2026-12-24", "LQD", "777777CC3", "LINEAR CO", "Tech", 99.0, 5.4, 5.4, 6.0, 6.0, 140.0, 0.0, 0, 0, "2024-01-01"),
    ]
    s.x("INSERT INTO bond_spread_hist VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", brows, many=True)
    tiers = [
        ("2026-12-24", "777777AA1", "777777", "LINEAR CO", "IG_BBB", 0, "LQD"),
        ("2026-12-24", "777777BB2", "777777", "LINEAR CO", "IG_BBB", 0, "LQD"),
        ("2026-12-24", "777777CC3", "777777", "LINEAR CO", "IG_BBB", 0, "LQD"),
    ]
    s.x("INSERT INTO bond_rating_tier VALUES(?,?,?,?,?,?,?)", tiers, many=True)
    cc = CD.single_name_credit_curves(s, min_bonds=3)
    tr = cc["all_curves"][0]["best_dv01_curve_trade"]
    assert tr is not None
    assert tr["net_curvature_roll_bp_yr"] == pytest.approx(0.0, abs=1e-6)
    assert tr["gross_notional_carry_roll_bp_yr"] == pytest.approx(tr["dv01_neutral_carry_roll_bp_yr"] / (1.0 + tr["cs01_ratio_front_per_back"]), abs=0.2)
    # Verify short-ETF borrow fee stress monotonically reduces OOS annualized return on production snapshot
    from pathlib import Path
    db_src = Path(__file__).parent.parent / "data" / "agentos.db"
    if db_src.exists():
        ps = Store(str(db_src))
        pf_frame = R.Frame(ps)
        cands = PF.gather_tradable_candidates(ps, include_catalog=True, include_trials=False)
        sel = [c for c in cands if c["spec"]["target"] == "ETF_HY_CURVE_FRONT_BROAD"][:1]
        r0 = PF.simulate_walkforward_portfolio(pf_frame, sel, short_etf_borrow_bp_yr=0.0, regime_throttle=False)["metrics"]["out_of_sample"]
        r50 = PF.simulate_walkforward_portfolio(pf_frame, sel, short_etf_borrow_bp_yr=50.0, regime_throttle=False)["metrics"]["out_of_sample"]
        assert r50["ann_ret_pct"] < r0["ann_ret_pct"]
        assert r50["ann_sharpe"] < r0["ann_sharpe"]


def test_trace_pricing_event_study_and_curve_backtest(tmp_path):
    """Offline test of FINRA TRACE bond history filtering, G-spread calculation, TMT refi event study, and curve backtest."""
    from agentos import credit_desk as CD, etf as E, fundamentals as FN, refdata as RF, trace_pricing as TP
    s = Store(str(tmp_path / "trace_test.db"))
    E.ensure_schema(s)
    s.executescript(C.SCHEMA + FN.SCHEMA + RF.SCHEMA + TP.SCHEMA)
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,sec_name,ig_mv,hy_mv) VALUES"
        "('111111','POS TMT CO','HY','Communications','PTMT',81001,'POS TMT CO',0,5e6),"
        "('222222','NEG TMT CO','HY','Communications','NTMT',81002,'NEG TMT CO',0,5e6)")
    s.x("INSERT INTO issuer_fundamentals VALUES"
        "(81001,'PTMT','POS TMT CO','2025-03-31','2025-05-01',5e9,2e8,5e8,4.5e9,1.2e9,3e8,4e8,3.75,4.0,2.0,0.08),"
        "(81002,'NTMT','NEG TMT CO','2025-03-31','2025-05-01',5e9,2e8,2e8,4.8e9,8e8,4e8,-3e8,6.00,2.0,1.0,-0.06)")
    s.x("INSERT INTO refi_events VALUES"
        "(81001,'PTMT','POS TMT CO','2025-06-15','8-K','2.03','acc1','debt_issuance_refi','https://sec/1'),"
        "(81002,'NTMT','NEG TMT CO','2025-06-15','8-K','2.03','acc2','debt_issuance_refi','https://sec/2')")
    # Daily TRACE rows across 2025-05-01 .. 2025-09-30: PTMT rallies +3 pts (-60 bp G-spread); NTMT drops -4 pts (+90 bp)
    dts = pd.bdate_range("2025-05-01", "2025-09-30")
    trows = []
    for d in dts:
        ds = str(d.date())
        frac = max(0.0, min(1.0, (d - pd.Timestamp("2025-06-15")).days / 60.0))
        trows.append(("111111AA1", ds, "PTMT1", 95.0 + 3.0 * frac, 7.0 - 0.6 * frac, 4.0, 300.0 - 60.0 * frac, "CA", "test"))
        trows.append(("111111BB2", ds, "PTMT2", 94.0 + 1.0 * frac, 7.4 - 0.2 * frac, 4.2, 320.0 - 20.0 * frac, "CA", "test"))
        trows.append(("222222AA1", ds, "NTMT1", 90.0 - 4.0 * frac, 9.0 + 0.9 * frac, 4.0, 500.0 + 90.0 * frac, "CA", "test"))
    s.x("INSERT INTO trace_bond_hist VALUES(?,?,?,?,?,?,?,?,?)", trows, many=True)
    ev = TP.trace_tmt_refi_event_study(s)
    assert ev["events_analyzed"] == 2
    assert ev["by_cohort"]["positive_fcf_leveraged_tmt"]["mean_post_60d_gsp_bp"] < 0
    assert ev["by_cohort"]["negative_fcf_tmt"]["mean_post_60d_gsp_bp"] > 0
    bt = TP.trace_single_name_curve_backtest(s, [
        {"ticker": "PTMT", "cls": "HY", "segment": "2s5s", "direction": "steepener (long front / short back)",
         "front_cusip": "111111AA1", "back_cusip": "111111BB2", "cs01_ratio": 2.0}
    ])
    assert bt["pairs_tested"] == 1 and bt["results"][0]["net_sharpe_on_gross"] > 0


def test_rolling_perturbation_leakage_and_dynamic_tenor_rolled_trace(tmp_path):
    """Verify (1) rolling-date perturbation leakage check across multiple cutoffs (0.0 drift prior to each cutoff)
    and (2) dynamic monthly tenor-rolled TRACE curve backtest rolls across CUSIPs with zero tenor drift."""
    from agentos import etf as E, fundamentals as FN, portfolio as PF, refdata as RF, trace_pricing as TP
    # 1. Dynamic tenor-rolled TRACE backtest across a 3-bond ladder (2023 matured -> 2026 -> 2030)
    s = Store(str(tmp_path / "dyn_roll.db"))
    E.ensure_schema(s)
    s.executescript(C.SCHEMA + FN.SCHEMA + RF.SCHEMA + TP.SCHEMA)
    # Seed maturities via nport_hold (2023-06-01, 2026-06-01, 2030-06-01)
    s.x("INSERT INTO nport_hold VALUES"
        "('HYG','2021-01-31','1248EPAA1',NULL,NULL,'TEST','23s',1000,1000,0.5,'2023-06-01',5.0,'DBT','CORP'),"
        "('HYG','2021-01-31','1248EPBB2',NULL,NULL,'TEST','26s',1000,1000,0.5,'2026-06-01',5.5,'DBT','CORP'),"
        "('HYG','2021-01-31','1248EPCC3',NULL,NULL,'TEST','30s',1000,1000,0.5,'2030-06-01',6.0,'DBT','CORP')")
    dts = pd.bdate_range("2021-01-04", "2024-06-28")
    trows = []
    for i, d in enumerate(dts):
        ds = str(d.date())
        if d <= pd.Timestamp("2023-05-15"):
            trows.append(("1248EPAA1", ds, "T23", 100.0 + 0.002 * i, 5.0, 2.0, 300.0, "CA", "test"))
        trows.append(("1248EPBB2", ds, "T26", 99.0 + 0.001 * i, 5.5, 2.5, 300.0, "CA", "test"))
        trows.append(("1248EPCC3", ds, "T30", 98.0 + 0.0005 * i, 6.0, 2.8, 320.0, "CA", "test"))
    s.x("INSERT INTO trace_bond_hist VALUES(?,?,?,?,?,?,?,?,?)", trows, many=True)
    dyn = TP.trace_dynamic_tenor_rolled_curve_backtest(
        s, issuers=[{"ticker": "TEST", "cusip6": "1248EP", "cls": "HY"}], round_trip_tc_bp=40.0
    )
    assert dyn["issuers_tested"] == 1
    row = dyn["by_issuer"][0]
    assert row["rolls_executed"] >= 1 and row["unique_cusips_traded"] == 3
    assert 1.0 <= row["mean_front_ttm_yr"] <= 4.0 and 4.5 <= row["mean_back_ttm_yr"] <= 9.5

    # 2. Rolling-cutoff perturbation check on production snapshot (2019-01-01, 2021-01-01, 2023-01-01)
    from pathlib import Path
    db_src = Path(__file__).parent.parent / "data" / "agentos.db"
    if db_src.exists():
        ps = Store(str(db_src))
        f_base = R.Frame(ps)
        spec = {"target": "DGS2", "horizon": 20, "feature": "DGS2", "transform": "change", "window": 60, "direction": 1, "regime": None}
        r_base, _ = R.daily_mtm_returns(f_base, spec, sample="all")
        for cut_s in ("2019-01-01", "2021-01-01", "2023-01-01"):
            cut_ts = pd.Timestamp(cut_s)
            f_pert = R.Frame(ps)
            f_pert.w = f_pert.w.copy()
            f_pert.w.loc[cut_ts:] = f_pert.w.loc[cut_ts:] * 0.5 + 3.0
            r_pert, _ = R.daily_mtm_returns(f_pert, spec, sample="all")
            emb = cut_ts - pd.tseries.offsets.BDay(2)
            diff = (r_base.loc[:emb] - r_pert.loc[:emb]).abs().max()
            assert float(diff) == 0.0


# ----------------------------------------------------------------------------- Code-audit regression & reproducibility tests
def test_weekend_fred_preservation_exact_par_convexity_and_is_only_redundancy(env):
    """Regression suite for C3/C4/C5/M1/M2/M3: weekend FRED ffill, exact par convexity,
    strictly-IS redundancy, h+1 embargo, and regime-filtered daily MTM flat positions."""
    _, f = env
    # C4: Saturday-dated ICSA & weekend quarter-start DRTSCILM preserved across business days
    assert int(f.w["ICSA"].notna().sum()) > 1000
    assert int(f.w.loc["2023-01-01":"2023-12-31", "DRTSCILM"].notna().sum()) >= 240

    # M2: Exact semi-annual par-bond convexity matches finite-difference d2P/dy2 (30Y at 5% = 352.1, not proxy 254.3)
    c30 = float(R._par_convexity(pd.Series([5.0]), 30.0, 16.5).iloc[0])
    def _par_px(y_val, c_val=0.05, T=30.0):
        n = int(2 * T)
        return sum((c_val / 2.0) / ((1.0 + y_val / 2.0) ** k) for k in range(1, n + 1)) + 1.0 / ((1.0 + y_val / 2.0) ** n)
    eps = 1e-4
    c30_fd = (_par_px(0.05 + eps) - 2.0 * _par_px(0.05) + _par_px(0.05 - eps)) / (eps ** 2)
    assert c30 == pytest.approx(c30_fd, rel=1e-3)
    assert c30 > 345.0

    # M1: Strict h+1 BDay embargo (last IS label t+h strictly < cut)
    _, cut = f.split(GOOD)
    st_is = R.backtest(f, GOOD, "is")
    assert pd.Timestamp(st_is["end"]) + pd.tseries.offsets.BDay(GOOD["horizon"]) < cut

    # C5: redundancy() and same_signal() are strictly in-sample (perturbing post-2021 OOS produces 0.0 change)
    alt = {**GOOD, "window": 120}
    r_clean = R.redundancy(f, GOOD, [alt])
    w_orig = f.w.copy()
    try:
        f.w.loc[cut:] = f.w.loc[cut:] * -3.0 + 7.5
        assert R.redundancy(f, GOOD, [alt]) == r_clean
        assert R.same_signal(f, GOOD, [{**GOOD, "direction": 1}]) is not None
    finally:
        f.w = w_orig

    # M3: Regime-filtered daily_mtm_returns holds flat 0.0 outside active regime instead of collapsing to empty NaN
    reg_spec = {**GOOD, "horizon": 20, "regime": {"feature": "VIXCLS", "transform": "level_z", "window": 60, "op": ">", "threshold": 0.5}}
    r_reg, _ = R.daily_mtm_returns(f, reg_spec, sample="oos")
    assert len(r_reg) > 500


def test_contemporaneous_hy_beta_borrow_adjusted_sleeves_and_recommendations(env):
    """Regression suite for C1 & M4: contemporaneous forward HY beta, borrow-adjusted sleeve metrics,
    and populated oos_2x_tc_sharpe in recommendations."""
    from agentos import portfolio as PF, recommendations as REC
    s, f = env
    rep = PF.portfolio_report(s, f, include_catalog=True, include_trials=False, base_short_etf_borrow_bp_yr=50.0)
    # Borrow-adjusted individual short-ETF sleeves strictly lower than gross-of-borrow IS Sharpe
    for sl in rep["selected_sleeves"]:
        if sl.get("has_short_credit_etf"):
            assert sl["is_mtm_sharpe"] < sl["is_mtm_sharpe_gross_borrow"]
    # Verify recommendations populates non-null oos_2x_tc_sharpe from 2.0x_tc_50bp_borrow
    recs = REC.generate_desk_recommendations(s, f)
    erc_rec = [r for r in recs["recommendations"] if r["archetype"] == "MACRO_RATES_BOX_ERC"][0]
    assert erc_rec["proof_card"]["oos_2x_tc_sharpe"] is not None
    # Verify C1 contemporaneous daily HY beta on production DB if present
    from pathlib import Path
    db_src = Path(__file__).parent.parent / "data" / "agentos.db"
    if db_src.exists():
        ps = Store(str(db_src))
        prep = PF.portfolio_report(ps, R.Frame(ps))
        cp = prep["composite_performance"]
        # Contemporaneous daily HY beta is materially > 0.08 (not lag-1 noise 0.029)
        assert cp["oos_hy_xs_beta"] is not None and cp["oos_hy_xs_beta"] >= 0.08
        assert cp["oos_hy_xs_beta_weekly"] is not None and cp["oos_hy_xs_beta_weekly"] >= 0.12


def test_trace_funded_coupon_carry_month_boundary_and_pre_filing_anchor(tmp_path):
    """Regression suite for C2 & M6: contractual coupon carry (no pull-to-par double-count),
    lagged SOFR financing deduction, preserved month-boundary returns, and [-10, 0] event anchor."""
    from agentos import etf as E, fundamentals as FN, refdata as RF, trace_pricing as TP
    s = Store(str(tmp_path / "trace_c2.db"))
    E.ensure_schema(s)
    s.executescript(C.SCHEMA + FN.SCHEMA + RF.SCHEMA + TP.SCHEMA)
    # Seed 2 bonds with known 5.0% coupons, flat prices at 90.0 (front) & 95.0 (back), and 5.0% SOFR
    s.x("INSERT INTO nport_hold VALUES"
        "('HYG','2021-01-31','999999AA1',NULL,NULL,'TEST','24s',1000,900,0.5,'2024-06-01',5.0,'DBT','CORP'),"
        "('HYG','2021-01-31','999999BB2',NULL,NULL,'TEST','29s',1000,950,0.5,'2029-06-01',5.0,'DBT','CORP')")
    dts = pd.bdate_range("2021-01-04", "2022-03-31")
    trows, srows = [], []
    for d in dts:
        ds = str(d.date())
        # Flat prices with high 10% YTM (discount bond) -> true return is coupon/price (5/90=5.56%), NOT 10% YTM!
        trows.append(("999999AA1", ds, "T24", 90.0, 10.0, 4.0, 600.0, "CA", "test"))
        trows.append(("999999BB2", ds, "T29", 95.0, 7.0, 4.2, 280.0, "CA", "test"))
        srows.append(("SOFR", ds, 5.0))
    s.x("INSERT INTO trace_bond_hist VALUES(?,?,?,?,?,?,?,?,?)", trows, many=True)
    s.x("INSERT INTO series VALUES(?,?,?)", srows, many=True)
    bt_funded = TP.trace_single_name_curve_backtest(s, [
        {"ticker": "TEST", "cls": "HY", "segment": "2s5s", "direction": "steepener (long front / short back)",
         "front_cusip": "999999AA1", "back_cusip": "999999BB2", "cs01_ratio": 2.0}
    ], round_trip_tc_bp=0.0)
    # Excess front carry = 5/90 - 5% = +0.556%, excess back = 5/95 - 5% = +0.263% -> steepener = (2*0.556 - 0.263)/3 = +0.28%/yr
    # (Old buggy code double-counted 10% YTM & skipped 5% SOFR -> +4.3%/yr!)
    assert abs(bt_funded["results"][0]["net_ann_ret_pct_on_gross"] - 0.28) < 0.15

    # M6: Post-filing print (dt+2) MUST NOT be chosen as pre-filing anchor ev_obs
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,sec_name,ig_mv,hy_mv) VALUES('999999','TEST','HY','Tech','TST',77777,'TEST',0,5e6)")
    s.x("INSERT INTO issuer_fundamentals VALUES(77777,'TST','TEST','2021-03-31','2021-05-01',5e9,2e8,5e8,4.5e9,1.2e9,3e8,4e8,3.75,4.0,2.0,0.08)")
    s.x("INSERT INTO refi_events VALUES(77777,'TST','TEST','2021-06-15','8-K','2.03','acc-m6','debt_issuance_refi','https://sec')")
    # Jump price on 2021-06-17 (dt+2) to 100.0; pre_20d_pts MUST stay 0.0 (not +10.0)
    s.x("UPDATE trace_bond_hist SET price=100.0 WHERE cusip='999999AA1' AND trade_date >= '2021-06-17'")
    ev = TP.trace_tmt_refi_event_study(s)
    assert ev["events_analyzed"] == 1
    assert ev["recent_events"][0]["pre_20d_pts"] == pytest.approx(0.0)


def test_xbrl_no_double_count_strict_fcf_bsm_residual_and_same_bond_distress(tmp_path):
    """Regression suite for C6, M7 & Minor #4."""
    from agentos import cross_sectional as CS, etf as E, fundamentals as FN, refdata as RF
    sample = {
        "cik": 99920, "entityName": "CLEAN GAAP CO",
        "facts": {"us-gaap": {
            "LongTermDebt": {"units": {"USD": [{"end": "2025-12-31", "filed": "2026-02-01", "form": "10-K", "val": 1000e6}]}},
            "LongTermDebtCurrent": {"units": {"USD": [{"end": "2025-12-31", "filed": "2026-02-01", "form": "10-K", "val": 200e6}]}},
            "CashCashEquivalentsAndShortTermInvestments": {"units": {"USD": [{"end": "2025-12-31", "filed": "2026-02-01", "form": "10-K", "val": 300e6}]}},
            "ShortTermInvestments": {"units": {"USD": [{"end": "2025-12-31", "filed": "2026-02-01", "form": "10-K", "val": 100e6}]}},
            "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [{"start": "2025-01-01", "end": "2025-12-31", "filed": "2026-02-01", "form": "10-K", "val": 400e6}]}},
        }},
    }
    rows = FN.parse_companyfacts(json.dumps(sample).encode(), 99920, ticker="CGP")
    assert len(rows) == 1
    row = rows[0]
    # Cash must be 300M (not 300M + 100M = 400M double-counted); ltm_fcf must be None when CapEx missing
    assert row[7] == pytest.approx(300e6)
    assert row[11] is None

    # M7: Clamped extreme BSM input must report converged=False
    bad_bsm = CS.solve_merton_bsm(1e6, 5.0, 1e10, r=0.04, T=1.0)
    assert bad_bsm is not None and bad_bsm["converged"] is False

    # Minor #4: Low price on tight bond + wide spread on par bond (different bonds) must NOT trigger mkt_distressed
    s = Store(str(tmp_path / "same_bond.db"))
    E.ensure_schema(s)
    s.executescript(C.SCHEMA + FN.SCHEMA + RF.SCHEMA)
    s.x("INSERT INTO issuer_ref(cusip6,name,cls,sector,ticker,cik,sec_name,ig_mv,hy_mv) VALUES('444444','MIXED CO','IG','Tech','MXD',44444,'MIXED CO',5e6,0)")
    s.x("INSERT INTO issuer_fundamentals VALUES(44444,'MXD','MIXED CO','2026-09-30','2026-11-01',2e9,1e8,5e8,1.5e9,1e9,1e8,5e8,1.5,10.0,5.0,0.25)")
    s.x("INSERT INTO bond_spread_hist VALUES"
        "('2026-12-24','LQD','444444AA1','MIXED CO','Tech',65.0,5.5,5.5,14.0,14.0,120.0,0.0,0,0,'2020-01-01'),"
        "('2026-12-24','HYG','444444BB2','MIXED CO','Tech',96.0,9.5,9.5,4.0,4.0,550.0,0.0,0,0,'2024-01-01')")
    vt = A.value_trap_audit(s, "MXD")
    assert vt["value_trap_risk"] == "LOW"


def test_rates_1w_1m_deltas_spreads_analytics_and_store_wal(env, tmp_path, monkeypatch):
    """Test calendar-aligned 1W/1M deltas in rates.funding_and_curve, /api/spreads-analytics, and WAL Store audit."""
    import concurrent.futures as cf
    from agentos import rates as RT
    s_wal = Store(str(tmp_path / "wal.db"))
    with pytest.raises(ValueError):
        s_wal.table_columns("series; DROP TABLE audit")
    # Concurrent threaded audit writes maintain 100% intact SHA-256 chain
    with cf.ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda i: s_wal.audit("r_conc", "a", "k", {"i": i}), range(20)))
    assert s_wal.verify_audit_chain()["valid"] is True and s_wal.verify_audit_chain()["checked"] == 20

    # 1W/1M deltas on daily & weekly series
    dts_d = pd.bdate_range("2026-10-01", "2026-12-30")
    s_wal.x("INSERT INTO series VALUES(?,?,?)", [("SOFR", str(d.date()), 4.0 + 0.01 * i) for i, d in enumerate(dts_d)], many=True)
    dts_w = pd.date_range("2026-09-02", "2026-12-16", freq="W-WED")
    s_wal.x("INSERT INTO series VALUES(?,?,?)", [("PD_HY_CORP", str(d.date()), 1000.0 + 100.0 * i) for i, d in enumerate(dts_w)], many=True)
    fc = RT.funding_and_curve(s_wal)
    assert fc["primary_dealer_inventory_mm"]["PD_HY_CORP"]["chg_1w"] == pytest.approx(100.0)
    assert fc["primary_dealer_inventory_mm"]["PD_HY_CORP"]["chg_1m"] == pytest.approx(400.0)
    assert fc["funding"]["SOFR"]["chg_1w"] is not None and fc["funding"]["SOFR"]["chg_1m"] is not None

    # /api/spreads-analytics returns 200 with structured payload
    s, _ = env
    monkeypatch.setenv("AGENTOS_DB", s.db.execute("PRAGMA database_list").fetchone()[2])
    monkeypatch.delenv("AGENTOS_API_TOKENS", raising=False)
    import importlib
    from fastapi.testclient import TestClient
    import agentos.api as api
    importlib.reload(api)
    c = TestClient(api.app, base_url="http://localhost")
    resp = c.get("/api/spreads-analytics")
    assert resp.status_code == 200
    body = resp.json()
    assert {"months", "monthly_by_rating", "series", "macro_mispriced", "bond_mispriced", "pending_memos"} <= set(body.keys())









