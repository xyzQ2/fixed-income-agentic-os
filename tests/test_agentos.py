"""Offline tests: data snapshots + scripted (replay) LLM. Run: python -m pytest -q"""
import json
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
    ag = researcher_agent(s, llm, f, "r1", max_submissions=2)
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
    monkeypatch.setattr(R, "walk_forward", lambda *a, **k: {"folds": 5, "pooled_t": 3.0, "pct_folds_positive": 1.0})  # mechanics only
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
    s.x("INSERT INTO etf_hold VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows, many=True)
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
