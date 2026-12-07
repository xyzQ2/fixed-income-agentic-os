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
