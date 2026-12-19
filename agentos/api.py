"""FastAPI service: trigger cycles (background), browse trace, KG, trials, signals; human approval gate."""
import json, os, threading, time, uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import research as R
from .agents import agency_report, build_trade_memo, live_signals, market_snapshot, run_cycle, theme_pressure, value_trap_audit
from .llm import LLM
from .store import Store, now

DB = os.environ.get("AGENTOS_DB", str(Path(__file__).parent.parent / "data" / "agentos.db"))
DB_URL = os.environ.get("AGENTOS_DB_URL")
if DB_URL and DB_URL.startswith("postgresql"):
    from .storage_pg import PostgresStore
    store = PostgresStore(DB_URL)
else:
    store = Store(DB)
app = FastAPI(title="Fixed-Income Agentic OS")
# Reject requests addressed to any other host name: blocks DNS-rebinding pages from driving the local API.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=os.environ.get("AGENTOS_ALLOWED_HOSTS", "127.0.0.1,localhost").split(","))


def _rbac_tokens():
    """Parse optional AGENTOS_API_TOKENS='tok1:alice:admin,tok2:bob:reviewer,tok3:carol:viewer'."""
    raw = os.environ.get("AGENTOS_API_TOKENS", "").strip()
    out = {}
    for part in raw.split(","):
        bits = [b.strip() for b in part.split(":")]
        if len(bits) == 3 and bits[0]:
            out[bits[0]] = {"user": bits[1], "role": bits[2].lower()}
    return out


@app.middleware("http")
async def security_middleware(request, call_next):
    """Enforce same-site JSON writes + optional RBAC bearer token auth when AGENTOS_API_TOKENS is configured."""
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        json_body = request.headers.get("content-type", "").split(";")[0].strip().lower() == "application/json"
        if not json_body or request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "writes must be same-site JSON requests"}, status_code=403)
    tokens = _rbac_tokens()
    if tokens and request.url.path.startswith("/api/"):
        auth = request.headers.get("authorization", "")
        tok = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        ident = tokens.get(tok)
        if not ident:
            return JSONResponse({"detail": "valid Bearer token required"}, status_code=401)
        role = ident["role"]
        path = request.url.path
        if request.method != "GET":
            if path == "/api/cycle" and role != "admin":
                return JSONResponse({"detail": "admin role required to start research cycles"}, status_code=403)
            if role not in ("reviewer", "admin"):
                return JSONResponse({"detail": "reviewer or admin role required for write actions"}, status_code=403)
        request.state.user = ident["user"]
        request.state.role = role
    return await call_next(request)


app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
cycle_lock = threading.Lock()  # one research cycle at a time


class CycleReq(BaseModel):
    submissions: int = 3
    docs: int = 60
    ingest: bool = True
    offline: bool = False
    pod: bool = False


class Review(BaseModel):
    reviewer: str = Field(max_length=120)
    decision: str  # approve | reject
    note: str = Field("", max_length=4000)


def _start(req: CycleReq):
    if not cycle_lock.acquire(blocking=False):
        raise HTTPException(409, "a cycle is already running")
    run_id = uuid.uuid4().hex[:10]
    store.x("INSERT INTO runs(id,kind,status,started) VALUES(?,?,?,?)", (run_id, "cycle", "queued", now()))

    def go():
        try:
            run_cycle(store, LLM(), run_id, max(1, min(req.submissions, 10)), max(0, min(req.docs, 200)), req.ingest, req.offline, pod=req.pod)
        finally:
            cycle_lock.release()

    threading.Thread(target=go, daemon=True).start()
    return run_id


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/api/cycle")
def cycle(req: CycleReq):
    return {"run_id": _start(req)}


@app.get("/api/runs")
def runs():
    return store.q("SELECT id, kind, status, started, finished, usage FROM runs ORDER BY started DESC LIMIT 50")


@app.get("/api/runs/{run_id}")
def run(run_id: str):
    r = store.q("SELECT * FROM runs WHERE id=?", (run_id,))
    if not r:
        raise HTTPException(404)
    return r[0]


@app.get("/api/audit")
def audit(run_id: str, after: int = 0):
    return [{**r, "payload": json.loads(r["payload"])} for r in
            store.q("SELECT * FROM audit WHERE run_id=? AND id>? ORDER BY id LIMIT 500", (run_id, after))]


@app.get("/api/agency")
def agency(run_id: str | None = None):
    return agency_report(store, run_id)


@app.get("/api/trials")
def trials(status: str | None = None):
    sql = "SELECT * FROM trials" + (" WHERE status=?" if status else " WHERE kind='submitted'") + " ORDER BY id DESC LIMIT 200"
    rows = store.q(sql, (status,) if status else ())
    for r in rows:
        for k in ("spec", "is_stats", "oos_stats", "verdict"):
            r[k] = json.loads(r[k]) if r[k] else None
    return {"distinct_specs_tested": store.q("SELECT count(DISTINCT spec_hash) n FROM trials")[0]["n"], "trials": rows}


@app.post("/api/trials/{trial_id}/review")
def review(trial_id: int, rv: Review):
    """Human gate: only a named reviewer can move pending_approval -> approved/rejected_by_human."""
    if rv.decision not in ("approve", "reject") or not rv.reviewer.strip():
        raise HTTPException(422, "decision must be approve|reject and reviewer is required")
    if rv.decision == "reject" and not rv.note.strip():
        raise HTTPException(422, "a rejection needs a note")
    status = "approved" if rv.decision == "approve" else "rejected_by_human"
    # compare-and-set: of two simultaneous reviews exactly one wins; the other gets 409
    if not store.update("UPDATE trials SET status=?, reviewer=? WHERE id=? AND status='pending_approval'",
                        (status, f"{rv.reviewer.strip()} @ {now()}: {rv.note}", trial_id)):
        t = store.q("SELECT status FROM trials WHERE id=?", (trial_id,))
        if not t:
            raise HTTPException(404)
        raise HTTPException(409, f"trial is {t[0]['status']}, not pending_approval")
    store.audit("human", rv.reviewer, "review", {"trial_id": trial_id, "status": status, "note": rv.note})
    return {"trial_id": trial_id, "status": status}


class RevokeReq(BaseModel):
    reviewer: str = Field(max_length=120)
    reason: str = Field(max_length=4000)


@app.post("/api/trials/{trial_id}/revoke")
def revoke(trial_id: int, req: RevokeReq):
    """Revocable approval gate: moves an approved signal -> revoked with named reviewer & mandatory reason."""
    if not req.reviewer.strip() or not req.reason.strip():
        raise HTTPException(422, "reviewer and reason are required to revoke an approval")
    if not store.update("UPDATE trials SET status='revoked', reviewer=? WHERE id=? AND status='approved'",
                        (f"REVOKED by {req.reviewer.strip()} @ {now()}: {req.reason}", trial_id)):
        t = store.q("SELECT status FROM trials WHERE id=?", (trial_id,))
        if not t:
            raise HTTPException(404)
        raise HTTPException(409, f"trial is {t[0]['status']}, not approved")
    store.audit("human", req.reviewer, "revoke", {"trial_id": trial_id, "reason": req.reason})
    return {"trial_id": trial_id, "status": "revoked"}


@app.get("/api/audit/verify")
def verify_audit():
    return store.verify_audit_chain()


@app.get("/api/memos")
def list_memos(status: str | None = None):
    sql = "SELECT * FROM trade_memos" + (" WHERE status=?" if status else "") + " ORDER BY id DESC LIMIT 100"
    rows = store.q(sql, (status,) if status else ())
    for r in rows:
        for k in ("legs", "entry_exit", "proof_card", "catalyst_audit"):
            r[k] = json.loads(r[k]) if isinstance(r.get(k), str) and r[k] else r.get(k)
    return {"memos": rows}


class MemoBuildReq(BaseModel):
    trial_id: int
    catalyst_query: str | None = None


@app.post("/api/memos")
def create_memo(req: MemoBuildReq):
    try:
        return build_trade_memo(store, R.Frame(store), req.trial_id, catalyst_query=req.catalyst_query)
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.post("/api/memos/{memo_id}/review")
def review_memo(memo_id: int, rv: Review):
    if rv.decision not in ("approve", "reject") or not rv.reviewer.strip():
        raise HTTPException(422, "decision must be approve|reject and reviewer is required")
    if rv.decision == "reject" and not rv.note.strip():
        raise HTTPException(422, "a rejection needs a note")
    status = "approved" if rv.decision == "approve" else "rejected_by_human"
    if not store.update("UPDATE trade_memos SET status=?, reviewer=? WHERE id=? AND status='pending_approval'",
                        (status, f"{rv.reviewer.strip()} @ {now()}: {rv.note}", memo_id)):
        m = store.q("SELECT status FROM trade_memos WHERE id=?", (memo_id,))
        if not m:
            raise HTTPException(404)
        raise HTTPException(409, f"memo is {m[0]['status']}, not pending_approval")
    store.audit("human", rv.reviewer, "memo_review", {"memo_id": memo_id, "status": status, "note": rv.note})
    return {"memo_id": memo_id, "status": status}


@app.get("/api/value-trap")
def value_trap(query: str):
    return value_trap_audit(store, query)


@app.get("/api/kg")
def kg(center: str | None = None, limit: int = 400, as_of: str = "9999"):
    """as_of (ISO date or time): only links the system already knew then, i.e. known_time <= as_of."""
    limit = max(1, min(limit, 2000))
    if center:
        edges = store.q("SELECT * FROM edges WHERE (src=? OR dst=?) AND known_time<=? LIMIT ?", (center, center, as_of, limit))
    else:
        edges = store.q("SELECT * FROM edges WHERE known_time<=? ORDER BY known_time DESC LIMIT ?", (as_of, limit))
    ids = {e["src"] for e in edges} | {e["dst"] for e in edges}
    nodes = [n for n in store.q("SELECT * FROM nodes") if n["id"] in ids]
    return {"nodes": [{**n, "props": json.loads(n["props"] or "{}")} for n in nodes], "edges": edges}


@app.get("/api/signals")
def signals():
    f = R.Frame(store)
    return {"signals": live_signals(store, f), "market": market_snapshot(f), "theme_pressure_14d": theme_pressure(store, 14)}


@app.get("/api/credit/{section}")
def credit(section: str, fund: str | None = None, query: str | None = None):
    from .credit import credit_intel
    try:
        return credit_intel(store, section, fund, query)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/series/{sid}")
def series(sid: str, start: str = "2015-01-01"):
    return store.q("SELECT date, value FROM series WHERE sid=? AND date>=? ORDER BY date", (sid, start))


def _scheduler(minutes):
    while True:  # autonomy: cycles fire on a timer with no human prompt
        time.sleep(minutes * 60)
        try:
            _start(CycleReq())
        except HTTPException:
            pass


if os.environ.get("AGENTOS_SCHEDULE_MIN"):
    threading.Thread(target=_scheduler, args=(float(os.environ["AGENTOS_SCHEDULE_MIN"]),), daemon=True).start()
