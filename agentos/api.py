"""FastAPI service: trigger cycles (background), browse trace, KG, trials, signals; human approval gate."""
import hmac, json, os, threading, time, uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import research as R
from .agents import (agency_report, build_trade_memo, ledger_summary, live_signals, market_snapshot,
                     record_live_ledger, run_cycle, theme_pressure, value_trap_audit)
from .llm import LLM
from .store import Store, now

DB = os.environ.get("AGENTOS_DB", str(Path(__file__).parent.parent / "data" / "agentos.db"))
DB_URL = os.environ.get("AGENTOS_DB_URL")
if DB_URL and DB_URL.startswith("postgresql"):
    from .storage_pg import PostgresStore
    store = PostgresStore(DB_URL)
else:
    store = Store(DB)
store.recover_orphaned_runs()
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


def _match_token(tokens, presented):
    """Constant-time token comparison across configured RBAC tokens."""
    if not presented:
        return None
    matched = None
    for secret, ident in tokens.items():
        if hmac.compare_digest(secret.encode("utf-8"), presented.encode("utf-8")):
            matched = ident
    return matched


def _resolve_actor(request: Request, submitted_reviewer: str):
    """Bind audit actor identity to authenticated RBAC principal when RBAC is enabled (prevents spoofing)."""
    authed = getattr(request.state, "user", None)
    supplied = (submitted_reviewer or "").strip()
    if authed:
        if supplied and supplied != authed:
            raise HTTPException(403, f"reviewer '{supplied}' does not match authenticated user '{authed}'")
        return authed
    if not supplied:
        raise HTTPException(422, "reviewer is required")
    return supplied


@app.middleware("http")
async def security_middleware(request, call_next):
    """Enforce same-site JSON writes + optional RBAC bearer token auth + security headers."""
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        json_body = request.headers.get("content-type", "").split(";")[0].strip().lower() == "application/json"
        if not json_body or request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "writes must be same-site JSON requests"}, status_code=403)
    tokens = _rbac_tokens()
    if tokens and request.url.path.startswith("/api/"):
        auth = request.headers.get("authorization", "")
        tok = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        ident = _match_token(tokens, tok)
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
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
cycle_lock = threading.Lock()  # one research cycle at a time


class CycleReq(BaseModel):
    submissions: int = 3
    docs: int = 60
    ingest: bool = True
    offline: bool = False
    pod: bool = False


class Review(BaseModel):
    reviewer: str = Field("", max_length=120)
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
def review(trial_id: int, rv: Review, request: Request):
    """Human gate: only a named reviewer can move pending_approval -> approved/rejected_by_human."""
    actor = _resolve_actor(request, rv.reviewer)
    if rv.decision not in ("approve", "reject"):
        raise HTTPException(422, "decision must be approve|reject")
    if rv.decision == "reject" and not rv.note.strip():
        raise HTTPException(422, "a rejection needs a note")
    status = "approved" if rv.decision == "approve" else "rejected_by_human"
    # compare-and-set: of two simultaneous reviews exactly one wins; the other gets 409
    if not store.update("UPDATE trials SET status=?, reviewer=? WHERE id=? AND status='pending_approval'",
                        (status, f"{actor} @ {now()}: {rv.note}", trial_id)):
        t = store.q("SELECT status FROM trials WHERE id=?", (trial_id,))
        if not t:
            raise HTTPException(404)
        raise HTTPException(409, f"trial is {t[0]['status']}, not pending_approval")
    store.audit("human", actor, "review", {"trial_id": trial_id, "status": status, "note": rv.note})
    return {"trial_id": trial_id, "status": status, "reviewer": actor}


class RevokeReq(BaseModel):
    reviewer: str = Field("", max_length=120)
    reason: str = Field(max_length=4000)


@app.post("/api/trials/{trial_id}/revoke")
def revoke(trial_id: int, req: RevokeReq, request: Request):
    """Revocable approval gate: moves an approved signal -> revoked with named reviewer & mandatory reason."""
    actor = _resolve_actor(request, req.reviewer)
    if not req.reason.strip():
        raise HTTPException(422, "reason is required to revoke an approval")
    if not store.update("UPDATE trials SET status='revoked', reviewer=? WHERE id=? AND status='approved'",
                        (f"REVOKED by {actor} @ {now()}: {req.reason}", trial_id)):
        t = store.q("SELECT status FROM trials WHERE id=?", (trial_id,))
        if not t:
            raise HTTPException(404)
        raise HTTPException(409, f"trial is {t[0]['status']}, not approved")
    store.audit("human", actor, "revoke", {"trial_id": trial_id, "reason": req.reason})
    return {"trial_id": trial_id, "status": "revoked", "reviewer": actor}


@app.get("/api/audit/verify")
def verify_audit():
    return store.verify_audit_chain()


@app.get("/api/ledger")
def get_ledger(limit: int = 100):
    return ledger_summary(store, limit=max(1, min(limit, 500)))


@app.post("/api/ledger/mark")
def mark_ledger():
    res = record_live_ledger(store, R.Frame(store))
    return {**res, **ledger_summary(store, limit=50)}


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
def review_memo(memo_id: int, rv: Review, request: Request):
    actor = _resolve_actor(request, rv.reviewer)
    if rv.decision not in ("approve", "reject"):
        raise HTTPException(422, "decision must be approve|reject")
    if rv.decision == "reject" and not rv.note.strip():
        raise HTTPException(422, "a rejection needs a note")
    status = "approved" if rv.decision == "approve" else "rejected_by_human"
    if not store.update("UPDATE trade_memos SET status=?, reviewer=? WHERE id=? AND status='pending_approval'",
                        (status, f"{actor} @ {now()}: {rv.note}", memo_id)):
        m = store.q("SELECT status FROM trade_memos WHERE id=?", (memo_id,))
        if not m:
            raise HTTPException(404)
        raise HTTPException(409, f"memo is {m[0]['status']}, not pending_approval")
    store.audit("human", actor, "memo_review", {"memo_id": memo_id, "status": status, "note": rv.note})
    return {"memo_id": memo_id, "status": status, "reviewer": actor}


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
    return {"signals": live_signals(store, f), "market": market_snapshot(f),
            "theme_pressure_14d": theme_pressure(store, 14), "regime": R.regime_summary(f)}


@app.get("/api/regimes")
def regimes():
    return R.regime_summary(R.Frame(store))


@app.get("/api/portfolio")
def portfolio(include_catalog: bool = True, regime_throttle: bool = False, target_vol_bp: float = 400.0):
    from .portfolio import portfolio_report
    return portfolio_report(
        store, R.Frame(store),
        include_catalog=include_catalog,
        regime_throttle=regime_throttle,
        target_vol_bp=max(100.0, min(target_vol_bp, 1200.0)),
    )


@app.get("/api/credit-desk")
def credit_desk(sector: str | None = None, limit: int = 30):
    from . import credit_desk as CD, trace_pricing as TP
    return {
        "single_name_curves": CD.single_name_credit_curves(store, sector=sector, limit=max(5, min(limit, 100))),
        "tmt_refi_rv": CD.tmt_refi_rv_screen(store),
        "tmt_refi_event_study": CD.tmt_refi_event_study(store),
        "nport_bond_refi_study": CD.nport_bond_refi_event_study(store),
        "trace_tmt_refi_study": TP.trace_tmt_refi_event_study(store),
    }


@app.get("/api/trace-studies")
def trace_studies():
    from . import trace_pricing as TP
    return {
        "trace_tmt_refi_study": TP.trace_tmt_refi_event_study(store),
        "trace_dynamic_tenor_rolled_curves": TP.trace_dynamic_tenor_rolled_curve_backtest(store),
        "trace_curve_backtest_fixed_ref": TP.trace_single_name_curve_backtest(store, TP.default_curve_pairs(store)),
    }


@app.get("/api/recommendations")
def recommendations(max_curves: int = 3, max_tmt: int = 2):
    from .recommendations import generate_desk_recommendations
    return generate_desk_recommendations(store, R.Frame(store), max_curves=max(1, min(max_curves, 10)),
                                         max_tmt=max(1, min(max_tmt, 10)))


@app.post("/api/recommendations/sync")
def sync_recommendations(request: Request):
    from .recommendations import sync_desk_trade_memos
    actor = _resolve_actor(request, "desk_engine")
    res = sync_desk_trade_memos(store, R.Frame(store), run_id=f"sync:{actor}")
    store.audit("human", actor, "sync_recommendations", {"memos_queued": res["memos_queued"], "superseded": res["superseded_duplicates"]})
    return res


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


@app.get("/api/spreads-analytics")
def spreads_analytics():
    """Monthly credit spreads by rating + HY overall, interactive spread time series, and model/LLM mispriced spreads."""
    import pandas as pd
    from . import cross_sectional as CS

    # 1. Monthly spread levels (bp) and MoM changes by rating tier + HY overall
    RATING_SPECS = [
        ("BAMLH0A0HYM2", "HY Overall", 100.0),
        ("BAMLH0A1HYBB", "BB (HY)", 100.0),
        ("BAMLH0A2HYB", "Single-B", 100.0),
        ("BAMLH0A3HYC", "CCC & Lower", 100.0),
        ("BAMLC0A0CM", "IG Overall", 100.0),
        ("BAMLC0A4CBBB", "BBB (IG)", 100.0),
        ("BAMLC0A3CA", "Single-A", 100.0),
    ]
    monthly = {}
    all_months = set()
    for sid, label, mult in RATING_SPECS:
        rows = store.q("SELECT date, value FROM series WHERE sid=? AND date>='2023-12-01' ORDER BY date", (sid,))
        if not rows:
            continue
        by_m = {}
        for r in rows:
            by_m[r["date"][:7]] = round(float(r["value"]) * mult, 1)
        ms = sorted(by_m.keys())
        all_months.update(ms)
        pts = []
        for idx, ym in enumerate(ms):
            lvl = by_m[ym]
            mom = round(lvl - by_m[ms[idx - 1]], 1) if idx > 0 else None
            pts.append({"month": ym, "level_bp": lvl, "mom_bp": mom})
        monthly[sid] = {"sid": sid, "label": label, "points": pts}

    # 2. Interactive daily/weekly spread & funding series with rolling 1Y mean/std & z-score
    CHART_SPECS = [
        ("BAMLH0A0HYM2", "HY OAS (ICE BofA)", "bp", 100.0),
        ("BAMLC0A0CM", "IG OAS (ICE BofA)", "bp", 100.0),
        ("BAMLH0A1HYBB", "BB HY OAS", "bp", 100.0),
        ("BAMLH0A2HYB", "Single-B HY OAS", "bp", 100.0),
        ("BAMLH0A3HYC", "CCC & Lower HY OAS", "bp", 100.0),
        ("HY_IG_OAS_SPREAD", "HY minus IG OAS", "bp", 100.0),
        ("HY_CCC_BB_SPREAD", "CCC minus BB OAS", "bp", 100.0),
        ("CDX_IG_5Y", "CDX IG 5Y Spread", "bp", 1.0),
        ("CDX_CASH_BASIS", "CDX IG minus Cash IG", "bp", 1.0),
        ("SOFR_SPREAD_10Y", "10Y SOFR Swap Spread", "bp", 1.0),
        ("SOFR_SPREAD_30Y", "30Y SOFR Swap Spread", "bp", 1.0),
        ("T10Y2Y", "2s10s UST Curve", "bp", 100.0),
        ("BAA10Y", "Moody's Baa vs 10Y UST", "bp", 100.0),
        ("PD_HY_CORP", "Primary Dealer HY Inv.", "$mm", 1.0),
    ]
    series_map = {}
    macro_mispriced = []
    for sid, label, unit, mult in CHART_SPECS:
        rows = store.q("SELECT date, value FROM series WHERE sid=? AND date>='2021-01-01' ORDER BY date", (sid,))
        if not rows:
            continue
        s = pd.Series({r["date"]: float(r["value"]) * mult for r in rows}).sort_index()
        win = 52 if sid.startswith("PD_") else 252
        min_p = 12 if sid.startswith("PD_") else 40
        rm = s.rolling(win, min_periods=min_p).mean()
        rs = s.rolling(win, min_periods=min_p).std()
        z = (s - rm) / rs.replace(0, float("nan"))
        cur_dt = s.index[-1]
        cur_v = float(s.iloc[-1])
        cur_z = None if pd.isna(z.iloc[-1]) else round(float(z.iloc[-1]), 2)
        cur_m = None if pd.isna(rm.iloc[-1]) else round(float(rm.iloc[-1]), 1)
        cur_sd = None if pd.isna(rs.iloc[-1]) else round(float(rs.iloc[-1]), 1)
        # 1W and 1M calendar deltas
        c_ts = pd.Timestamp(cur_dt)
        d1w_cut = str((c_ts - pd.Timedelta(days=6)).date())
        d1m_cut = str((c_ts - pd.Timedelta(days=27)).date())
        p1w = s.loc[s.index <= d1w_cut]
        p1m = s.loc[s.index <= d1m_cut]
        chg_1w = round(cur_v - float(p1w.iloc[-1]), 1) if not p1w.empty else None
        chg_1m = round(cur_v - float(p1m.iloc[-1]), 1) if not p1m.empty else None
        pts = [
            {
                "date": d,
                "v": round(float(s.loc[d]), 2),
                "mean": None if pd.isna(rm.loc[d]) else round(float(rm.loc[d]), 2),
                "hi": None if (pd.isna(rm.loc[d]) or pd.isna(rs.loc[d])) else round(float(rm.loc[d] + 1.5 * rs.loc[d]), 2),
                "lo": None if (pd.isna(rm.loc[d]) or pd.isna(rs.loc[d])) else round(float(rm.loc[d] - 1.5 * rs.loc[d]), 2),
                "z": None if pd.isna(z.loc[d]) else round(float(z.loc[d]), 2),
            }
            for d in s.index
        ]
        series_map[sid] = {
            "sid": sid, "label": label, "unit": unit, "as_of": cur_dt,
            "last": round(cur_v, 1), "mean_1y": cur_m, "std_1y": cur_sd, "z_1y": cur_z,
            "chg_1w": chg_1w, "chg_1m": chg_1m, "points": pts,
        }
        if cur_z is not None and abs(cur_z) >= 1.0 and unit == "bp":
            macro_mispriced.append({
                "source": "Macro Z-Dislocation",
                "sid": sid,
                "name": label,
                "level_bp": round(cur_v, 1),
                "fair_bp": cur_m,
                "gap_bp": round(cur_v - cur_m, 1) if cur_m is not None else None,
                "z_1y": cur_z,
                "chg_1m_bp": chg_1m,
                "stance": "Wide / Cheap" if cur_z > 0 else "Tight / Rich",
            })
    macro_mispriced.sort(key=lambda x: abs(x["z_1y"]), reverse=True)

    # 3. Single-name & bond-level mispriced spreads (BSM-Merton + HYG Curve RV + Pending LLM/Desk Memos)
    bond_mispriced = []
    try:
        mert = CS.merton_signals(store, top=6)
        for r in (mert.get("bullish_credit_catchup") or [])[:4]:
            bond_mispriced.append({
                "source": "BSM-Merton Catch-Up",
                "ticker": r.get("ticker"),
                "name": r.get("name"),
                "bond_bp": r.get("bond_spread_bp"),
                "fair_bp": r.get("merton_implied_spread_bp"),
                "gap_bp": round(float(r["bond_spread_bp"]) - float(r["merton_implied_spread_bp"]), 1)
                if r.get("bond_spread_bp") is not None and r.get("merton_implied_spread_bp") is not None else None,
                "dd": r.get("distance_to_default"),
                "stance": "Cheap vs BSM (Long Credit)",
            })
        for r in (mert.get("bearish_merton_warnings") or [])[:4]:
            bond_mispriced.append({
                "source": "BSM-Merton Warning",
                "ticker": r.get("ticker"),
                "name": r.get("name"),
                "bond_bp": r.get("bond_spread_bp"),
                "fair_bp": r.get("merton_implied_spread_bp"),
                "gap_bp": round(float(r["bond_spread_bp"]) - float(r["merton_implied_spread_bp"]), 1)
                if r.get("bond_spread_bp") is not None and r.get("merton_implied_spread_bp") is not None else None,
                "dd": r.get("distance_to_default"),
                "stance": "Rich vs BSM (Underweight/Hedge)",
            })
    except Exception:
        pass
    try:
        rv = CS.curve_rv_screen(store, fund="HYG", tc_bp=45.0)
        for r in (rv.get("cheapest_net_of_cost") or [])[:4]:
            bond_mispriced.append({
                "source": "HYG Curve RV (Net 45bp)",
                "ticker": r.get("cusip") or r.get("issuer"),
                "name": f"{r.get('issuer')} ({r.get('tier')}, {r.get('dur_bucket')})",
                "bond_bp": r.get("spread_bp"),
                "fair_bp": r.get("peer_median_bp"),
                "gap_bp": r.get("net_edge_bp"),
                "dd": None,
                "stance": "Cheap vs Peer Curve",
            })
    except Exception:
        pass

    # Pending LLM / Desk trade memos for quick context
    memos = store.q("SELECT id, title, status FROM trade_memos WHERE status='pending_approval' ORDER BY id DESC LIMIT 12")

    return {
        "months": sorted(all_months),
        "monthly_by_rating": monthly,
        "series": series_map,
        "macro_mispriced": macro_mispriced,
        "bond_mispriced": bond_mispriced,
        "pending_memos": memos,
    }


def _scheduler(minutes):
    while True:  # autonomy: cycles fire on a timer with no human prompt
        time.sleep(minutes * 60)
        try:
            _start(CycleReq())
        except HTTPException:
            pass


if os.environ.get("AGENTOS_SCHEDULE_MIN"):
    threading.Thread(target=_scheduler, args=(float(os.environ["AGENTOS_SCHEDULE_MIN"]),), daemon=True).start()
