"""CLI: python -m agentos ingest|cycle|reevaluate|serve|agency  [--offline] [--submissions N] [--docs N]"""
import argparse, json, os
from pathlib import Path

for line in (Path(__file__).parent.parent / ".env").read_text().splitlines() if (Path(__file__).parent.parent / ".env").exists() else []:
    if "=" in line and not line.lstrip().startswith("#"):  # local secrets file; real environment variables win
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

from .agents import agency_report, reevaluate, run_cycle
from .data import ingest_all
from .llm import LLM
from .store import Store

p = argparse.ArgumentParser(prog="agentos")
p.add_argument("cmd", choices=["ingest", "cycle", "reevaluate", "serve", "agency", "schedule", "verify-audit", "migrate-pg", "ledger", "portfolio", "credit-desk", "recommendations"])
p.add_argument("--sync", action="store_true", help="recommendations: persist deduplicated PM Trade Memos to trade_memos")
p.add_argument("--reason", help="reevaluate: why the evaluation pipeline changed")
p.add_argument("--offline", action="store_true", help="use data snapshots only")
p.add_argument("--only", choices=["fred", "rates", "etf", "finra", "dtcc", "nport", "refdata", "ratings", "fundamentals", "social", "equity", "trace"],
               help="ingest: run only one subsystem")
p.add_argument("--submissions", type=int, default=3)
p.add_argument("--docs", type=int, default=60)
p.add_argument("--pod", action="store_true", help="cycle: run full 5-agent Hedge-Fund Pod (adds Anomaly agent)")
p.add_argument("--pg-url", help="migrate-pg: target Postgres SQLAlchemy URL")
p.add_argument("--run")
p.add_argument("--port", type=int, default=8765)
p.add_argument("--action", choices=["status", "write", "install", "uninstall"], default="status",
               help="schedule: check status, write plist to data/, install or uninstall macOS launchd agent")
p.add_argument("--cadence", choices=["sunday", "weekdays"], default="sunday",
               help="schedule: sunday (once a week on Sunday, default) or weekdays (Mon-Fri)")
p.add_argument("--mode", choices=["cycle", "ingest"], default="cycle",
               help="schedule: cycle (full ingest + agent pod, default) or ingest (data only, no LLM)")
p.add_argument("--hour", type=int, default=9)
p.add_argument("--minute", type=int, default=0)
a = p.parse_args()
db = os.environ.get("AGENTOS_DB", os.path.join(os.path.dirname(__file__), "..", "data", "agentos.db"))


def _open_store():
    url = os.environ.get("AGENTOS_DB_URL")
    if url and url.startswith("postgresql"):
        from .storage_pg import PostgresStore
        return PostgresStore(url)
    return Store(db)


if a.cmd == "serve":
    import uvicorn
    uvicorn.run("agentos.api:app", host="127.0.0.1", port=a.port)
elif a.cmd == "ingest":
    s = _open_store()
    if a.only == "fred":
        from .data import ingest_fred
        print({"fred_series": ingest_fred(s, offline=a.offline)})
    elif a.only == "rates":
        from .rates import ingest_rates
        print({"rates": ingest_rates(s, offline=a.offline)})
    elif a.only == "etf":
        from .etf import ingest_etf
        print({"etf": ingest_etf(s, offline=a.offline)})
    elif a.only == "finra":
        from .credit import ingest_finra
        print({"finra": ingest_finra(s, offline=a.offline)})
    elif a.only == "dtcc":
        from .credit import SCHEMA, ingest_dtcc
        s.executescript(SCHEMA)
        print({"dtcc": ingest_dtcc(s, offline=a.offline)})
    elif a.only == "nport":
        from .credit import SCHEMA, ingest_nport
        s.executescript(SCHEMA)
        print({"nport": ingest_nport(s, offline=a.offline)})
    elif a.only == "refdata":
        from .refdata import ingest_refdata
        print({"refdata": ingest_refdata(s, offline=a.offline)})
    elif a.only == "ratings":
        from .ratings import ingest_ratings
        print({"ratings": ingest_ratings(s, offline=a.offline)})
    elif a.only == "fundamentals":
        from .fundamentals import ingest_fundamentals
        print({"fundamentals": ingest_fundamentals(s, offline=a.offline)})
    elif a.only == "social":
        from .social import ingest_social
        print({"social": ingest_social(s, offline=a.offline)})
    elif a.only == "equity":
        from .cross_sectional import ingest_equity_history
        print({"equity": ingest_equity_history(s, offline=a.offline)})
    elif a.only == "trace":
        from . import trace_pricing as TP
        print({"trace": TP.ingest_default_universe(s, offline=a.offline)})
    else:
        print(ingest_all(s, offline=a.offline))
elif a.cmd == "verify-audit":
    print(json.dumps(_open_store().verify_audit_chain(), indent=2))
elif a.cmd == "ledger":
    from .agents import ledger_summary, record_live_ledger
    from . import research as R
    s = _open_store()
    res = record_live_ledger(s, R.Frame(s))
    print(json.dumps({**res, **ledger_summary(s, limit=50)}, indent=2))
elif a.cmd == "portfolio":
    from .portfolio import portfolio_report
    from . import research as R
    s = _open_store()
    print(json.dumps(portfolio_report(s, R.Frame(s)), indent=2, default=str))
elif a.cmd == "credit-desk":
    from . import credit_desk as CD, trace_pricing as TP
    s = _open_store()
    print(json.dumps({
        "single_name_curves": CD.single_name_credit_curves(s, limit=20),
        "tmt_refi_rv": CD.tmt_refi_rv_screen(s),
        "tmt_refi_event_study": CD.tmt_refi_event_study(s),
        "nport_bond_refi_study": CD.nport_bond_refi_event_study(s),
        "trace_tmt_refi_study": TP.trace_tmt_refi_event_study(s),
        "trace_dynamic_tenor_rolled_curves": TP.trace_dynamic_tenor_rolled_curve_backtest(s),
        "trace_curve_backtest_fixed_ref": TP.trace_single_name_curve_backtest(s, TP.default_curve_pairs(s)),
    }, indent=2, default=str))
elif a.cmd == "recommendations":
    from .recommendations import generate_desk_recommendations, sync_desk_trade_memos
    from . import research as R
    s = _open_store()
    res = sync_desk_trade_memos(s, R.Frame(s)) if a.sync else generate_desk_recommendations(s, R.Frame(s))
    print(json.dumps(res, indent=2, default=str))
elif a.cmd == "migrate-pg":
    if not a.pg_url:
        p.error("migrate-pg needs --pg-url")
    from .storage_pg import migrate_sqlite_to_postgres
    print(json.dumps(migrate_sqlite_to_postgres(db, a.pg_url), indent=2))
elif a.cmd == "schedule":
    from . import schedule as S
    if a.action == "status":
        print(json.dumps(S.status(), indent=2))
    elif a.action == "write":
        out_p = S.ROOT / "data" / f"{S.LABEL}.plist"
        out_p.write_bytes(S.plist_bytes(a.hour, a.minute, only=a.only, cadence=a.cadence, mode=a.mode,
                                        submissions=a.submissions, pod=True))
        print(json.dumps({"written": str(out_p), "cadence": a.cadence, "mode": a.mode,
                          "cron_equivalent": S.cron_line(a.hour, a.minute, only=a.only, cadence=a.cadence,
                                                         mode=a.mode, submissions=a.submissions, pod=True)}, indent=2))
    elif a.action == "install":
        print(json.dumps(S.install(a.hour, a.minute, only=a.only, cadence=a.cadence, mode=a.mode,
                                   submissions=a.submissions, pod=True), indent=2))
    else:
        print(json.dumps(S.uninstall(), indent=2))
elif a.cmd == "cycle":
    s = _open_store()
    rid = run_cycle(s, LLM(), submissions=a.submissions, docs=a.docs, offline=a.offline, pod=a.pod)
    r = s.q("SELECT status, usage, summary FROM runs WHERE id=?", (rid,))[0]
    print(f"run {rid}: {r['status']}\nusage {r['usage']}\n\n{r['summary'] or '(no brief)'}")
elif a.cmd == "reevaluate":
    if not a.reason:
        p.error("reevaluate needs --reason")
    s = _open_store()
    rid = reevaluate(s, LLM(), a.reason)
    print(f"run {rid}: {s.q('SELECT status FROM runs WHERE id=?', (rid,))[0]['status']}")
    for t in s.q("SELECT id, status, verdict FROM trials WHERE kind='submitted' ORDER BY id"):
        print(t["id"], t["status"], t["verdict"])
else:
    print(json.dumps(agency_report(_open_store(), a.run), indent=2))
