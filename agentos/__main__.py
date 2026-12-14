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
p.add_argument("cmd", choices=["ingest", "cycle", "reevaluate", "serve", "agency"])
p.add_argument("--reason", help="reevaluate: why the evaluation pipeline changed")
p.add_argument("--offline", action="store_true", help="use data snapshots only")
p.add_argument("--submissions", type=int, default=3)
p.add_argument("--docs", type=int, default=60)
p.add_argument("--run")
p.add_argument("--port", type=int, default=8765)
a = p.parse_args()
db = os.environ.get("AGENTOS_DB", os.path.join(os.path.dirname(__file__), "..", "data", "agentos.db"))

if a.cmd == "serve":
    import uvicorn
    uvicorn.run("agentos.api:app", host="127.0.0.1", port=a.port)
elif a.cmd == "ingest":
    print(ingest_all(Store(db), offline=a.offline))
elif a.cmd == "cycle":
    s = Store(db)
    rid = run_cycle(s, LLM(), submissions=a.submissions, docs=a.docs, offline=a.offline)
    r = s.q("SELECT status, usage, summary FROM runs WHERE id=?", (rid,))[0]
    print(f"run {rid}: {r['status']}\nusage {r['usage']}\n\n{r['summary'] or '(no brief)'}")
elif a.cmd == "reevaluate":
    if not a.reason:
        p.error("reevaluate needs --reason")
    s = Store(db)
    rid = reevaluate(s, LLM(), a.reason)
    print(f"run {rid}: {s.q('SELECT status FROM runs WHERE id=?', (rid,))[0]['status']}")
    for t in s.q("SELECT id, status, verdict FROM trials WHERE kind='submitted' ORDER BY id"):
        print(t["id"], t["status"], t["verdict"])
else:
    print(json.dumps(agency_report(Store(db), a.run), indent=2))
