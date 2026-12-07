"""SQLite store: time series, documents, bitemporal knowledge graph, trial registry, runs, audit."""
import json, sqlite3, threading, time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS series(sid TEXT, date TEXT, value REAL, PRIMARY KEY(sid, date));
CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY, source TEXT, issuer TEXT, title TEXT, url TEXT,
  items TEXT, valid_time TEXT, known_time TEXT, processed INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS nodes(id TEXT PRIMARY KEY, type TEXT, label TEXT, props TEXT);
-- bitemporal edges: valid_time = when it was true in the world, known_time = when we learned it
CREATE TABLE IF NOT EXISTS edges(src TEXT, rel TEXT, dst TEXT, weight REAL, confidence REAL,
  valid_time TEXT, known_time TEXT, source_doc TEXT, PRIMARY KEY(src, rel, dst, source_doc));
CREATE TABLE IF NOT EXISTS trials(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, spec_hash TEXT,
  family TEXT, spec TEXT, kind TEXT, is_stats TEXT, oos_stats TEXT, rationale TEXT, verdict TEXT,
  critique TEXT, status TEXT, reviewer TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, kind TEXT, status TEXT, started TEXT,
  finished TEXT, summary TEXT, usage TEXT);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, agent TEXT,
  kind TEXT, payload TEXT, ts TEXT);
CREATE INDEX IF NOT EXISTS audit_run ON audit(run_id, id);
-- append-only audit enforced in the database (a file administrator can still drop these; see docs)
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;
"""


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()  # one writer; API threads + background cycle share the connection
        self.db.executescript(SCHEMA)

    def q(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def x(self, sql, args=(), many=False):
        with self.lock:
            cur = self.db.executemany(sql, args) if many else self.db.execute(sql, args)
            self.db.commit()
            return cur.lastrowid

    def update(self, sql, args=()):
        """Write and return the number of rows changed (for compare-and-set updates)."""
        with self.lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur.rowcount

    def audit(self, run_id, agent, kind, payload):
        return self.x("INSERT INTO audit(run_id,agent,kind,payload,ts) VALUES(?,?,?,?,?)",
                      (run_id, agent, kind, json.dumps(payload, default=str), now()))

    def node(self, id, type, label, **props):
        self.x("INSERT OR REPLACE INTO nodes VALUES(?,?,?,?)", (id, type, label, json.dumps(props)))

    def edge(self, src, rel, dst, weight=1.0, confidence=1.0, valid_time=None, source_doc="static"):
        """valid_time None = not time-bound (static seeds). Re-learning a known fact keeps its first known_time."""
        self.x("INSERT INTO edges VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(src, rel, dst, source_doc) "
               "DO UPDATE SET weight=excluded.weight, confidence=excluded.confidence",
               (src, rel, dst, weight, confidence, valid_time, now(), source_doc))
