"""SQLite store: time series, documents, bitemporal knowledge graph, trial registry, trade memos, runs,
and a cryptographically hash-chained append-only audit log."""
import hashlib, json, re, sqlite3, threading, time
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
CREATE TABLE IF NOT EXISTS trade_memos(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, trial_id INTEGER,
  title TEXT, legs TEXT, hedge_ratio TEXT, entry_exit TEXT, proof_card TEXT, catalyst_audit TEXT,
  kill_criteria TEXT, status TEXT DEFAULT 'pending_approval', reviewer TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, kind TEXT, status TEXT, started TEXT,
  finished TEXT, summary TEXT, usage TEXT);
CREATE TABLE IF NOT EXISTS signal_ledger(date TEXT, trial_id INTEGER, target TEXT, position REAL,
  signal_val REAL, signal_z REAL, target_level REAL, fwd_ret_bp REAL, net_ret_bp REAL,
  status TEXT, recorded TEXT, PRIMARY KEY(date, trial_id));
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, agent TEXT,
  kind TEXT, payload TEXT, ts TEXT);
CREATE INDEX IF NOT EXISTS audit_run ON audit(run_id, id);
CREATE TABLE IF NOT EXISTS audit_chain(audit_id INTEGER PRIMARY KEY, prev_hash TEXT, row_hash TEXT);
-- append-only audit enforced in the database (production uses Postgres WORM + hash chain)
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_chain_no_update BEFORE UPDATE ON audit_chain BEGIN SELECT RAISE(ABORT, 'audit_chain is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_chain_no_delete BEFORE DELETE ON audit_chain BEGIN SELECT RAISE(ABORT, 'audit_chain is append-only'); END;
"""


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _row_hash(prev_hash, audit_id, run_id, agent, kind, payload, ts):
    body = f"{prev_hash}|{audit_id}|{run_id}|{agent}|{kind}|{payload}|{ts}".encode("utf-8")
    return hashlib.sha256(body).hexdigest()


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=10.0)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()  # one writer; API threads + background cycle share the connection
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=10000")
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

    def executescript(self, sql):
        """Execute multi-statement DDL cleanly under the store lock (portable with PostgresStore)."""
        with self.lock:
            self.db.executescript(sql)

    def has_table(self, name):
        """Return True if table `name` exists (portable with PostgresStore)."""
        return bool(self.q("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)))

    def table_columns(self, name):
        """Return set of column names for table `name` (portable with PostgresStore)."""
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", str(name)):
            raise ValueError(f"invalid table identifier: {name!r}")
        return {r["name"] for r in self.q(f"PRAGMA table_info({name})")}

    def recover_orphaned_runs(self):
        """Mark any runs left in queued/running after an unexpected process restart."""
        orphans = self.q("SELECT id, status FROM runs WHERE status IN ('queued','running')")
        for r in orphans:
            self.update("UPDATE runs SET status='aborted_on_restart', finished=? WHERE id=? AND status IN ('queued','running')",
                        (now(), r["id"]))
            self.audit(r["id"], "orchestrator", "crash_recovery",
                       {"previous_status": r["status"], "new_status": "aborted_on_restart"})
        return len(orphans)

    def audit(self, run_id, agent, kind, payload):
        payload_s = json.dumps(payload, default=str)
        ts = now()
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                prev = self.db.execute("SELECT row_hash FROM audit_chain ORDER BY audit_id DESC LIMIT 1").fetchone()
                prev_h = prev["row_hash"] if prev else "GENESIS"
                cur = self.db.execute("INSERT INTO audit(run_id,agent,kind,payload,ts) VALUES(?,?,?,?,?)",
                                      (run_id, agent, kind, payload_s, ts))
                aid = cur.lastrowid
                h = _row_hash(prev_h, aid, run_id, agent, kind, payload_s, ts)
                self.db.execute("INSERT INTO audit_chain(audit_id,prev_hash,row_hash) VALUES(?,?,?)", (aid, prev_h, h))
                self.db.commit()
                return aid
            except Exception:
                self.db.rollback()
                raise

    def verify_audit_chain(self):
        """Verify cryptographic SHA-256 continuity AND full coverage across all audit rows."""
        total = self.q("SELECT count(*) n FROM audit")[0]["n"]
        unchained = self.q(
            "SELECT count(*) n FROM audit a LEFT JOIN audit_chain c ON c.audit_id=a.id WHERE c.audit_id IS NULL"
        )[0]["n"]
        rows = self.q(
            "SELECT a.id, a.run_id, a.agent, a.kind, a.payload, a.ts, c.prev_hash, c.row_hash "
            "FROM audit_chain c JOIN audit a ON a.id=c.audit_id ORDER BY c.audit_id")
        prev = "GENESIS"
        for r in rows:
            if r["prev_hash"] != prev:
                return {"valid": False, "chain_intact": False, "total_audit_rows": total,
                        "checked": len(rows), "unchained_rows": unchained,
                        "broken_at_id": r["id"], "reason": "prev_hash_mismatch"}
            exp = _row_hash(prev, r["id"], r["run_id"], r["agent"], r["kind"], r["payload"], r["ts"])
            if r["row_hash"] != exp:
                return {"valid": False, "chain_intact": False, "total_audit_rows": total,
                        "checked": len(rows), "unchained_rows": unchained,
                        "broken_at_id": r["id"], "reason": "row_hash_mismatch"}
            prev = r["row_hash"]
        complete = (unchained == 0)
        out = {"valid": complete, "chain_intact": True, "total_audit_rows": total,
               "checked": len(rows), "unchained_rows": unchained, "tip_hash": prev}
        if not complete:
            out["reason"] = f"{unchained} audit rows are missing from audit_chain (legacy pre-chain rows)"
        return out

    def node(self, id, type, label, **props):
        self.x("INSERT OR REPLACE INTO nodes VALUES(?,?,?,?)", (id, type, label, json.dumps(props)))

    def edge(self, src, rel, dst, weight=1.0, confidence=1.0, valid_time=None, source_doc="static"):
        """valid_time None = not time-bound (static seeds). Re-learning a known fact keeps its first known_time."""
        self.x("INSERT INTO edges VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(src, rel, dst, source_doc) "
               "DO UPDATE SET weight=excluded.weight, confidence=excluded.confidence",
               (src, rel, dst, weight, confidence, valid_time, now(), source_doc))
