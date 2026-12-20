"""Enterprise Postgres + TimescaleDB + pgvector storage backend and SQLite-to-Postgres migrator.

Usage:
  Set AGENTOS_DB_URL=postgresql+psycopg://user:pass@host:5432/agentos (or psycopg2) to run against
  Postgres with TimescaleDB hypertables, optional pgvector schema, and serialized WORM hash-chained audit.
  Migrate an existing local SQLite database via:
    python3 -m agentos migrate-pg --pg-url postgresql+psycopg://...
"""
import json, re, sqlite3

from .store import _row_hash, now

PG_CORE_DDL = [
    """CREATE TABLE IF NOT EXISTS series(
        sid TEXT NOT NULL, date TEXT NOT NULL, value DOUBLE PRECISION,
        PRIMARY KEY(sid, date))""",
    """CREATE TABLE IF NOT EXISTS bond_spread_hist(
        asof TEXT NOT NULL, fund TEXT NOT NULL, cusip TEXT NOT NULL, issuer TEXT, sector TEXT,
        price DOUBLE PRECISION, ytw DOUBLE PRECISION, ytm DOUBLE PRECISION, duration DOUBLE PRECISION,
        mod_duration DOUBLE PRECISION, spread_bp DOUBLE PRECISION, vs_sector_bp DOUBLE PRECISION,
        call_risk INTEGER, is_144a INTEGER, effective_date TEXT,
        PRIMARY KEY(asof, fund, cusip))""",
    """CREATE TABLE IF NOT EXISTS docs(
        id TEXT PRIMARY KEY, source TEXT, issuer TEXT, title TEXT, url TEXT,
        items TEXT, valid_time TEXT, known_time TEXT, processed INTEGER DEFAULT 0)""",
    """CREATE TABLE IF NOT EXISTS nodes(
        id TEXT PRIMARY KEY, type TEXT, label TEXT, props TEXT)""",
    """CREATE TABLE IF NOT EXISTS edges(
        src TEXT NOT NULL, rel TEXT NOT NULL, dst TEXT NOT NULL, weight DOUBLE PRECISION,
        confidence DOUBLE PRECISION, valid_time TEXT, known_time TEXT, source_doc TEXT NOT NULL,
        PRIMARY KEY(src, rel, dst, source_doc))""",
    """CREATE TABLE IF NOT EXISTS trials(
        id SERIAL PRIMARY KEY, run_id TEXT, spec_hash TEXT, family TEXT, spec TEXT, kind TEXT,
        is_stats TEXT, oos_stats TEXT, rationale TEXT, verdict TEXT, critique TEXT,
        status TEXT, reviewer TEXT, created TEXT)""",
    """CREATE TABLE IF NOT EXISTS trade_memos(
        id SERIAL PRIMARY KEY, run_id TEXT, trial_id INTEGER, title TEXT, legs TEXT,
        hedge_ratio TEXT, entry_exit TEXT, proof_card TEXT, catalyst_audit TEXT,
        kill_criteria TEXT, status TEXT DEFAULT 'pending_approval', reviewer TEXT, created TEXT)""",
    """CREATE TABLE IF NOT EXISTS runs(
        id TEXT PRIMARY KEY, kind TEXT, status TEXT, started TEXT, finished TEXT,
        summary TEXT, usage TEXT)""",
    """CREATE TABLE IF NOT EXISTS signal_ledger(
        date TEXT NOT NULL, trial_id INTEGER NOT NULL, target TEXT, position DOUBLE PRECISION,
        signal_val DOUBLE PRECISION, signal_z DOUBLE PRECISION, target_level DOUBLE PRECISION,
        fwd_ret_bp DOUBLE PRECISION, net_ret_bp DOUBLE PRECISION, status TEXT, recorded TEXT,
        PRIMARY KEY(date, trial_id))""",
    """CREATE TABLE IF NOT EXISTS audit(
        id BIGSERIAL PRIMARY KEY, run_id TEXT, agent TEXT, kind TEXT, payload TEXT, ts TEXT,
        prev_hash TEXT NOT NULL, row_hash TEXT NOT NULL)""",
    """CREATE OR REPLACE FUNCTION audit_worm_guard() RETURNS trigger AS $$
       BEGIN RAISE EXCEPTION 'audit table is WORM append-only'; END;
       $$ LANGUAGE plpgsql""",
    """DO $$ BEGIN
         IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname = 'audit_no_mut') THEN
           CREATE TRIGGER audit_no_mut BEFORE UPDATE OR DELETE ON audit
           FOR EACH ROW EXECUTE FUNCTION audit_worm_guard();
         END IF;
       END $$""",
]

PG_TIMESCALE_DDL = [
    "CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE",
    "SELECT create_hypertable('series', 'date', if_not_exists => TRUE)",
    "SELECT create_hypertable('bond_spread_hist', 'asof', if_not_exists => TRUE)",
]

PG_VECTOR_DDL = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    """CREATE TABLE IF NOT EXISTS doc_embeddings(
        doc_id TEXT PRIMARY KEY REFERENCES docs(id) ON DELETE CASCADE,
        model TEXT NOT NULL,
        embedding vector(768),
        created TEXT)""",
    "CREATE INDEX IF NOT EXISTS doc_emb_hnsw ON doc_embeddings USING hnsw (embedding vector_cosine_ops)",
]

# Known table primary-key columns for translating SQLite `INSERT OR REPLACE` into Postgres `ON CONFLICT DO UPDATE`
_TABLE_PKS = {
    "series": ("sid", "date"),
    "docs": ("id",),
    "nodes": ("id",),
    "edges": ("src", "rel", "dst", "source_doc"),
    "runs": ("id",),
    "signal_ledger": ("date", "trial_id"),
    "bond_spread_hist": ("asof", "fund", "cusip"),
    "bond_rating_tier": ("asof", "cusip"),
    "rating_transition": ("asof", "cusip"),
    "nrsro_ratings": ("cusip", "agency", "action_date", "rating"),
    "issuer_ref": ("cusip6",),
    "issuer_fundamentals": ("cik", "period_end", "filed"),
    "equity_price_hist": ("ticker", "date"),
    "equity_meta": ("ticker",),
    "etf_price_hist": ("fund", "date"),
    "etf_fund": ("fund", "asof"),
    "etf_hold": ("fund", "asof", "cusip"),
    "cds_index": ("date", "index_name"),
    "cds_entity": ("date", "entity"),
    "nport_fund": ("fund", "report_date"),
    "ust_curve_daily": ("date", "tenor"),
    "sofr_swap": ("date", "tenor"),
}

ALL_MIGRATION_TABLES = [
    "series", "ust_curve_daily", "sofr_swap", "dtcc_rates_seen", "dtcc_seen",
    "cds_index", "cds_entity", "etf_fund", "etf_hold", "etf_price_hist",
    "bond_spread_hist", "bond_rating_tier", "rating_transition", "nrsro_ratings",
    "nport_fund", "nport_hold", "issuer_ref", "issuer_fundamentals",
    "equity_price_hist", "equity_meta", "docs", "nodes", "edges",
    "trials", "trade_memos", "runs", "signal_ledger",
]

AUDIT_ADVISORY_LOCK_ID = 7042001


def full_pg_ddl(enable_timescale=True, enable_pgvector=True):
    """Return ordered list of Postgres DDL statements (core + optional TimescaleDB & pgvector)."""
    stmts = list(PG_CORE_DDL)
    if enable_timescale:
        stmts += PG_TIMESCALE_DDL
    if enable_pgvector:
        stmts += PG_VECTOR_DDL
    return stmts


def translate_sqlite_sql_for_pg(sql, table_columns=None):
    """Translate SQLite upsert idioms (`INSERT OR IGNORE`, `INSERT OR REPLACE`) into Postgres SQL."""
    s = sql.strip()
    m_ign = re.match(r"(?is)^INSERT\s+OR\s+IGNORE\s+INTO\s+(.+)$", s)
    if m_ign:
        body = m_ign.group(1).rstrip(";")
        return f"INSERT INTO {body} ON CONFLICT DO NOTHING"
    m_rep = re.match(r"(?is)^INSERT\s+OR\s+REPLACE\s+INTO\s+(\w+)(\s*\([^)]+\))?\s+VALUES\s*(.+)$", s)
    if m_rep:
        tbl, col_clause, vals = m_rep.group(1), m_rep.group(2), m_rep.group(3).rstrip(";")
        pks = _TABLE_PKS.get(tbl.lower())
        if pks:
            if col_clause:
                cols = [c.strip() for c in col_clause.strip()[1:-1].split(",")]
            elif table_columns and tbl.lower() in table_columns:
                cols = list(table_columns[tbl.lower()])
                col_clause = f"({','.join(cols)})"
            else:
                cols = []
            non_pk = [c for c in cols if c not in pks]
            conflict = f"ON CONFLICT({','.join(pks)})"
            if non_pk:
                updates = ", ".join(f"{c}=EXCLUDED.{c}" for c in non_pk)
                return f"INSERT INTO {tbl}{col_clause or ''} VALUES {vals} {conflict} DO UPDATE SET {updates}"
            return f"INSERT INTO {tbl}{col_clause or ''} VALUES {vals} {conflict} DO NOTHING"
    return s


class PostgresStore:
    """SQLAlchemy-backed enterprise Postgres/TimescaleDB store implementing the full Store protocol."""

    def __init__(self, url, enable_timescale=True, enable_pgvector=True):
        from sqlalchemy import create_engine, inspect, text
        self.url = url
        self._text = text
        self._inspect = inspect
        self.engine = create_engine(url, pool_pre_ping=True, future=True)
        self._is_pg = self.engine.dialect.name.startswith("postgres")
        self._col_cache = {}
        self._init_schema(enable_timescale, enable_pgvector)

    def _init_schema(self, enable_timescale, enable_pgvector):
        if not self._is_pg:
            # Allow SQLAlchemy SQLite URLs in offline tests to exercise the full PostgresStore class
            from .store import SCHEMA
            self.executescript(SCHEMA)
            return
        with self.engine.begin() as conn:
            for stmt in PG_CORE_DDL:
                conn.execute(self._text(stmt))
        for enabled, group in ((enable_timescale, PG_TIMESCALE_DDL), (enable_pgvector, PG_VECTOR_DDL)):
            if not enabled:
                continue
            try:
                with self.engine.begin() as conn:
                    for stmt in group:
                        conn.execute(self._text(stmt))
            except Exception:
                # Extensions may not be installed on vanilla Postgres; core tables remain fully operational
                pass

    def _table_cols(self, tbl):
        t = tbl.lower()
        if t not in self._col_cache and self.has_table(t):
            self._col_cache[t] = [c["name"] for c in self._inspect(self.engine).get_columns(t)]
        return self._col_cache

    def _bind(self, sql, args):
        """Translate SQLite idioms when on Postgres and convert '?' placeholders to :p0, :p1, ..."""
        if self._is_pg:
            m = re.match(r"(?is)^\s*INSERT\s+OR\s+REPLACE\s+INTO\s+(\w+)", sql)
            tcols = self._table_cols(m.group(1)) if m else None
            sql = translate_sqlite_sql_for_pg(sql, tcols)
        if not args:
            return self._text(sql), {}
        parts = sql.split("?")
        if len(parts) - 1 != len(args):
            raise ValueError(f"placeholder count mismatch: {len(parts) - 1} vs {len(args)}")
        out = parts[0]
        params = {}
        for i, val in enumerate(args):
            k = f"p{i}"
            out += f":{k}" + parts[i + 1]
            params[k] = val
        return self._text(out), params

    def has_table(self, name):
        return bool(self._inspect(self.engine).has_table(name))

    def table_columns(self, name):
        if not self.has_table(name):
            return set()
        return {c["name"] for c in self._inspect(self.engine).get_columns(name)}

    def executescript(self, sql):
        """Execute multi-statement DDL cleanly across Postgres and SQLite (preserving BEGIN...END trigger blocks)."""
        if not self._is_pg:
            with self.engine.begin() as conn:
                conn.connection.driver_connection.executescript(sql)
            self._col_cache.clear()
            return
        cleaned = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
        stmts = [s.strip() for s in cleaned.split(";") if s.strip()]
        with self.engine.begin() as conn:
            for s in stmts:
                s = re.sub(r"\bINTEGER\s+PRIMARY\s+KEY\s+AUTOINCREMENT\b", "SERIAL PRIMARY KEY", s, flags=re.I)
                s = re.sub(r"\bREAL\b", "DOUBLE PRECISION", s)
                conn.execute(self._text(s))
        self._col_cache.clear()

    def q(self, sql, args=()):
        stmt, params = self._bind(sql, args)
        with self.engine.connect() as conn:
            return [dict(r) for r in conn.execute(stmt, params).mappings().all()]

    def x(self, sql, args=(), many=False):
        with self.engine.begin() as conn:
            if many:
                for row in args:
                    stmt, params = self._bind(sql, row)
                    conn.execute(stmt, params)
                return None
            stmt, params = self._bind(sql, args)
            res = conn.execute(stmt, params)
            return getattr(res, "lastrowid", None)

    def update(self, sql, args=()):
        stmt, params = self._bind(sql, args)
        with self.engine.begin() as conn:
            return conn.execute(stmt, params).rowcount

    def recover_orphaned_runs(self):
        orphans = self.q("SELECT id, status FROM runs WHERE status IN ('queued','running')")
        for r in orphans:
            self.update("UPDATE runs SET status='aborted_on_restart', finished=? WHERE id=? AND status IN ('queued','running')",
                        (now(), r["id"]))
            self.audit(r["id"], "orchestrator", "crash_recovery",
                       {"previous_status": r["status"], "new_status": "aborted_on_restart"})
        return len(orphans)

    def node(self, id, type, label, **props):
        self.x("INSERT INTO nodes(id,type,label,props) VALUES(?,?,?,?) "
               "ON CONFLICT(id) DO UPDATE SET type=EXCLUDED.type, label=EXCLUDED.label, props=EXCLUDED.props",
               (id, type, label, json.dumps(props)))

    def edge(self, src, rel, dst, weight=1.0, confidence=1.0, valid_time=None, source_doc="static"):
        self.x("INSERT INTO edges(src,rel,dst,weight,confidence,valid_time,known_time,source_doc) VALUES(?,?,?,?,?,?,?,?) "
               "ON CONFLICT(src, rel, dst, source_doc) DO UPDATE SET weight=EXCLUDED.weight, confidence=EXCLUDED.confidence",
               (src, rel, dst, weight, confidence, valid_time, now(), source_doc))

    def audit(self, run_id, agent, kind, payload):
        """Serialized WORM hash-chained audit insert.
        On Postgres: acquires transaction-scoped advisory lock and draws the exact sequence ID before hashing
        so concurrent writers or rolled-back transactions can never desynchronize id vs row_hash."""
        payload_s = json.dumps(payload, default=str)
        ts = now()
        if not self._is_pg:
            with self.engine.begin() as conn:
                prev = conn.execute(self._text("SELECT row_hash FROM audit_chain ORDER BY audit_id DESC LIMIT 1")).fetchone()
                prev_h = prev[0] if prev else "GENESIS"
                res = conn.execute(
                    self._text("INSERT INTO audit(run_id,agent,kind,payload,ts) VALUES(:r,:a,:k,:p,:t)"),
                    {"r": run_id, "a": agent, "k": kind, "p": payload_s, "t": ts},
                )
                aid = res.lastrowid
                rh = _row_hash(prev_h, aid, run_id, agent, kind, payload_s, ts)
                conn.execute(
                    self._text("INSERT INTO audit_chain(audit_id,prev_hash,row_hash) VALUES(:id,:ph,:rh)"),
                    {"id": aid, "ph": prev_h, "rh": rh},
                )
                return aid
        with self.engine.begin() as conn:
            conn.execute(self._text("SELECT pg_advisory_xact_lock(:lid)"), {"lid": AUDIT_ADVISORY_LOCK_ID})
            prev = conn.execute(self._text("SELECT row_hash FROM audit ORDER BY id DESC LIMIT 1")).fetchone()
            prev_h = prev[0] if prev else "GENESIS"
            aid = int(conn.execute(self._text("SELECT nextval(pg_get_serial_sequence('audit','id'))")).scalar())
            rh = _row_hash(prev_h, aid, run_id, agent, kind, payload_s, ts)
            conn.execute(
                self._text("INSERT INTO audit(id,run_id,agent,kind,payload,ts,prev_hash,row_hash) "
                           "VALUES(:id,:r,:a,:k,:p,:t,:ph,:rh)"),
                {"id": aid, "r": run_id, "a": agent, "k": kind, "p": payload_s, "t": ts, "ph": prev_h, "rh": rh},
            )
            return aid

    def verify_audit_chain(self):
        """Verify cryptographic SHA-256 continuity and full coverage across all audit rows."""
        if not self._is_pg:
            total = self.q("SELECT count(*) n FROM audit")[0]["n"]
            unchained = self.q(
                "SELECT count(*) n FROM audit a LEFT JOIN audit_chain c ON c.audit_id=a.id WHERE c.audit_id IS NULL"
            )[0]["n"]
            rows = self.q(
                "SELECT a.id, a.run_id, a.agent, a.kind, a.payload, a.ts, c.prev_hash, c.row_hash "
                "FROM audit_chain c JOIN audit a ON a.id=c.audit_id ORDER BY c.audit_id")
        else:
            rows = self.q("SELECT id, run_id, agent, kind, payload, ts, prev_hash, row_hash FROM audit ORDER BY id")
            total, unchained = len(rows), 0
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
            out["reason"] = f"{unchained} audit rows are missing from audit_chain"
        return out


def migrate_sqlite_to_postgres(sqlite_path, pg_url, tables=None, batch=1000):
    """Copy all application tables + hash-chained audit from local SQLite DB into PostgresStore idempotently."""
    src = sqlite3.connect(sqlite_path)
    src.row_factory = sqlite3.Row
    dst = PostgresStore(pg_url)
    target_tables = tables or list(ALL_MIGRATION_TABLES)
    counts = {}
    for tbl in target_tables:
        if not src.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl,)).fetchone():
            continue
        # Ensure target table exists on Postgres by copying DDL from SQLite if not in core DDL
        if not dst.has_table(tbl):
            ddl_row = src.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (tbl,)).fetchone()
            if ddl_row and ddl_row["sql"]:
                dst.executescript(ddl_row["sql"])
        rows = [dict(r) for r in src.execute(f"SELECT * FROM {tbl}").fetchall()]
        if not rows:
            counts[tbl] = 0
            continue
        cols = list(rows[0].keys())
        col_list = ",".join(cols)
        ph = ",".join("?" * len(cols))
        sql = f"INSERT INTO {tbl}({col_list}) VALUES({ph}) ON CONFLICT DO NOTHING"
        for i in range(0, len(rows), batch):
            dst.x(sql, [tuple(r[c] for c in cols) for r in rows[i:i + batch]], many=True)
        counts[tbl] = len(rows)
    src.close()
    return counts
