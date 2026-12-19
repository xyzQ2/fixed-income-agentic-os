"""Enterprise Postgres + TimescaleDB + pgvector storage backend and SQLite-to-Postgres migrator.

Usage:
  Set AGENTOS_DB_URL=postgresql+psycopg://user:pass@host:5432/agentos (or psycopg2) to run against
  Postgres with TimescaleDB hypertables, pgvector document embeddings, and WORM hash-chained audit.
  Migrate an existing local SQLite database via:
    python3 -m agentos migrate-pg --pg-url postgresql+psycopg://...
"""
import json, sqlite3

from .store import _row_hash, now

PG_CORE_DDL = [
    """CREATE TABLE IF NOT EXISTS series(
        sid TEXT NOT NULL, date DATE NOT NULL, value DOUBLE PRECISION,
        PRIMARY KEY(sid, date))""",
    """CREATE TABLE IF NOT EXISTS bond_spread_hist(
        asof DATE NOT NULL, fund TEXT NOT NULL, cusip TEXT NOT NULL, issuer TEXT, sector TEXT,
        price DOUBLE PRECISION, ytw DOUBLE PRECISION, ytm DOUBLE PRECISION, duration DOUBLE PRECISION,
        mod_duration DOUBLE PRECISION, spread_bp DOUBLE PRECISION, vs_sector_bp DOUBLE PRECISION,
        call_risk INTEGER, is_144a INTEGER, effective_date TEXT,
        PRIMARY KEY(asof, fund, cusip))""",
    """CREATE TABLE IF NOT EXISTS docs(
        id TEXT PRIMARY KEY, source TEXT, issuer TEXT, title TEXT, url TEXT,
        items TEXT, valid_time TEXT, known_time TEXT, processed INTEGER DEFAULT 0)""",
    """CREATE TABLE IF NOT EXISTS nodes(
        id TEXT PRIMARY KEY, type TEXT, label TEXT, props JSONB)""",
    """CREATE TABLE IF NOT EXISTS edges(
        src TEXT NOT NULL, rel TEXT NOT NULL, dst TEXT NOT NULL, weight DOUBLE PRECISION,
        confidence DOUBLE PRECISION, valid_time TEXT, known_time TEXT, source_doc TEXT NOT NULL,
        PRIMARY KEY(src, rel, dst, source_doc))""",
    """CREATE TABLE IF NOT EXISTS trials(
        id SERIAL PRIMARY KEY, run_id TEXT, spec_hash TEXT, family TEXT, spec JSONB, kind TEXT,
        is_stats JSONB, oos_stats JSONB, rationale TEXT, verdict JSONB, critique TEXT,
        status TEXT, reviewer TEXT, created TEXT)""",
    """CREATE TABLE IF NOT EXISTS trade_memos(
        id SERIAL PRIMARY KEY, run_id TEXT, trial_id INTEGER, title TEXT, legs JSONB,
        hedge_ratio TEXT, entry_exit JSONB, proof_card JSONB, catalyst_audit JSONB,
        kill_criteria TEXT, status TEXT DEFAULT 'pending_approval', reviewer TEXT, created TEXT)""",
    """CREATE TABLE IF NOT EXISTS runs(
        id TEXT PRIMARY KEY, kind TEXT, status TEXT, started TEXT, finished TEXT,
        summary TEXT, usage JSONB)""",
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


def full_pg_ddl(enable_timescale=True, enable_pgvector=True):
    """Return ordered list of Postgres DDL statements (core + optional TimescaleDB & pgvector)."""
    stmts = list(PG_CORE_DDL)
    if enable_timescale:
        stmts += PG_TIMESCALE_DDL
    if enable_pgvector:
        stmts += PG_VECTOR_DDL
    return stmts


class PostgresStore:
    """SQLAlchemy-backed enterprise Postgres/TimescaleDB store matching the Store interface."""

    def __init__(self, url, enable_timescale=True, enable_pgvector=True):
        from sqlalchemy import create_engine, text
        self.url = url
        self._text = text
        self.engine = create_engine(url, pool_pre_ping=True, future=True)
        self._init_schema(enable_timescale, enable_pgvector)

    def _init_schema(self, enable_timescale, enable_pgvector):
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

    def _bind(self, sql, args):
        """Convert SQLite '?' positional placeholders into SQLAlchemy named parameters :p0, :p1, ..."""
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

    def audit(self, run_id, agent, kind, payload):
        payload_s = json.dumps(payload, default=str)
        ts = now()
        with self.engine.begin() as conn:
            prev = conn.execute(self._text("SELECT row_hash FROM audit ORDER BY id DESC LIMIT 1")).fetchone()
            prev_h = prev[0] if prev else "GENESIS"
            nid = conn.execute(self._text("SELECT COALESCE(MAX(id), 0) + 1 FROM audit")).scalar()
            rh = _row_hash(prev_h, nid, run_id, agent, kind, payload_s, ts)
            row = conn.execute(
                self._text("INSERT INTO audit(run_id,agent,kind,payload,ts,prev_hash,row_hash) "
                           "VALUES(:r,:a,:k,:p,:t,:ph,:rh) RETURNING id"),
                {"r": run_id, "a": agent, "k": kind, "p": payload_s, "t": ts, "ph": prev_h, "rh": rh},
            ).fetchone()
            return row[0]


def migrate_sqlite_to_postgres(sqlite_path, pg_url, tables=None, batch=1000):
    """Copy core tables from local SQLite DB into PostgresStore idempotently."""
    src = sqlite3.connect(sqlite_path)
    src.row_factory = sqlite3.Row
    dst = PostgresStore(pg_url)
    target_tables = tables or ["series", "docs", "nodes", "edges", "trials", "trade_memos", "runs"]
    counts = {}
    for tbl in target_tables:
        if not src.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl,)).fetchone():
            continue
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
