from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from sentinel.config import get_settings

_pool: ConnectionPool | None = None
def _configure_connection(conn: psycopg.Connection) -> None:
    register_vector(conn)
def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        settings = get_settings()
        _pool = ConnectionPool(
            conninfo=f"{settings.postgres_dsn}?connect_timeout=2",
            min_size=1,
            max_size=5,
            configure=_configure_connection,
            open=True,
        )
    return _pool
@contextmanager
def get_pg_conn() -> Iterator[psycopg.Connection]:
    pool = get_pool()
    with pool.connection() as conn:
        yield conn
def verify_postgres_health() -> dict[str, object]:
    with get_pg_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
        row = cur.fetchone()
        if not row:
            raise RuntimeError("pgvector extension is not installed in database.")
        vector_version = row[0]
        cur.execute("SELECT '[1,0,0]'::vector <=> '[0,1,0]'::vector;")
        cosine_dist = float(cur.fetchone()[0])
        cur.execute(
            """
                SELECT table_schema || '.' || table_name
                FROM information_schema.tables
                WHERE table_schema IN ('rag', 'audit')
                ORDER BY 1;
                """
        )
        tables = [r[0] for r in cur.fetchall()]
    return {
        "pgvector_version": vector_version,
        "orthogonal_cosine_distance": cosine_dist,
        "initialized_tables": tables,
    }