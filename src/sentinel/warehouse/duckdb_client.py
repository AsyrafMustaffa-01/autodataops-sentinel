import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb

from sentinel.config import get_settings

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_]+$")
class DuckDBWarehouse:
    """Manages the analytical DuckDB warehouse and isolated remediation sandboxes."""
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or get_settings().duckdb_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_medallion_schemas()
    def connect(self, read_only: bool = False) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path), read_only=read_only)
    def _init_medallion_schemas(self) -> None:
        with self.connect(read_only=False) as conn:
            conn.execute("CREATE SCHEMA IF NOT EXISTS raw;")
            conn.execute("CREATE SCHEMA IF NOT EXISTS stg;")
            conn.execute("CREATE SCHEMA IF NOT EXISTS mart;")
    @contextmanager
    def ephemeral_sandbox(self, run_id: str) -> Iterator[tuple[duckdb.DuckDBPyConnection,
        str]]:
        """Creates an isolated sandbox schema so agent SQL patches never mutate prod
            tables."""
        if not _SAFE_ID_RE.match(run_id):
            raise ValueError(f"Unsafe sandbox identifier: {run_id}")
        schema_name = f"sandbox_{run_id}"
        conn = self.connect(read_only=False)
        try:
            conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema_name};")
            yield conn, schema_name
        finally:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema_name} CASCADE;")
            conn.close()