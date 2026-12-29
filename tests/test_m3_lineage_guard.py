from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Self

import pytest

from sentinel.lineage.ast_lineage import (
    parse_sql_dag_lineage,
    trace_upstream_chain,
)
from sentinel.lineage.sql_guard import (
    execute_safe_diagnostic_sql,
    validate_and_cap_readonly_sql,
)
from sentinel.rag.hybrid_store import (
    chunk_markdown_runbooks,
    index_runbooks_to_postgres,
    search_runbooks_hybrid,
)
from sentinel.warehouse.duckdb_client import DuckDBWarehouse


class _FakeCursor:
    def __init__(self) -> None:
        self.executions: list[tuple[str, tuple[object, ...] | None]] = []
        self.rows: list[tuple[object, ...]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(
        self, query: str, params: tuple[object, ...] | None = None
    ) -> None:
        self.executions.append((query, params))

    def fetchall(self) -> list[tuple[object, ...]]:
        return self.rows


class _FakeConnection:
    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor
        self.committed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return self._cursor

    def commit(self) -> None:
        self.committed = True


class _FakeRouter:
    def __init__(self, embedding_dim: int = 3) -> None:
        self.settings = SimpleNamespace(embedding_dim=embedding_dim)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


def test_sqlglot_tracks_pipeline_and_column_lineage() -> None:
    dag = parse_sql_dag_lineage(Path("pipelines/sql"))
    chain = trace_upstream_chain(dag, "mart.ml_order_features")

    assert [node.file_name for node in chain] == [
        "01_stg_orders_enriched.sql",
        "02_mart_ml_order_features.sql",
    ]
    assert "raw.payments" in chain[0].upstream_tables
    assert chain[0].column_lineage["payment_total"] == [
        "raw.payments.payment_value"
    ]
    assert chain[0].column_lineage["item_count"] == ["raw.order_items.*"]
    assert chain[1].column_lineage["payment_to_cost_ratio"] == [
        "stg.orders_enriched.freight_total",
        "stg.orders_enriched.items_price_total",
        "stg.orders_enriched.payment_total",
    ]


def test_sql_guard_rejects_mutations_and_enforces_row_cap() -> None:
    safe = validate_and_cap_readonly_sql(
        "SELECT order_id, payment_total FROM stg.orders_enriched"
    )
    assert "LIMIT 100" in safe.upper()
    assert "LIMIT 50" in validate_and_cap_readonly_sql(
        "SELECT * FROM stg.orders_enriched LIMIT 500", max_rows=50
    ).upper()
    assert "LIMIT 5" in validate_and_cap_readonly_sql(
        "SELECT * FROM stg.orders_enriched LIMIT 5", max_rows=50
    ).upper()

    invalid_queries = [
        "DROP TABLE raw.orders",
        "DELETE FROM stg.orders_enriched",
        "SELECT 1; DROP SCHEMA mart",
        "WITH changed AS (DELETE FROM raw.orders RETURNING *) SELECT * FROM changed",
        "SELECT * FROM stg.orders_enriched FOR UPDATE",
    ]
    for query in invalid_queries:
        with pytest.raises(ValueError):
            validate_and_cap_readonly_sql(query)

    with pytest.raises(ValueError, match="positive integer"):
        validate_and_cap_readonly_sql("SELECT 1", max_rows=0)
    with pytest.raises(ValueError, match="LIMIT"):
        validate_and_cap_readonly_sql("SELECT 1 LIMIT ?", max_rows=10)


def test_safe_execution_uses_readonly_warehouse_and_row_limit(
    tmp_path: Path,
) -> None:
    warehouse = DuckDBWarehouse(db_path=tmp_path / "diagnostics.duckdb")
    rows = execute_safe_diagnostic_sql(
        warehouse, "SELECT range AS id FROM range(150)"
    )
    assert len(rows) == 50
    assert rows[0] == {"id": 0}


def test_runbook_chunking_and_hybrid_store_calls(tmp_path: Path, monkeypatch) -> None:
    runbooks_dir = tmp_path / "runbooks"
    runbooks_dir.mkdir()
    runbook = runbooks_dir / "example.md"
    runbook.write_text(
        "# Example Runbook\n\n"
        "## Symptoms\n\nA payment spike.\n\n"
        "## Triage\n\nCheck upstream totals.\n",
        encoding="utf-8",
    )
    chunks = chunk_markdown_runbooks(runbooks_dir)
    assert [chunk["section_heading"] for chunk in chunks] == [
        "Symptoms",
        "Triage",
    ]
    assert chunks == chunk_markdown_runbooks(runbooks_dir)

    cursor = _FakeCursor()
    connection = _FakeConnection(cursor)

    @contextmanager
    def fake_connection():
        yield connection

    monkeypatch.setattr(
        "sentinel.rag.hybrid_store.get_pg_conn", fake_connection
    )
    router = _FakeRouter()
    assert index_runbooks_to_postgres(runbooks_dir, router) == 2
    assert connection.committed
    assert len(cursor.executions) == 2
    assert all("ON CONFLICT" in statement for statement, _ in cursor.executions)

    cursor.rows = [
        (
            chunks[0]["chunk_id"],
            "example.md",
            "Symptoms",
            chunks[0]["content"],
            0.032786885,
        )
    ]
    results = search_runbooks_hybrid("payment spike", router, top_k=2)
    assert len(results) == 1
    assert results[0].section_heading == "Symptoms"
    assert results[0].rrf_score == 0.03279
    query, params = cursor.executions[-1]
    assert "FULL OUTER JOIN" in query
    assert "websearch_to_tsquery" in query
    assert params is not None and params[-1] == 2
