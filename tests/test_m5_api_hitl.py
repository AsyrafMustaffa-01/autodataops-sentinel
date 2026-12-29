import shutil
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from sentinel.agents.graph import build_sentinel_graph
from sentinel.agents.nodes import SentinelNodes
from sentinel.agents.state import ForensicsOutput, SQLPatchProposal
from sentinel.api.main import create_app
from sentinel.config import Settings
from sentinel.llm.router import LLMCallResult
from sentinel.warehouse.duckdb_client import DuckDBWarehouse
from sentinel.warehouse.pipeline_runner import run_sql_dag, seed_olist_raw_tables


def test_fastapi_hitl_pause_and_approve_writes_sql_patch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sql_dir = tmp_path / "sql"
    shutil.copytree("pipelines/sql", sql_dir)
    runbooks_dir = tmp_path / "runbooks"
    shutil.copytree("data/runbooks", runbooks_dir)

    warehouse = DuckDBWarehouse(db_path=tmp_path / "m5.duckdb")
    seed_olist_raw_tables(warehouse, n_orders=400, seed=11)
    with warehouse.connect(read_only=False) as conn:
        conn.execute(
            "UPDATE raw.payments "
            "SET payment_value = payment_value * 100.0"
        )
    run_sql_dag(warehouse, sql_dir)

    settings = Settings(
        postgres_password="test-only",
        duckdb_path=tmp_path / "m5.duckdb",
        sql_dir=sql_dir,
        runbooks_dir=runbooks_dir,
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlf.db').as_posix()}",
    )
    good_sql = (
        sql_dir / "01_stg_orders_enriched.sql"
    ).read_text(encoding="utf-8").replace(
        "SUM(payment_value) AS payment_total",
        "SUM(payment_value) / 100.0 AS payment_total",
    )
    mock_router = MagicMock()
    mock_router.settings = settings
    mock_router.embed_texts.return_value = [[0.1] * 768]
    metadata = LLMCallResult("{}", "mock", False, 20, 20, 5)
    mock_router.complete_structured.side_effect = [
        (
            ForensicsOutput(
                root_cause_class="SQL_LOGIC_BUG",
                root_cause_summary="cents",
                target_sql_file="01_stg_orders_enriched.sql",
                cited_chunk_ids=[],
            ),
            metadata,
        ),
        (
            SQLPatchProposal(
                target_sql_file="01_stg_orders_enriched.sql",
                patched_sql=good_sql,
                explanation="divide cents by 100",
            ),
            metadata,
        ),
    ]

    graph = build_sentinel_graph(
        SentinelNodes(warehouse, mock_router, settings)
    )
    audit_cursor = MagicMock()
    audit_connection = MagicMock()
    audit_connection.cursor.return_value.__enter__.return_value = audit_cursor

    @contextmanager
    def fake_audit_connection():
        yield audit_connection

    monkeypatch.setattr(
        "sentinel.agents.nodes.get_pg_conn",
        fake_audit_connection,
    )
    test_app = create_app(custom_graph=graph, settings=settings)

    with TestClient(test_app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        create_response = client.post(
            "/api/v1/incidents",
            json={
                "incident_id": "inc_api_01",
                "drift_report": {
                    "failing_table": "mart.ml_order_features",
                    "primary_failing_column": "payment_total",
                    "contract_violations": [
                        {"column": "payment_total"}
                    ],
                },
            },
        )
        assert create_response.status_code == 200
        assert create_response.json()["next_node"] == [
            "apply_approved_action"
        ]

        duplicate_response = client.post(
            "/api/v1/incidents",
            json={
                "incident_id": "inc_api_01",
                "drift_report": {},
            },
        )
        assert duplicate_response.status_code == 409

        status_before = client.get("/api/v1/incidents/inc_api_01")
        assert status_before.status_code == 200
        assert status_before.json()["applied_status"] == (
            "AWAITING_HUMAN_APPROVAL"
        )

        rejected = client.post(
            "/api/v1/incidents/inc_api_01/decision",
            json={
                "decision": "APPROVED",
                "reviewer_notes": "Verified 0% row loss.",
            },
        )
        assert rejected.status_code == 200
        assert rejected.json()["applied_status"] == (
            "SQL_PATCH_WRITTEN:01_stg_orders_enriched.sql"
        )
        audit_args = audit_cursor.execute.call_args.args
        assert "INSERT INTO audit.incident_resolutions" in audit_args[0]
        audit_params = audit_args[1]
        assert audit_params[0] == "inc_api_01"
        assert audit_params[4] == "APPROVED"
        assert audit_params[5] >= 0
        assert audit_params[6] >= 0

        approved_again = client.post(
            "/api/v1/incidents/inc_api_01/decision",
            json={"decision": "APPROVED"},
        )
        assert approved_again.status_code == 409

    patched_sql = (
        sql_dir / "01_stg_orders_enriched.sql"
    ).read_text(encoding="utf-8")
    assert "/ 100.0" in patched_sql
