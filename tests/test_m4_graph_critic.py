import shutil
from pathlib import Path
from unittest.mock import MagicMock

from sentinel.agents.graph import build_sentinel_graph
from sentinel.agents.nodes import SentinelNodes
from sentinel.agents.state import ForensicsOutput, SQLPatchProposal
from sentinel.config import Settings
from sentinel.llm.router import LLMCallResult
from sentinel.warehouse.duckdb_client import DuckDBWarehouse
from sentinel.warehouse.pipeline_runner import run_sql_dag, seed_olist_raw_tables


def test_critic_rejects_destructive_filter_and_self_corrects(
    tmp_path: Path,
) -> None:
    sql_dir = tmp_path / "sql"
    shutil.copytree("pipelines/sql", sql_dir)
    runbooks_dir = tmp_path / "runbooks"
    shutil.copytree("data/runbooks", runbooks_dir)

    warehouse = DuckDBWarehouse(db_path=tmp_path / "m4.duckdb")
    seed_olist_raw_tables(warehouse, n_orders=600, seed=7)
    with warehouse.connect(read_only=False) as conn:
        conn.execute(
            "UPDATE raw.payments "
            "SET payment_value = payment_value * 100.0"
        )
    run_sql_dag(warehouse, sql_dir)

    settings = Settings(
        postgres_password="test-only",
        duckdb_path=tmp_path / "m4.duckdb",
        sql_dir=sql_dir,
        runbooks_dir=runbooks_dir,
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlf.db').as_posix()}",
    )
    mock_router = MagicMock()
    mock_router.settings = settings
    mock_router.embed_texts.return_value = [[0.1] * 768]

    original_sql = (
        sql_dir / "01_stg_orders_enriched.sql"
    ).read_text(encoding="utf-8")
    bad_sql = original_sql.replace(
        "LEFT JOIN payment_totals p ON o.order_id = p.order_id;",
        "LEFT JOIN payment_totals p ON o.order_id = p.order_id "
        "WHERE p.payment_total < 500;",
    )
    good_sql = original_sql.replace(
        "SUM(payment_value) AS payment_total",
        "SUM(payment_value) / 100.0 AS payment_total",
    )
    metadata = LLMCallResult("{}", "mock", False, 50, 30, 10)
    mock_router.complete_structured.side_effect = [
        (
            ForensicsOutput(
                root_cause_class="SQL_LOGIC_BUG",
                root_cause_summary="raw.payments shifted to cents (100x).",
                target_sql_file="01_stg_orders_enriched.sql",
                cited_chunk_ids=[],
            ),
            metadata,
        ),
        (
            SQLPatchProposal(
                target_sql_file="01_stg_orders_enriched.sql",
                patched_sql=bad_sql,
                explanation="filter",
            ),
            metadata,
        ),
        (
            SQLPatchProposal(
                target_sql_file="01_stg_orders_enriched.sql",
                patched_sql=good_sql,
                explanation="divide by 100",
            ),
            metadata,
        ),
    ]

    graph = build_sentinel_graph(
        SentinelNodes(warehouse, mock_router, settings)
    )
    config = {"configurable": {"thread_id": "inc_001"}}
    initial_state = {
        "incident_id": "inc_001",
        "drift_report": {
            "failing_table": "mart.ml_order_features",
            "primary_failing_column": "payment_total",
            "contract_violations": [
                {
                    "column": "payment_total",
                    "check": "greater_than",
                }
            ],
        },
    }
    output = graph.invoke(initial_state, config=config)

    assert output["revision_count"] == 1
    assert output["critic_passed"] is True
    assert output["sql_patch_result"]["row_loss_pct"] == 0.0
    assert output["sql_patch_result"]["contract_violations"] == []
    assert graph.get_state(config).next == ("apply_approved_action",)
