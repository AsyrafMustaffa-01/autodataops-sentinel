from sentinel.config import get_settings
from sentinel.llm.router import LLMRouter
from sentinel.ml.sla_model import train_and_evaluate_lgbm
from sentinel.rag.hybrid_store import index_runbooks_to_postgres
from sentinel.warehouse.duckdb_client import DuckDBWarehouse
from sentinel.warehouse.pipeline_runner import run_sql_dag, seed_olist_raw_tables


def main() -> None:
    settings = get_settings()
    warehouse = DuckDBWarehouse(settings.duckdb_path)

    print("1. Seeding Olist multi-table warehouse (8,000 orders)...")
    seed_olist_raw_tables(warehouse, n_orders=8000, seed=42)
    run_sql_dag(warehouse, settings.sql_dir)

    print(
        "2. Training and registering @champion LightGBM "
        "SLA model in MLflow..."
    )
    with warehouse.connect(read_only=True) as conn:
        frame = conn.execute(
            "SELECT * FROM mart.ml_order_features "
            "ORDER BY order_purchase_ts"
        ).df()
    split = int(len(frame) * 0.75)
    if split < 20 or len(frame) - split < 20:
        raise RuntimeError("Demo data is too small to train an SLA model")
    _, summary = train_and_evaluate_lgbm(
        frame.iloc[:split],
        frame.iloc[split:],
        register_as_champion=True,
        tracking_uri=settings.mlflow_tracking_uri,
    )
    print(
        "   Champion registered -> "
        f"ROC-AUC={summary.roc_auc}, Brier={summary.brier_score}"
    )

    print(
        "3. Indexing Markdown SLA runbooks into PostgreSQL "
        "(pgvector + FTS)..."
    )
    router = LLMRouter(settings)
    try:
        chunk_count = index_runbooks_to_postgres(
            settings.runbooks_dir,
            router,
        )
    except Exception as exc:  # noqa: BLE001
        print(
            "   PostgreSQL runbook indexing unavailable "
            f"({type(exc).__name__}: {exc}). "
            "Local runbook fallback remains enabled."
        )
    else:
        print(
            f"   Indexed {chunk_count} runbook sections. "
            "Ready for live demo!"
        )


if __name__ == "__main__":
    main()
