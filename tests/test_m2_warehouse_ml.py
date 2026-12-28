from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from sentinel.config import get_settings
from sentinel.ml.drift_monitor import (
    compute_psi,
    evaluate_pipeline_and_drift,
)
from sentinel.ml.sla_model import (
    FEATURE_COLS,
    train_and_evaluate_lgbm,
)
from sentinel.warehouse.contracts import validate_mart_features
from sentinel.warehouse.duckdb_client import DuckDBWarehouse
from sentinel.warehouse.pipeline_runner import run_sql_dag, seed_olist_raw_tables


def test_sql_dag_contracts_model_and_drift_detection(tmp_path: Path) -> None:
    warehouse = DuckDBWarehouse(db_path=tmp_path / "m2.duckdb")
    seed_olist_raw_tables(warehouse, n_orders=2000, seed=42)
    executed = run_sql_dag(warehouse, Path("pipelines/sql"))
    assert executed == [
        "01_stg_orders_enriched.sql",
        "02_mart_ml_order_features.sql",
    ]

    with warehouse.connect(read_only=True) as conn:
        features = conn.execute(
            "SELECT * FROM mart.ml_order_features ORDER BY order_purchase_ts"
        ).df()
    assert len(features) == 2000
    assert validate_mart_features(features) == []

    reference, current = features.iloc[:1400].copy(), features.iloc[1400:].copy()
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.MlflowClient(tracking_uri).create_experiment(
        get_settings().mlflow_experiment_name,
        artifact_location=(tmp_path / "mlflow_artifacts").as_uri(),
    )
    model, summary = train_and_evaluate_lgbm(
        reference,
        current,
        register_as_champion=True,
        tracking_uri=tracking_uri,
    )
    assert summary.roc_auc > 0.65
    assert summary.run_id
    assert summary.top_shap_features
    champion = mlflow.MlflowClient(tracking_uri).get_model_version_by_alias(
        get_settings().mlflow_model_name, "champion"
    )
    assert champion.version

    reference_predictions = model.predict_proba(reference[FEATURE_COLS])[:, 1]
    current_predictions = model.predict_proba(current[FEATURE_COLS])[:, 1]
    baseline = evaluate_pipeline_and_drift(
        reference, current, reference_predictions, current_predictions
    )
    assert baseline.incident_triggered is False

    corrupted = current.copy()
    corrupted["payment_total"] *= 100.0
    corrupted["payment_to_cost_ratio"] *= 100.0
    corrupted_predictions = model.predict_proba(corrupted[FEATURE_COLS])[:, 1]
    report = evaluate_pipeline_and_drift(
        reference, corrupted, reference_predictions, corrupted_predictions
    )
    assert report.incident_triggered is True
    assert report.feature_psi["payment_total"] > 0.5
    assert report.contract_violations


def test_contract_and_psi_handle_bad_and_constant_distributions() -> None:
    assert validate_mart_features(pd.DataFrame())[0].column == "__table__"
    assert compute_psi(np.ones(100), np.ones(100)) == 0.0
    assert compute_psi(np.ones(100), np.full(100, 2.0)) > 0.25
    assert compute_psi(np.array([np.nan]), np.array([1.0])) == 1.0


def test_invalid_sql_directory_and_order_count_fail_explicitly(
    tmp_path: Path,
) -> None:
    warehouse = DuckDBWarehouse(db_path=tmp_path / "m2.duckdb")
    with pytest.raises(FileNotFoundError, match="No SQL pipeline files"):
        run_sql_dag(warehouse, tmp_path)
    with pytest.raises(ValueError, match="n_orders"):
        seed_olist_raw_tables(warehouse, n_orders=0)
