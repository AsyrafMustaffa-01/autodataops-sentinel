from dataclasses import dataclass

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import brier_score_loss, roc_auc_score

from sentinel.config import get_settings

FEATURE_COLS = [
    "item_count",
    "distance_km",
    "carrier_backlog_idx",
    "max_item_weight_g",
    "freight_total",
    "payment_total",
    "payment_to_cost_ratio",
]
TARGET_COL = "sla_breached"


@dataclass
class ModelEvalSummary:
    run_id: str
    roc_auc: float
    brier_score: float
    worst_state_brier: float
    top_shap_features: dict[str, float]


def _validate_training_data(df: pd.DataFrame, name: str) -> None:
    required = {*FEATURE_COLS, TARGET_COL, "customer_state"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{name} data is missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{name} data must not be empty")
    if df[TARGET_COL].isna().any() or not set(df[TARGET_COL].unique()).issubset(
        {0, 1}
    ):
        raise ValueError(f"{name} target must contain only non-null binary labels")
    features = df[FEATURE_COLS].to_numpy(dtype=float)
    if not np.isfinite(features).all():
        raise ValueError(f"{name} features must contain only finite values")


def train_and_evaluate_lgbm(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    register_as_champion: bool = False,
    tracking_uri: str | None = None,
) -> tuple[lgb.LGBMClassifier, ModelEvalSummary]:
    _validate_training_data(train_df, "Training")
    _validate_training_data(eval_df, "Evaluation")
    if train_df[TARGET_COL].nunique() != 2:
        raise ValueError("Training data must include both target classes")
    if eval_df[TARGET_COL].nunique() != 2:
        raise ValueError("Evaluation data must include both target classes")

    settings = get_settings()
    mlflow.set_tracking_uri(tracking_uri or settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_eval, y_eval = eval_df[FEATURE_COLS], eval_df[TARGET_COL]
    model = lgb.LGBMClassifier(
        n_estimators=80,
        learning_rate=0.06,
        max_depth=3,
        num_leaves=7,
        min_child_samples=30,
        random_state=42,
        n_jobs=2,
        verbose=-1,
    )

    with mlflow.start_run(run_name="lgbm_sla_predictor") as run:
        model.fit(X_train, y_train)
        predictions = model.predict_proba(X_eval)[:, 1]
        auc = float(roc_auc_score(y_eval, predictions))
        brier = float(brier_score_loss(y_eval, predictions))

        eval_copy = eval_df[["customer_state", TARGET_COL]].copy()
        eval_copy["prediction"] = predictions
        state_briers = [
            float(brier_score_loss(group[TARGET_COL], group["prediction"]))
            for _, group in eval_copy.groupby("customer_state")
            if len(group) >= 20 and group[TARGET_COL].nunique() == 2
        ]
        worst_state_brier = max(state_briers) if state_briers else brier

        sample = X_eval.iloc[: min(300, len(X_eval))]
        shap_values = shap.TreeExplainer(model).shap_values(sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif np.asarray(shap_values).ndim == 3:
            shap_values = np.asarray(shap_values)[:, :, 1]
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        shap_importance = {
            column: round(float(value), 4)
            for column, value in sorted(
                zip(FEATURE_COLS, mean_abs_shap, strict=True),
                key=lambda pair: pair[1],
                reverse=True,
            )
        }

        mlflow.log_metrics(
            {
                "roc_auc": auc,
                "brier_score": brier,
                "worst_state_brier": worst_state_brier,
            }
        )
        mlflow.log_dict(shap_importance, "shap_importance.json")
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            pip_requirements=[
                "lightgbm",
                "scikit-learn",
                "pandas",
                "numpy",
            ],
            skops_trusted_types=[
                "collections.OrderedDict",
                "lightgbm.basic.Booster",
                "lightgbm.sklearn.LGBMClassifier",
            ],
        )

        if register_as_champion:
            client = mlflow.MlflowClient()
            registered_model = mlflow.register_model(
                model_info.model_uri, settings.mlflow_model_name
            )
            client.set_registered_model_alias(
                settings.mlflow_model_name,
                "champion",
                registered_model.version,
            )

        summary = ModelEvalSummary(
            run_id=run.info.run_id,
            roc_auc=round(auc, 4),
            brier_score=round(brier, 4),
            worst_state_brier=round(worst_state_brier, 4),
            top_shap_features=shap_importance,
        )

    return model, summary
