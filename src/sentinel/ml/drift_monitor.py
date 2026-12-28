from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from sentinel.ml.sla_model import FEATURE_COLS
from sentinel.warehouse.contracts import ContractViolation, validate_mart_features


@dataclass
class DriftReport:
    incident_triggered: bool
    failing_table: str
    primary_failing_column: str
    contract_violations: list[dict[str, Any]]
    feature_psi: dict[str, float]
    prediction_psi: float
    ks_p_value: float


def _finite_values(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    return array[np.isfinite(array)]


def compute_psi(
    reference: np.ndarray, current: np.ndarray, buckets: int = 10
) -> float:
    if buckets < 2:
        raise ValueError("buckets must be at least 2")

    ref_clean = _finite_values(reference)
    cur_clean = _finite_values(current)
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 1.0

    quantiles = np.linspace(0, 100, buckets + 1)
    breakpoints = np.unique(np.percentile(ref_clean, quantiles))
    if len(breakpoints) == 1:
        value = breakpoints[0]
        margin = max(abs(value) * 1e-6, 1e-6)
        breakpoints = np.array(
            [-np.inf, value - margin, value + margin, np.inf]
        )
    else:
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf

    ref_counts, _ = np.histogram(ref_clean, bins=breakpoints)
    cur_counts, _ = np.histogram(cur_clean, bins=breakpoints)
    ref_pct = np.clip(ref_counts / len(ref_clean), 1e-4, 1.0)
    cur_pct = np.clip(cur_counts / len(cur_clean), 1e-4, 1.0)
    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return round(float(psi), 4)


def _ks_p_value(reference: np.ndarray, current: np.ndarray) -> float:
    ref_clean = _finite_values(reference)
    cur_clean = _finite_values(current)
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 0.0 if len(ref_clean) != len(cur_clean) else 1.0
    return round(float(ks_2samp(ref_clean, cur_clean).pvalue), 6)


def evaluate_pipeline_and_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    ref_preds: np.ndarray,
    cur_preds: np.ndarray,
    psi_threshold: float = 0.25,
) -> DriftReport:
    if psi_threshold < 0:
        raise ValueError("psi_threshold must be non-negative")

    violations: list[ContractViolation] = validate_mart_features(cur_df)
    feature_psi: dict[str, float] = {}
    for column in FEATURE_COLS:
        if column in ref_df.columns and column in cur_df.columns:
            feature_psi[column] = compute_psi(
                pd.to_numeric(ref_df[column], errors="coerce").to_numpy(),
                pd.to_numeric(cur_df[column], errors="coerce").to_numpy(),
            )
        else:
            feature_psi[column] = 9.99

    prediction_psi = compute_psi(ref_preds, cur_preds)
    ks_p_value = _ks_p_value(ref_preds, cur_preds)
    max_feature = max(feature_psi, key=feature_psi.get)
    triggered = (
        bool(violations)
        or feature_psi[max_feature] >= psi_threshold
        or prediction_psi >= psi_threshold
    )
    primary_column = violations[0].column if violations else max_feature

    return DriftReport(
        incident_triggered=triggered,
        failing_table="mart.ml_order_features",
        primary_failing_column=primary_column,
        contract_violations=[asdict(violation) for violation in violations],
        feature_psi=feature_psi,
        prediction_psi=prediction_psi,
        ks_p_value=ks_p_value,
    )
