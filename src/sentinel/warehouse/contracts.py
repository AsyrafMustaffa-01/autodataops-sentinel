from dataclasses import dataclass

import pandas as pd
import pandera.pandas as pa


@dataclass
class ContractViolation:
    column: str
    check: str
    failure_cases_pct: float
    detail: str


MART_FEATURE_SCHEMA = pa.DataFrameSchema(
    columns={
        "order_id": pa.Column(str, unique=True, nullable=False),
        "customer_state": pa.Column(str, nullable=False),
        "item_count": pa.Column(float, pa.Check.ge(1.0), nullable=False),
        "distance_km": pa.Column(
            float, pa.Check.between(1.0, 6000.0), nullable=False
        ),
        "carrier_backlog_idx": pa.Column(float, nullable=False),
        "max_item_weight_g": pa.Column(
            float, pa.Check.between(10.0, 60000.0), nullable=False
        ),
        "freight_total": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "payment_total": pa.Column(
            float, pa.Check.between(1.0, 15000.0), nullable=False
        ),
        "payment_to_cost_ratio": pa.Column(
            float, pa.Check.between(0.5, 2.0), nullable=False
        ),
        "sla_breached": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    coerce=True,
)


def validate_mart_features(df: pd.DataFrame) -> list[ContractViolation]:
    if df.empty:
        return [
            ContractViolation(
                "__table__",
                "non_empty",
                100.0,
                "mart.ml_order_features is empty",
            )
        ]

    try:
        MART_FEATURE_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        violations: list[ContractViolation] = []
        failure_cases = exc.failure_cases
        for (column, check), group in failure_cases.groupby(
            ["column", "check"], dropna=False
        ):
            pct = min(100.0, round(len(group) / len(df) * 100.0, 2))
            violations.append(
                ContractViolation(
                    column=str(column),
                    check=str(check),
                    failure_cases_pct=pct,
                    detail=f"{len(group)} failure cases for '{check}' on '{column}'",
                )
            )
        return violations

    return []
