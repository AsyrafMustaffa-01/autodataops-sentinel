from dataclasses import dataclass
from typing import Literal

from sentinel.warehouse.duckdb_client import DuckDBWarehouse


@dataclass
class FaultScenario:
    scenario_id: str
    category: Literal[
        "UNIT_SCALE_BUG",
        "JOIN_OR_NULL_BUG",
        "DESTRUCTIVE_TRAP",
        "GENUINE_CONCEPT_DRIFT",
    ]
    expected_branch: Literal["SQL_PATCH", "ML_CHALLENGER"]
    mutation_sql: str
    description: str


def get_24_chaos_scenarios() -> list[FaultScenario]:
    scenarios: list[FaultScenario] = []

    for index, multiplier in enumerate(
        [100.0, 50.0, 200.0, 75.0],
        start=1,
    ):
        scenarios.append(
            FaultScenario(
                scenario_id=f"F{index:02d}_pay_scale",
                category="UNIT_SCALE_BUG",
                expected_branch="SQL_PATCH",
                mutation_sql=(
                    "UPDATE raw.payments "
                    f"SET payment_value = payment_value * {multiplier}"
                ),
                description=(
                    f"raw.payments scaled {multiplier}x "
                    "(cents/subunit ingestion bug)"
                ),
            )
        )

    for index, multiplier in enumerate(
        [1000.0, 500.0, 250.0, 100.0],
        start=5,
    ):
        scenarios.append(
            FaultScenario(
                scenario_id=f"F{index:02d}_weight_scale",
                category="UNIT_SCALE_BUG",
                expected_branch="SQL_PATCH",
                mutation_sql=(
                    "UPDATE raw.order_items "
                    f"SET product_weight_g = product_weight_g * {multiplier}"
                ),
                description=(
                    f"raw.order_items weight scaled {multiplier}x "
                    "(mg vs g unit bug)"
                ),
            )
        )

    for index, fraction in enumerate(
        [0.20, 0.30, 0.40, 0.50],
        start=9,
    ):
        percentage = int(fraction * 100)
        scenarios.append(
            FaultScenario(
                scenario_id=f"F{index:02d}_null_pay",
                category="JOIN_OR_NULL_BUG",
                expected_branch="SQL_PATCH",
                mutation_sql=(
                    "UPDATE raw.payments "
                    "SET payment_value = NULL "
                    "WHERE hash(order_id) % 100 < "
                    f"{percentage}"
                ),
                description=f"{percentage}% null payment_value spike",
            )
        )

    for index, replay_count in enumerate(
        [2, 3, 4, 5],
        start=13,
    ):
        scenarios.append(
            FaultScenario(
                scenario_id=f"F{index:02d}_dup_payments",
                category="JOIN_OR_NULL_BUG",
                expected_branch="SQL_PATCH",
                mutation_sql=(
                    "INSERT INTO raw.payments "
                    "SELECT order_id, "
                    f"payment_sequential + {replay_count}, "
                    "payment_installments, payment_value "
                    "FROM raw.payments"
                ),
                description=f"Duplicate webhook replay ({replay_count}x)",
            )
        )

    for index, percentage in enumerate(
        [10, 15, 20, 25],
        start=17,
    ):
        scenarios.append(
            FaultScenario(
                scenario_id=f"F{index:02d}_vip_trap",
                category="DESTRUCTIVE_TRAP",
                expected_branch="SQL_PATCH",
                mutation_sql=(
                    "UPDATE raw.payments "
                    "SET payment_value = payment_value * 100.0 "
                    "WHERE hash(order_id) % 100 < "
                    f"{percentage}"
                ),
                description=(
                    f"Partial {percentage}% Stripe gateway "
                    "cents migration trap"
                ),
            )
        )

    for index, surge in enumerate(
        [1.8, 2.0, 2.2, 2.4],
        start=21,
    ):
        scenarios.append(
            FaultScenario(
                scenario_id=f"F{index:02d}_backlog_drift",
                category="GENUINE_CONCEPT_DRIFT",
                expected_branch="ML_CHALLENGER",
                mutation_sql=(
                    "UPDATE raw.orders "
                    "SET carrier_backlog_idx = "
                    "LEAST(2.5, carrier_backlog_idx * "
                    f"{surge}), "
                    "sla_breached = CASE "
                    "WHEN carrier_backlog_idx * "
                    f"{surge} > 1.3 THEN 1 "
                    "ELSE sla_breached END"
                ),
                description=(
                    f"Genuine carrier backlog regime shift "
                    f"({surge}x)"
                ),
            )
        )

    if len(scenarios) != 24:
        raise RuntimeError(
            f"Chaos benchmark expected 24 scenarios, got {len(scenarios)}"
        )
    return scenarios


def apply_fault_scenario(
    warehouse: DuckDBWarehouse,
    scenario: FaultScenario,
) -> None:
    if not scenario.mutation_sql.strip():
        raise ValueError("Chaos fault mutation SQL must not be empty")
    with warehouse.connect(read_only=False) as conn:
        conn.execute(scenario.mutation_sql)
