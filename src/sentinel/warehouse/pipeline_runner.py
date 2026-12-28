from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.config import get_settings
from sentinel.warehouse.duckdb_client import DuckDBWarehouse


def seed_olist_raw_tables(
    wh: DuckDBWarehouse, n_orders: int = 8000, seed: int = 42
) -> None:
    """Seed deterministic, Olist-shaped synthetic commerce data in raw.* tables."""
    if n_orders < 1:
        raise ValueError("n_orders must be at least 1")

    rng = np.random.default_rng(seed)
    states = np.array(["SP", "RJ", "MG", "RS", "PR", "BA", "PE"])
    state_probs = np.array([0.42, 0.14, 0.12, 0.09, 0.09, 0.08, 0.06])

    n_customers = max(1, int(n_orders * 0.85))
    customer_ids = [f"cust_{index:06d}" for index in range(n_customers)]
    customer_states = rng.choice(states, size=n_customers, p=state_probs)
    base_distance = np.where(
        customer_states == "SP",
        180.0,
        np.where(np.isin(customer_states, ["BA", "PE"]), 1450.0, 520.0),
    )
    distances = np.clip(
        rng.normal(base_distance, 140.0), 15.0, 3800.0
    ).round(2)
    customers_df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "customer_state": customer_states,
            "distance_km": distances,
        }
    )

    order_ids = [f"ord_{index:06d}" for index in range(n_orders)]
    order_customers = rng.choice(customer_ids, size=n_orders, replace=True)
    purchase_times = pd.date_range("2026-01-01", periods=n_orders, freq="45min")
    backlog = np.clip(rng.normal(1.0, 0.25, size=n_orders), 0.3, 2.5).round(3)

    customer_distance = dict(zip(customer_ids, distances, strict=True))
    order_distances = np.array(
        [customer_distance[customer_id] for customer_id in order_customers]
    )
    item_counts = rng.choice([1, 2, 3], size=n_orders, p=[0.78, 0.17, 0.05])
    item_rows: list[dict[str, float | int | str]] = []
    payment_rows: list[dict[str, float | int | str]] = []
    max_weights = np.zeros(n_orders)

    for index, (order_id, item_count) in enumerate(
        zip(order_ids, item_counts, strict=True)
    ):
        prices = np.clip(
            rng.lognormal(4.3, 0.55, size=item_count), 15.0, 1800.0
        ).round(2)
        weights = np.clip(
            rng.lognormal(6.7, 0.7, size=item_count), 100.0, 18000.0
        ).round(0)
        freights = (
            12.0 + order_distances[index] * 0.018 + weights * 0.0015
        ).round(2)
        max_weights[index] = weights.max()
        for item_number in range(item_count):
            item_rows.append(
                {
                    "order_id": order_id,
                    "order_item_id": item_number + 1,
                    "price": float(prices[item_number]),
                    "freight_value": float(freights[item_number]),
                    "product_weight_g": float(weights[item_number]),
                }
            )

        total_value = float((prices + freights).sum())
        payment_rows.append(
            {
                "order_id": order_id,
                "payment_sequential": 1,
                "payment_installments": int(
                    rng.choice([1, 2, 3, 6], p=[0.5, 0.2, 0.2, 0.1])
                ),
                "payment_value": round(total_value, 2),
            }
        )

    logit = (
        -2.4
        + 0.0011 * order_distances
        + 1.35 * (backlog - 1.0)
        + 0.00006 * max_weights
        + rng.normal(0, 0.45, size=n_orders)
    )
    probabilities = 1.0 / (1.0 + np.exp(-logit))
    sla_breached = (rng.random(n_orders) < probabilities).astype(int)
    orders_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "customer_id": order_customers,
            "order_purchase_ts": purchase_times,
            "carrier_backlog_idx": backlog,
            "sla_breached": sla_breached,
        }
    )
    items_df = pd.DataFrame(item_rows)
    payments_df = pd.DataFrame(payment_rows)

    with wh.connect(read_only=False) as conn:
        conn.register("tmp_customers", customers_df)
        conn.register("tmp_orders", orders_df)
        conn.register("tmp_items", items_df)
        conn.register("tmp_payments", payments_df)
        conn.execute(
            "CREATE OR REPLACE TABLE raw.customers AS SELECT * FROM tmp_customers"
        )
        conn.execute(
            "CREATE OR REPLACE TABLE raw.orders AS SELECT * FROM tmp_orders"
        )
        conn.execute(
            "CREATE OR REPLACE TABLE raw.order_items AS SELECT * FROM tmp_items"
        )
        conn.execute(
            "CREATE OR REPLACE TABLE raw.payments AS SELECT * FROM tmp_payments"
        )


def run_sql_dag(
    wh: DuckDBWarehouse, sql_dir: Path | None = None
) -> list[str]:
    folder = Path(sql_dir) if sql_dir is not None else get_settings().sql_dir
    if not folder.is_dir():
        raise FileNotFoundError(f"SQL pipeline directory does not exist: {folder}")

    sql_files = sorted(folder.glob("*.sql"))
    if not sql_files:
        raise FileNotFoundError(f"No SQL pipeline files found in: {folder}")

    executed: list[str] = []
    with wh.connect(read_only=False) as conn:
        conn.execute("BEGIN TRANSACTION")
        try:
            for sql_file in sql_files:
                conn.execute(sql_file.read_text(encoding="utf-8"))
                executed.append(sql_file.name)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    return executed
