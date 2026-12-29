from typing import Any

import sqlglot
from sqlglot import exp

from sentinel.warehouse.duckdb_client import DuckDBWarehouse

_FORBIDDEN_EXPRESSIONS = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Copy,
    exp.Pragma,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Set,
    exp.Use,
    exp.Attach,
    exp.Detach,
    exp.Analyze,
    exp.Install,
    exp.Into,
    exp.Lock,
)


def validate_and_cap_readonly_sql(sql: str, max_rows: int = 100) -> str:
    if type(max_rows) is not int or max_rows < 1:
        raise ValueError("max_rows must be a positive integer")

    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.ParseError as exc:
        raise ValueError(f"Invalid diagnostic SQL: {exc}") from exc
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Exactly one read-only SELECT statement is allowed.")

    tree = statements[0]
    if tree.find(*_FORBIDDEN_EXPRESSIONS):
        raise ValueError(
            "Mutating or state-changing SQL expressions are forbidden in diagnostics."
        )
    if tree.key not in {"select", "union"}:
        raise ValueError("Diagnostic query must be a SELECT statement.")

    limit = tree.args.get("limit")
    if limit is None:
        tree = tree.limit(max_rows)
        limit = tree.args["limit"]
    else:
        expression = limit.expression
        if not isinstance(expression, exp.Literal) or expression.is_string:
            raise ValueError("Diagnostic LIMIT must be a non-negative integer literal.")
        try:
            requested_rows = int(expression.this)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Diagnostic LIMIT must be a non-negative integer literal."
            ) from exc
        if requested_rows < 0:
            raise ValueError("Diagnostic LIMIT must be non-negative.")
        if requested_rows > max_rows:
            limit.set("expression", exp.Literal.number(max_rows))

    return tree.sql(dialect="duckdb")


def execute_safe_diagnostic_sql(
    wh: DuckDBWarehouse, sql: str
) -> list[dict[str, Any]]:
    safe_sql = validate_and_cap_readonly_sql(sql, max_rows=50)
    with wh.connect(read_only=True) as conn:
        frame = conn.execute(safe_sql).df()
    return frame.to_dict(orient="records")


def profile_warehouse_layers(wh: DuckDBWarehouse) -> dict[str, Any]:
    queries = {
        "raw_orders_count": (
            "SELECT COUNT(*) AS n, COUNT(DISTINCT order_id) AS distinct_orders "
            "FROM raw.orders"
        ),
        "raw_payments_stats": (
            "SELECT COUNT(*) AS n, ROUND(MEDIAN(payment_value), 2) AS p50_pay, "
            "ROUND(MAX(payment_value), 2) AS max_pay FROM raw.payments"
        ),
        "raw_items_stats": (
            "SELECT ROUND(MEDIAN(price + freight_value), 2) AS p50_item_cost "
            "FROM raw.order_items"
        ),
        "stg_orders_stats": (
            "SELECT COUNT(*) AS n, COUNT(DISTINCT order_id) AS distinct_orders, "
            "ROUND(MEDIAN(payment_total), 2) AS p50_pay, "
            "SUM(CASE WHEN payment_total IS NULL THEN 1 ELSE 0 END) "
            "AS null_payments FROM stg.orders_enriched"
        ),
        "mart_features_stats": (
            "SELECT COUNT(*) AS n, COUNT(DISTINCT order_id) AS distinct_orders, "
            "ROUND(MEDIAN(payment_to_cost_ratio), 3) AS p50_ratio, "
            "ROUND(MEDIAN(carrier_backlog_idx), 3) AS p50_backlog "
            "FROM mart.ml_order_features"
        ),
    }
    summary: dict[str, Any] = {}
    with wh.connect(read_only=True) as conn:
        for key, query in queries.items():
            rows = conn.execute(query).df().to_dict(orient="records")
            if not rows:
                raise RuntimeError(f"Warehouse profile query returned no rows: {key}")
            summary[key] = rows[0]
    return summary
