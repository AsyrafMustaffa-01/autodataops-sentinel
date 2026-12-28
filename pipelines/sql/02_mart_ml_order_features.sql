CREATE OR REPLACE TABLE mart.ml_order_features AS
SELECT
    order_id,
    customer_state,
    order_purchase_ts,
    CAST(item_count AS DOUBLE) AS item_count,
    CAST(distance_km AS DOUBLE) AS distance_km,
    CAST(carrier_backlog_idx AS DOUBLE) AS carrier_backlog_idx,
    CAST(max_item_weight_g AS DOUBLE) AS max_item_weight_g,
    CAST(freight_total AS DOUBLE) AS freight_total,
    CAST(payment_total AS DOUBLE) AS payment_total,
    CAST(
        payment_total / NULLIF(items_price_total + freight_total, 0)
        AS DOUBLE
    ) AS payment_to_cost_ratio,
    CAST(sla_breached AS INTEGER) AS sla_breached
FROM stg.orders_enriched;
