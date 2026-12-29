CREATE OR REPLACE TABLE stg.orders_enriched AS
WITH item_totals AS (
    SELECT
        order_id,
        COUNT(*) AS item_count,
        SUM(price) AS items_price_total,
        SUM(freight_value) AS freight_total,
        MAX(product_weight_g) AS max_item_weight_g
    FROM raw.order_items
    GROUP BY order_id
),
payment_totals AS (
    SELECT
        order_id,
        SUM(payment_value) AS payment_total,  -- removed erroneous /100.0 scaling
        MAX(payment_installments) AS max_installments
    FROM raw.payments
    GROUP BY order_id
)
SELECT
    o.order_id,
    o.customer_id,
    c.customer_state,
    c.distance_km,
    o.order_purchase_ts,
    o.carrier_backlog_idx,
    i.item_count,
    i.items_price_total,
    i.freight_total,
    i.max_item_weight_g,
    p.payment_total,
    p.max_installments,
    o.sla_breached
FROM raw.orders AS o
INNER JOIN raw.customers AS c ON o.customer_id = c.customer_id
INNER JOIN item_totals AS i ON o.order_id = i.order_id
LEFT JOIN payment_totals AS p ON o.order_id = p.order_id;