# Runbook RB-101: Payment Unit Mismatches & Join Fan-Out

## Symptoms

`mart.ml_order_features.payment_total` or `payment_to_cost_ratio` spikes about
100x overnight, triggering Pandera upper-bound violations (`> 15000`) and
`PSI > 0.50`.

## Approved Remediation Policy

1. Compare the median of `raw.payments.payment_value` with
   `raw.order_items.price`. If payments are in cents while item prices are in
   currency units, normalize in `01_stg_orders_enriched.sql` with
   `SUM(payment_value) / 100.0 AS payment_total`.
2. Never add `WHERE payment_total < 15000` or `WHERE payment_total IS NOT NULL`
   to suppress alerts. Dropping valid orders violates Governance Invariant
   G-01: distinct `order_id` loss must not exceed 1%.
