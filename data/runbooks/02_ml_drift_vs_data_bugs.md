# Runbook RB-204: Distinguishing Upstream Data Bugs from Genuine Concept Drift

## Triage Protocol

1. Check Pandera contract violations and raw-to-staging ratios first. If a
   schema, null, duplicate-join, or unit-scaling defect exists, classify it as
   `SQL_LOGIC_BUG` or `SCHEMA_CONTRACT_BREAK` and patch SQL. Do not retrain
   `@champion`.
2. Classify as `GENUINE_CONCEPT_DRIFT` only when contracts pass with zero
   violations, distinct `order_id` counts match `raw.orders`, and drift comes
   from real operational shifts such as carrier backlog or regional volume.
3. For genuine concept drift, train a Challenger model in MLflow. Verify that
   overall Brier score improves and `worst_state_brier` does not regress by
   more than 5%.
