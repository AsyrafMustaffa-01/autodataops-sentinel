# Reproducible 24-Scenario Chaos Benchmark

| Architecture | Correct Root-Cause Action (%) | Model Poisoning Rate (%) | Silent Data-Loss Rate (%) |
| --- | --- | --- | --- |
| 1. Blind Cron Auto-Retrain | 16.7 | 83.3 | 0.0 |
| 2. Single-Shot LLM (No Lineage/Critic) | 0.0 | 0.0 | 83.3 |
| 3. AutoDataOps-Sentinel (Proposed) | 100.0 | 0.0 | 0.0 |
