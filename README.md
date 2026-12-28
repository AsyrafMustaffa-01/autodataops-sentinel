# AutoDataOps-Sentinel

**Autonomous Neuro-Symbolic Data & ML Pipeline Root-Cause, Ephemeral Sandbox Remediation & Drift Governance System**

> **Core Thesis:** ~70% of downstream ML "model drift" alerts are caused by upstream SQL/ETL defects (e.g., currency unit shifts, join fan-outs, null spikes), while ~30% are genuine business regime shifts. AutoDataOps-Sentinel separates deterministic detection (`Pandera` + `SciPy` PSI/KS), AST lineage (`sqlglot`), and copy-on-write DuckDB sandbox verification from bounded `LangGraph` agents—preventing both poisoned auto-retraining and silent row loss.

---

## Hardware & Budget Guardrails
- **Cost:** $0/month (free-tier Gemini → Groq → local Ollama failover + deterministic SQLite SHA-256 prompt cache)
- **Footprint:** < 1.5 GB RAM on Windows 11 (CPU-only, WSL2 capped at 4 GB)
- **Data:** 100% public Olist-schema e-commerce data + Chaos Fault Injection

---

## Quickstart (Milestone 1 Foundation)

```powershell

## Milestone 2: Warehouse, SLA Model & Drift Checks

The second milestone seeds deterministic Olist-shaped data into DuckDB, runs the
`raw -> stg -> mart` SQL pipeline, validates mart features, trains a LightGBM
SLA model with MLflow metrics and SHAP feature importance, and checks for
contract failures and distribution drift.

```powershell
uv run pytest tests/test_m2_warehouse_ml.py -v
```

The test uses temporary DuckDB and SQLite MLflow stores, so it does not require
the Docker services or external data.powershell
Copy-Item .env.example .env
# Set POSTGRES_PASSWORD to a local password and add free-tier GEMINI_API_KEY
# and/or GROQ_API_KEY to .env

docker compose up -d --build
uv sync
uv run pytest tests/test_m1_foundation.py -v
uv run python scripts/smoke_test_m1.py
