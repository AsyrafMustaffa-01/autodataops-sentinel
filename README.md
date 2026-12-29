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
Copy-Item .env.example .env
# Set POSTGRES_PASSWORD to a local password and add free-tier GEMINI_API_KEY
# and/or GROQ_API_KEY to .env

docker compose up -d --build
uv sync
uv run pytest tests/test_m1_foundation.py -v
uv run python scripts/smoke_test_m1.py
```

## Milestone 2: Warehouse, SLA Model & Drift Checks

The second milestone seeds deterministic Olist-shaped data into DuckDB, runs
the `raw -> stg -> mart` SQL pipeline, validates mart features, trains a
LightGBM SLA model with MLflow metrics and SHAP feature importance, and checks
for contract failures and distribution drift.

```powershell
uv run pytest tests/test_m2_warehouse_ml.py -v
```

The test uses temporary DuckDB and SQLite MLflow stores, so it does not require
the Docker services or external data.

## Milestone 3: SQL Lineage, Diagnostic Guard & Runbook Search

Milestone 3 traces table and column dependencies through the SQL DAG, validates
diagnostic queries as read-only SELECT statements with a strict row cap, and
indexes Markdown runbooks for pgvector + PostgreSQL full-text Reciprocal Rank
Fusion search.

```powershell
uv run pytest tests/test_m3_lineage_guard.py -v
```

The tests use temporary DuckDB databases and mocked embedding/PostgreSQL
connections. Persistent runbook indexing and retrieval require the configured
PostgreSQL/pgvector service and Ollama embedding endpoint.

## Milestone 4: Remediation Graph & Governance Critic

Milestone 4 combines SQL lineage, runbook forensics, isolated DuckDB sandbox
verification, ML challenger evaluation, bounded self-correction, and a
human-approval interrupt in a LangGraph workflow.

```powershell
uv run pytest tests/test_m4_graph_critic.py -v
```

Approved SQL patches are not applied to the source SQL files until the graph is
explicitly resumed with `human_decision="APPROVED"` after the human Gate.

## Milestone 5: FastAPI & Durable Human-in-the-Loop

Milestone 5 exposes incident triage and reviewer decisions through FastAPI:

```text
POST /api/v1/incidents
GET  /api/v1/incidents/{incident_id}
POST /api/v1/incidents/{incident_id}/decision
GET  /health
```

PostgreSQL `PostgresSaver` checkpoints are used when available; the service
falls back to memory checkpoints for local development. The `/decision`
endpoint rejects decisions for incidents that are missing or not awaiting
approval and prevents duplicate decisions.

```powershell
uv run pytest tests/test_m5_api_hitl.py -v
uv run uvicorn sentinel.api.main:app --host 0.0.0.0 --port 8000
```
