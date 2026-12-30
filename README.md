# AutoDataOps-Sentinel

**Autonomous Neuro-Symbolic Data & ML Pipeline Root-Cause, Ephemeral Sandbox Remediation & Drift Governance System**

> **Core Thesis:** ~70% of downstream ML "model drift" alerts are caused by upstream SQL/ETL defects (e.g., currency unit shifts, join fan-outs, null spikes), while ~30% are genuine business regime shifts. AutoDataOps-Sentinel separates deterministic detection (`Pandera` + `SciPy` PSI/KS), AST lineage (`sqlglot`), and copy-on-write DuckDB sandbox verification from bounded `LangGraph` agents—preventing both poisoned auto-retraining and silent row loss.

---

## Hardware & Budget Guardrails

- **Cost:** $0/month (free-tier Gemini → Groq → local Ollama failover + deterministic SQLite SHA-256 prompt cache)
- **Footprint:** < 1.5 GB RAM on Windows 11 (CPU-only, WSL2 capped at 4 GB)
- **Data:** 100% public Olist-schema e-commerce data + Chaos Fault Injection

---

## Architecture

<img width="462" height="796" alt="image" src="https://github.com/user-attachments/assets/ec225c93-0efa-4e46-a873-4b240a8b4731" />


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

## Milestone 7: Chaos Benchmarks and Full Docker Stack

The offline benchmark runs 24 reproducible SQL/data and concept-drift faults
against blind retraining, a naive filter-based fixer, and AutoDataOps-Sentinel.

```powershell
uv run pytest tests/test_m7_chaos_eval.py -v
uv run python evals/run_benchmarks.py
```

Docker starts PostgreSQL/pgvector, MLflow, the FastAPI service, and the
Streamlit cockpit:

```powershell
docker compose up -d --build
```

Architecture decisions are recorded in
[ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md).

## Milestone 6: Streamlit Incident Cockpit

Milestone 6 provides a live fault-simulation dashboard for SQL defects and
concept drift. It shows feature PSI, SQL lineage, sandbox diffs or challenger
SHAP drivers, and Human-in-the-Loop sign-off.

```powershell
uv run python scripts/bootstrap_demo.py
uv run uvicorn sentinel.api.main:app --host 0.0.0.0 --port 8000
uv run streamlit run src/sentinel/ui/app.py
```

Set `SENTINEL_API_URL` when the FastAPI service runs on a host or port other
than `http://localhost:8000`.

## Architecture

```mermaid
flowchart LR
    UI["Streamlit Cockpit"] --> API["FastAPI HITL Service"]
    API --> Graph["LangGraph Remediation Graph"]
    Graph --> DuckDB["DuckDB raw / stg / mart"]
    Graph --> Lineage["SQLGlot AST Lineage"]
    Graph --> Critic["Sandbox + Governance Critic"]
    Critic --> Patch["Verified SQL Patch"]
    Critic --> Challenger["MLflow Challenger"]
    Graph --> Audit["PostgreSQL Audit & Checkpoints"]
    MLflow["MLflow 3.19"] --> Challenger
    Postgres["PostgreSQL 16 + pgvector"] --> Audit
    Postgres --> RAG["Runbook pgvector / FTS"]
```

## Reproducible chaos benchmark

The benchmark is generated from the 24 injected scenarios in
`evals/fault_injector.py` and exported to
[benchmark_results.md](evals/benchmark_results.md) and
[benchmark_results.json](evals/benchmark_results.json).

| Architecture | Correct Root-Cause Action | Model Poisoning | Silent Data Loss |
|---|---:|---:|---:|
| Blind Cron Auto-Retrain | 16.7% | 83.3% | 0.0% |
| Single-Shot LLM | 0.0% | 0.0% | 83.3% |
| AutoDataOps-Sentinel | 100.0% | 0.0% | 0.0% |

Run `uv run python evals/run_benchmarks.py` and compare the regenerated JSON
and Markdown files; every row is recomputed across all 24 scenarios.

## 60-second local demo

1. Copy the environment template and set a local PostgreSQL password:
   `Copy-Item .env.example .env`
2. Start PostgreSQL and MLflow:
   `docker compose up -d --build postgres mlflow`
3. Start the full API and cockpit profile:
   `docker compose --profile app up -d --build`
4. Open `http://localhost:8501`, inject a cents or carrier scenario, review the
   lineage/diff, and approve or reject the proposed action.
