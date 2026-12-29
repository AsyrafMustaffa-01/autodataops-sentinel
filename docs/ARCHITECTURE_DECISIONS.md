# Architecture Decision Records

## ADR-001: Neuro-Symbolic Split Over Pure Multi-Agent Chat

**Context:** Pure LLM pipelines hallucinate SQL schemas, miscompute drift
statistics, and can propose destructive `WHERE` filters.

**Decision:** Delegate detection to Pandera and SciPy, column/table lineage to
SQLGlot, and patch verification to ephemeral DuckDB schemas. Restrict
LangGraph agents to cross-layer diagnosis, candidate SQL generation, and
policy critique.

**Consequences:** The system remains deterministic for contract and safety
decisions while LLM usage stays bounded to synthesis and proposal work.

## ADR-002: DuckDB Warehouse Plus pgvector PostgreSQL

**Context:** The target host is Windows 11 with 16 GB RAM and CPU-only
hardware.

**Decision:** Use embedded DuckDB for analytical tables and zero-copy sandbox
verification, with a single PostgreSQL 16 container for pgvector HNSW, full-text
search, LangGraph checkpoints, audit data, and MLflow storage.

**Consequences:** Runtime memory stays low and copy-on-write incident testing
does not mutate production warehouse tables.

## ADR-003: Zero-Cost Multi-Provider Routing and Deterministic Cache

**Context:** Free-tier APIs have quota, latency, and availability limits.

**Decision:** Route with LiteLLM across Gemini, Groq, and local Ollama, use
local CPU embeddings, and cache deterministic LLM responses by SHA-256.

**Consequences:** Offline and degraded operation remain possible, at the cost
of provider-specific response variability that the deterministic verification
path can reject.

## ADR-004: MLflow 3.19 Single-Worker and Restricted Host Security

**Context:** MLflow 3.19 uses Uvicorn middleware that validates allowed hosts.
Its default multi-worker/container behavior can exceed the `1g` MLflow memory
limit and containerized service calls to `mlflow:5000` can receive HTTP 403
responses.

**Decision:** Run the MLflow server with `--workers 1` and explicitly allow
local and container hosts with `--allowed-hosts
"localhost:5000,127.0.0.1:5000,mlflow:5000"`.

**Consequences:** The server remains within the documented memory envelope
and keeps host-header validation enabled instead of disabling middleware
security.
