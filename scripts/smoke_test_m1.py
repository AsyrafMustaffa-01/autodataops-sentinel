from pydantic import BaseModel

from sentinel.db.postgres import verify_postgres_health
from sentinel.llm.router import LLMRouter
from sentinel.warehouse.duckdb_client import DuckDBWarehouse


class PipelineAlertTriager(BaseModel):
    suspected_layer: str
    is_upstream_data_bug: bool
    first_diagnostic_check: str


def main() -> None:
    print("1. Checking PostgreSQL 16 + pgvector...")
    print(" PASS ->", verify_postgres_health())

    print("2. Checking DuckDB Warehouse + Ephemeral Sandbox Isolation...")
    wh = DuckDBWarehouse()
    with wh.ephemeral_sandbox("m1_smoke") as (conn, sandbox_schema):
        conn.execute(f"CREATE TABLE {sandbox_schema}.test_tbl AS SELECT 42 AS val;")
        assert (
            conn.execute(f"SELECT val FROM {sandbox_schema}.test_tbl;").fetchone()[0]
            == 42
        )
    print(" PASS -> Sandbox created, queried, and dropped cleanly.")

    router = LLMRouter()
    print("3. Checking Local CPU Embeddings via Ollama...")
    vecs = router.embed_texts(
        ["Null spike in order_total_cents after currency migration"]
    )
    print(f" PASS -> count={len(vecs)}, dim={len(vecs[0])}")

    print("4. Checking Structured LLM Router + Cache...")
    prompt = [
        {
            "role": "user",
            "content": "Alert: stg.orders_enriched jumped 100x after cents commit.",
        }
    ]
    parsed_1, m1 = router.complete_structured(
        prompt, PipelineAlertTriager, tier="fast"
    )
    _, m2 = router.complete_structured(prompt, PipelineAlertTriager, tier="fast")
    print(f" Call #1 cached={m1.cached} ({m1.latency_ms}ms) -> {parsed_1.model_dump()}")
    print(
        f" Call #2 cached={m2.cached} ({m2.latency_ms}ms, tokens={m2.prompt_tokens})"
    )


if __name__ == "__main__":
    main()
