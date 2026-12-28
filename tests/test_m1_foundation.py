from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import litellm
import pytest
from pydantic import BaseModel, ValidationError

from sentinel.config import Settings
from sentinel.llm.router import LLMRouter
from sentinel.warehouse.duckdb_client import DuckDBWarehouse


class DummySchema(BaseModel):
    root_cause: str
    confidence: float


def _fake_resp(txt: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=txt))],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
    )


def test_postgres_password_is_required_without_env_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    with pytest.raises(ValidationError, match="postgres_password"):
        Settings(_env_file=None)
    with pytest.raises(ValidationError, match="postgres_password"):
        Settings(_env_file=None, postgres_password="")


def test_duckdb_sandbox_cleanup_and_sqli_guard(tmp_path: Path) -> None:
    wh = DuckDBWarehouse(db_path=tmp_path / "test.duckdb")
    with wh.ephemeral_sandbox("run_001") as (conn, schema):
        conn.execute(f"CREATE TABLE {schema}.t AS SELECT 1 AS id;")
    with wh.connect(read_only=True) as conn:
        schemas = [
            r[0]
            for r in conn.execute(
                "SELECT schema_name FROM information_schema.schemata;"
            ).fetchall()
        ]
    assert "sandbox_run_001" not in schemas

    with (
        pytest.raises(ValueError, match="Unsafe sandbox identifier"),
        wh.ephemeral_sandbox("bad; DROP SCHEMA raw;--"),
    ):
        pass



def test_router_429_failover_and_cache(tmp_path: Path) -> None:
    settings = Settings(
        gemini_api_key="fake_gem",
        groq_api_key="fake_groq",
        postgres_password="test-only",
        sqlite_cache_path=tmp_path / "c.sqlite",
        duckdb_path=tmp_path / "w.duckdb",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlf.db').as_posix()}",
    )
    router = LLMRouter(settings=settings)
    calls: list[str] = []

    def side_effect(**kwargs):  # type: ignore[no-untyped-def]
        calls.append(kwargs["model"])
        if kwargs["model"].startswith("gemini/"):
            raise litellm.RateLimitError(
                "429", llm_provider="gemini", model=kwargs["model"]
            )
        return _fake_resp('{"root_cause": "cents_bug", "confidence": 0.92}')

    with patch("litellm.completion", side_effect=side_effect):
        p1, r1 = router.complete_structured(
            [{"role": "user", "content": "hi"}], DummySchema
        )
        _, r2 = router.complete_structured(
            [{"role": "user", "content": "hi"}], DummySchema
        )

        assert p1.root_cause == "cents_bug" and not r1.cached
        assert r2.cached and r2.prompt_tokens == 0
        assert len(calls) == 3
