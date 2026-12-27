from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "test", "prod"] = "dev"

    gemini_api_key: str = ""
    groq_api_key: str = ""

    postgres_user: str = "sentinel"
    postgres_password: str = "sentinel_local_pw"
    postgres_db: str = "sentinel"
    postgres_host: str = "localhost"
    postgres_port: int = 5433

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "autodataops-sentinel"
    mlflow_model_name: str = "olist_sla_predictor"

    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = 768

    duckdb_path: Path = Path("data/warehouse/warehouse.duckdb")
    sql_dir: Path = Path("pipelines/sql")
    runbooks_dir: Path = Path("data/runbooks")
    sqlite_cache_path: Path = Path("data/cache/llm_cache.sqlite")
    enable_llm_cache: bool = True

    reasoning_models: list[str] = Field(
        default_factory=lambda: [
            "gemini/gemini-3.8-flash",
            "gemini/gemini-helium",
            "groq/openai/gpt-oss-120b",
            "ollama_chat/qwen3.5:4b",
        ]
    )
    fast_models: list[str] = Field(
        default_factory=lambda: [
            "gemini/gemini-3.5-flash-lite",
            "gemini/gemini-helium",
            "groq/openai/gpt-oss-20b",
            "ollama_chat/qwen3.5:4b",
        ]
    )

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    settings.sqlite_cache_path.parent.mkdir(parents=True, exist_ok=True)
    return settings