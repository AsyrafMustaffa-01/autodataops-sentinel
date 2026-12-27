import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


class DeterministicLLMCache:
    """Exact-match SQLite cache for temperature=0 dev/test LLM calls to preserve daily
        quotas."""
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prompt_cache (
                    cache_key TEXT PRIMARY KEY,
                    model_used TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
    @staticmethod
    def compute_key(
        tier: str,
        messages: list[dict[str, Any]],
        schema_dict: dict[str, Any] | None,
        temperature: float,
    ) -> str:
        payload = json.dumps(
            {
                "tier": tier,
                "messages": messages,
                "schema": schema_dict,
                "temperature": temperature,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    def get(self, cache_key: str) -> tuple[str, str] | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT content, model_used FROM prompt_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            return (row[0], row[1]) if row else None
    def set(self, cache_key: str, content: str, model_used: str) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO prompt_cache (cache_key, model_used, content)
                VALUES (?, ?, ?)
                """,
                (cache_key, model_used, content),
            )