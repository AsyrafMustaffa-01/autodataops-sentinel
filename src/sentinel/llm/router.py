import json
import os
import time
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

import httpx
import litellm
import mlflow
from mlflow.entities import SpanType
from pydantic import BaseModel

from sentinel.config import Settings, get_settings
from sentinel.llm.cache import DeterministicLLMCache

T = TypeVar("T", bound=BaseModel)
litellm.suppress_debug_info = True
@dataclass
class LLMCallResult:
    content: str
    model_used: str
    cached: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
class LLMRouter:
    """Multi-provider router with HTTP 429 failover, SQLite dev caching, and MLflow
        tracing."""
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.cache = DeterministicLLMCache(self.settings.sqlite_cache_path)
        if self.settings.gemini_api_key:
            os.environ["GEMINI_API_KEY"] = self.settings.gemini_api_key
        if self.settings.groq_api_key:
            os.environ["GROQ_API_KEY"] = self.settings.groq_api_key
        try:
            mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
            mlflow.set_experiment(self.settings.mlflow_experiment_name)
        # Line 36 (MLflow init fallback for offline tests):
        except Exception:  # noqa: BLE001, S110
            pass

    def _is_provider_configured(self, model_name: str) -> bool:
        if model_name.startswith("gemini/"):
            return bool(self.settings.gemini_api_key and "your_" not in
                self.settings.gemini_api_key)
        if model_name.startswith("groq/"):
            return bool(self.settings.groq_api_key and "your_" not in
                self.settings.groq_api_key)
        return True
    @mlflow.trace(name="llm_router.complete", span_type=SpanType.LLM)
    def complete(
        self,
        messages: list[dict[str, Any]],
        tier: Literal["reasoning", "fast"] = "reasoning",
        temperature: float = 0.0,
        schema_dict: dict[str, Any] | None = None,
    ) -> LLMCallResult:
        start = time.perf_counter()
        use_cache = self.settings.enable_llm_cache and temperature == 0.0
        cache_key = self.cache.compute_key(tier, messages, schema_dict, temperature)
        if use_cache:
            hit = self.cache.get(cache_key)
            if hit is not None:
                content, model_used = hit
                return LLMCallResult(
                    content=content,
                    model_used=model_used,
                    cached=True,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=int((time.perf_counter() - start) * 1000),
                )
        candidates = (
            self.settings.reasoning_models if tier == "reasoning" else
                self.settings.fast_models
        )
        errors: list[str] = []
        for model_name in candidates:
            if not self._is_provider_configured(model_name):
                errors.append(f"{model_name}: skipped (API key not set)")
                continue
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "timeout": 45,
            }
            if model_name.startswith("ollama"):
                kwargs["api_base"] = self.settings.ollama_base_url
            if schema_dict is not None:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = litellm.completion(**kwargs)
                content = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                if use_cache and content:
                    self.cache.set(cache_key, content, model_name)
                return LLMCallResult(
                    content=content,
                    model_used=model_name,
                    cached=False,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    latency_ms=int((time.perf_counter() - start) * 1000),
                )
            # Line 104 (Multi-provider 429/network failover):
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{model_name}: {type(exc).__name__}({exc})")
                continue
        raise RuntimeError(f"All models in '{tier}' tier failed: {' | '.join(errors)}")
    @mlflow.trace(name="llm_router.complete_structured", span_type=SpanType.CHAIN)
    def complete_structured(
        self,
        messages: list[dict[str, Any]],
        response_model: type[T],
        tier: Literal["reasoning", "fast"] = "reasoning",
    ) -> tuple[T, LLMCallResult]:
        schema = response_model.model_json_schema()
        schema_instruction = (
            "Respond ONLY with a valid JSON object matching this exact JSON Schema:\n"
            f"{json.dumps(schema)}"
        )
        augmented_messages = [
            {"role": "system", "content": schema_instruction},
            *messages,
        ]
        result = self.complete(
            messages=augmented_messages,
            tier=tier,
            temperature=0.0,
            schema_dict=schema,
        )
        parsed = response_model.model_validate_json(result.content)
        return parsed, result
    @mlflow.trace(name="llm_router.embed_texts", span_type=SpanType.EMBEDDING)
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/embed"
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                url,
                json={"model": self.settings.embedding_model, "input": texts},
            )
            resp.raise_for_status()
            embeddings: list[list[float]] = resp.json()["embeddings"]
        if embeddings and len(embeddings[0]) != self.settings.embedding_dim:
            raise ValueError(
                f"Expected {self.settings.embedding_dim}-d vector, got {len(embeddings[0])}"
            )
        return embeddings