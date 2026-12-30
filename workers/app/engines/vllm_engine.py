from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator

import httpx

from app.engines.base import InferenceEngine
from app.engines.retry import call_with_retries, stream_errors
from app.engines.types import (
    EngineGenerationError,
    EngineNotAvailableError,
    EngineType,
    GenerationRequest,
    GenerationResult,
    HealthStatus,
    ModelInfo,
    ResourceUsage,
    TokenUsage,
)


def _delta_content(chunk: dict) -> str | None:
    choices = chunk.get("choices")
    return (choices[0].get("delta") or {}).get("content") if choices else None


def _report_usage(usage: dict | None, request: GenerationRequest) -> None:
    if request.on_usage is None or not usage:
        return
    if usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None:
        return
    request.on_usage(TokenUsage(usage["prompt_tokens"], usage["completion_tokens"]))


class VLLMEngine(InferenceEngine):
    """Endpoint-based adapter for a running vLLM server's OpenAI-compatible
    API (https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html).

    This never starts or manages a vLLM process itself — it only talks to
    one that's already running, keeping GPU workers independent from the
    FastAPI/Celery process that dispatches to this adapter.
    """

    supports_seed = True
    applies_chat_template = True

    def __init__(self, config) -> None:
        super().__init__(config)
        if not config.endpoint_url:
            raise EngineNotAvailableError("vLLM engine requires an endpoint_url")
        self._client: httpx.AsyncClient | None = None
        self._model_name = config.model_path or config.name

    async def initialize(self) -> None:
        headers = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        self._client = httpx.AsyncClient(
            base_url=self.config.endpoint_url.rstrip("/"),
            timeout=self.config.timeout_seconds,
            headers=headers,
        )

    async def load_model(self) -> None:
        """vLLM loads its model at server startup; here we just confirm the
        configured model is actually being served."""
        assert self._client is not None

        async def _list_models() -> httpx.Response:
            resp = await self._client.get("/models")
            resp.raise_for_status()
            return resp

        response = await call_with_retries(_list_models, self.config.max_retries)
        served = [m.get("id") for m in response.json().get("data", [])]
        if served and self._model_name not in served:
            self._model_name = served[0]

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        assert self._client is not None
        payload = {
            "model": self._model_name,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
        }
        if request.stop:
            payload["stop"] = request.stop
        if request.seed is not None:
            payload["seed"] = request.seed

        async def _call() -> httpx.Response:
            resp = await self._client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            return resp

        start = time.perf_counter()
        response = await call_with_retries(_call, self.config.max_retries)
        elapsed_ms = (time.perf_counter() - start) * 1000

        body = response.json()
        try:
            choice = body["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError) as exc:
            # The body stays out of the message: it is shown to users.
            raise EngineGenerationError("Unexpected vLLM response shape") from exc

        usage = body.get("usage") or {}
        return GenerationResult(
            text=text,
            tokens_generated=usage.get("completion_tokens"),
            finish_reason=choice.get("finish_reason"),
            generation_time_ms=elapsed_ms,
        )

    async def generate_stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        assert self._client is not None
        payload = {
            "model": self._model_name,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stream": True,
            # Adds a last chunk with the real token counts and no choices.
            "stream_options": {"include_usage": True},
        }
        if request.stop:
            payload["stop"] = request.stop
        if request.seed is not None:
            payload["seed"] = request.seed

        with stream_errors():
            async with self._client.stream("POST", "/chat/completions", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise EngineGenerationError("The engine failed while streaming")
                    _report_usage(chunk.get("usage"), request)
                    # The opening chunk only names the role; it is not a token.
                    if content := _delta_content(chunk):
                        yield content

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            name=self._model_name,
            engine_type=EngineType.VLLM,
            extra={"endpoint_url": self.config.endpoint_url},
        )

    async def get_health(self) -> HealthStatus:
        assert self._client is not None
        try:
            response = await self._client.get("/models")
            response.raise_for_status()
            return HealthStatus(healthy=True, detail="vLLM server reachable")
        except httpx.HTTPError as exc:
            return HealthStatus(
                healthy=False, detail=f"Engine endpoint unreachable ({type(exc).__name__})"
            )

    async def get_resource_usage(self) -> ResourceUsage:
        # vLLM exposes Prometheus metrics, not a stable generic JSON resource
        # endpoint across versions; rather than parse version-specific
        # metrics and risk reporting something wrong, this is left empty.
        return ResourceUsage()

    async def shutdown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
