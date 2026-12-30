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


def _finish_reason(raw: object) -> str | None:
    """SGLang reports {"type": "length", ...}; older versions a string."""
    value = raw.get("type") if isinstance(raw, dict) else raw
    return str(value) if value else None


def _report_usage(meta: dict, request: GenerationRequest) -> None:
    if request.on_usage is None:
        return
    if meta.get("prompt_tokens") is None or meta.get("completion_tokens") is None:
        return
    request.on_usage(TokenUsage(meta["prompt_tokens"], meta["completion_tokens"]))


class SGLangEngine(InferenceEngine):
    """Endpoint-based adapter for a running SGLang server's native API
    (https://docs.sglang.ai/ -- POST /generate, GET /health, GET /get_model_info).

    Like the vLLM adapter, this only talks to an already-running server; it
    never starts or manages an SGLang process itself.
    """

    def __init__(self, config) -> None:
        super().__init__(config)
        if not config.endpoint_url:
            raise EngineNotAvailableError("SGLang engine requires an endpoint_url")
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
        """SGLang loads its model at server startup; this just confirms the
        server is up and records what it reports serving."""
        assert self._client is not None

        async def _get_info() -> httpx.Response:
            resp = await self._client.get("/get_model_info")
            resp.raise_for_status()
            return resp

        response = await call_with_retries(_get_info, self.config.max_retries)
        served_name = response.json().get("model_path")
        if served_name:
            self._model_name = served_name

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        assert self._client is not None
        payload = {
            "text": request.prompt,
            "sampling_params": {
                "temperature": request.temperature,
                "top_p": request.top_p,
                "max_new_tokens": request.max_tokens,
                **({"stop": request.stop} if request.stop else {}),
            },
        }

        async def _call() -> httpx.Response:
            resp = await self._client.post("/generate", json=payload)
            resp.raise_for_status()
            return resp

        start = time.perf_counter()
        response = await call_with_retries(_call, self.config.max_retries)
        elapsed_ms = (time.perf_counter() - start) * 1000

        body = response.json()
        try:
            text = body["text"]
        except KeyError as exc:
            # The body stays out of the message: it is shown to users.
            raise EngineGenerationError("Unexpected SGLang response shape") from exc

        meta = body.get("meta_info") or {}
        return GenerationResult(
            text=text,
            tokens_generated=meta.get("completion_tokens"),
            finish_reason=_finish_reason(meta.get("finish_reason")),
            generation_time_ms=elapsed_ms,
        )

    async def generate_stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        assert self._client is not None
        payload = {
            "text": request.prompt,
            "sampling_params": {
                "temperature": request.temperature,
                "top_p": request.top_p,
                "max_new_tokens": request.max_tokens,
                **({"stop": request.stop} if request.stop else {}),
            },
            "stream": True,
        }

        with stream_errors():
            async with self._client.stream("POST", "/generate", json=payload) as response:
                response.raise_for_status()
                previous_text = ""
                meta: dict = {}
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise EngineGenerationError("The engine failed while streaming")
                    meta = chunk.get("meta_info") or meta
                    full_text = chunk.get("text", "")
                    new_text = full_text[len(previous_text) :]
                    previous_text = full_text
                    if new_text:
                        yield new_text
        _report_usage(meta, request)

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            name=self._model_name,
            engine_type=EngineType.SGLANG,
            extra={"endpoint_url": self.config.endpoint_url},
        )

    async def get_health(self) -> HealthStatus:
        assert self._client is not None
        try:
            response = await self._client.get("/health")
            response.raise_for_status()
            return HealthStatus(healthy=True, detail="SGLang server reachable")
        except httpx.HTTPError as exc:
            return HealthStatus(
                healthy=False, detail=f"Engine endpoint unreachable ({type(exc).__name__})"
            )

    async def get_resource_usage(self) -> ResourceUsage:
        # SGLang's resource/metrics surface isn't a stable generic JSON
        # endpoint either; left empty rather than guessed.
        return ResourceUsage()

    async def shutdown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
