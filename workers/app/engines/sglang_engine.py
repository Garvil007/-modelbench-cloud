from __future__ import annotations

import time
from collections.abc import AsyncIterator

from app.engines.remote import RemoteEngine, report_usage
from app.engines.types import EngineNotFoundError, GenerationRequest, GenerationResult


def _finish_reason(raw: object) -> str | None:
    """SGLang reports {"type": "length", ...}; older versions a string."""
    value = raw.get("type") if isinstance(raw, dict) else raw
    return str(value) if value else None


class SGLangEngine(RemoteEngine):
    """Endpoint-based adapter for a running SGLang server's native API
    (https://docs.sglang.ai/ -- POST /generate, GET /health, GET /model_info)."""

    label = "SGLang"

    async def _check_ready(self) -> None:
        await self._request("GET", "/health", max_retries=0)

    async def _list_models(self, max_retries: int) -> list[str]:
        try:
            body = await self._request_object("GET", "/model_info", max_retries=max_retries)
        except EngineNotFoundError:
            # Older versions, up to at least 0.5.5, only know this name.
            body = await self._request_object("GET", "/get_model_info", max_retries=max_retries)
        name = body.get("model_path")
        if not name or not isinstance(name, str):
            raise self._shape_error()
        return [name]

    def _payload(self, request: GenerationRequest) -> dict:
        return {
            "text": request.prompt,
            "sampling_params": {
                "temperature": request.temperature,
                "top_p": request.top_p,
                "max_new_tokens": request.max_tokens,
                **({"stop": request.stop} if request.stop else {}),
            },
        }

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        start = time.perf_counter()
        body = await self._request_object(
            "POST",
            "/generate",
            payload=self._payload(request),
            max_retries=self.config.max_retries,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        text = body.get("text")
        meta = body.get("meta_info") or {}
        if not isinstance(text, str) or not isinstance(meta, dict):
            raise self._shape_error()
        return GenerationResult(
            text=text,
            tokens_generated=meta.get("completion_tokens"),
            finish_reason=_finish_reason(meta.get("finish_reason")),
            generation_time_ms=elapsed_ms,
        )

    async def generate_stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        """Each event repeats the whole text so far, and the counts so far."""
        previous = ""
        counts: object = None
        async for event in self._stream_objects(
            "/generate", {**self._payload(request), "stream": True}
        ):
            counts = event.get("meta_info") or counts
            text = event.get("text")
            if not isinstance(text, str):
                raise self._shape_error()
            new_text, previous = text[len(previous) :], text
            if new_text:
                yield new_text
        report_usage(counts, request)
