from __future__ import annotations

import time
from collections.abc import AsyncIterator

from app.engines.remote import SHAPE_ERRORS, RemoteEngine, report_usage
from app.engines.types import GenerationRequest, GenerationResult


def _new_text(event: dict) -> str | None:
    """The opening chunk only names the role and the last one has no choices;
    neither is a token. A reasoning model sends its thoughts in a field of
    their own, whose name depends on the vLLM version."""
    choices = event.get("choices")
    if not choices:
        return None
    delta = choices[0].get("delta") or {}
    text = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
    if text is not None and not isinstance(text, str):
        raise TypeError("text")
    return text


class VLLMEngine(RemoteEngine):
    """Endpoint-based adapter for a running vLLM server's OpenAI-compatible
    API (https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html)."""

    label = "vLLM"
    supports_seed = True
    applies_chat_template = True

    async def _list_models(self, max_retries: int) -> list[str]:
        body = await self._request_object("GET", "/models", max_retries=max_retries)
        try:
            models = {str(model["id"]): model.get("root") for model in body["data"]}
        except SHAPE_ERRORS as exc:
            raise self._shape_error() from exc
        # `--served-model-name` can hide what was loaded, but not here.
        root = models.get(self.config.model_path or next(iter(models), ""))
        self._weights_path = root if isinstance(root, str) else None
        return list(models)

    def _payload(self, request: GenerationRequest) -> dict:
        return {
            "model": self._model_name,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            **({"stop": request.stop} if request.stop else {}),
            **({"seed": request.seed} if request.seed is not None else {}),
        }

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        start = time.perf_counter()
        body = await self._request_object(
            "POST",
            "/chat/completions",
            payload=self._payload(request),
            max_retries=self.config.max_retries,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        try:
            choice = body["choices"][0]
            return GenerationResult(
                # Null when a reasoning model used up its tokens thinking.
                text=choice["message"]["content"] or "",
                tokens_generated=(body.get("usage") or {}).get("completion_tokens"),
                finish_reason=choice.get("finish_reason"),
                generation_time_ms=elapsed_ms,
            )
        except SHAPE_ERRORS as exc:
            raise self._shape_error() from exc

    async def generate_stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        payload = {
            **self._payload(request),
            "stream": True,
            # Adds a last chunk with the real token counts and no choices.
            "stream_options": {"include_usage": True},
        }
        async for event in self._stream_objects("/chat/completions", payload):
            report_usage(event.get("usage"), request)
            try:
                text = _new_text(event)
            except SHAPE_ERRORS as exc:
                raise self._shape_error() from exc
            if text:
                yield text
