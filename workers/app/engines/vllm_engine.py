from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import replace

from app.engines.remote import SHAPE_ERRORS, RemoteEngine, report_usage
from app.engines.speculative import SpeculativeState
from app.engines.types import (
    EngineConnectionError,
    EngineGenerationError,
    EngineTimeoutError,
    GenerationRequest,
    GenerationResult,
)
from app.engines.vllm_speculative import read_metrics, read_server_info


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

    async def detect_speculative(self) -> SpeculativeState:
        # These addresses are next to the OpenAI API, not below it.
        root = self._endpoint_url.removesuffix("/v1")
        state = await self._read_server_info(root) or await self._read_metrics(root)
        names = [name for name in (self._model_name, self._weights_path) if name]
        return replace(
            state,
            target_names=tuple(dict.fromkeys((*names, *state.target_names))),
            engine_version=await self._find_version(f"{root}/version"),
        )

    async def _read_server_info(self, root: str) -> SpeculativeState | None:
        """None unless the server runs in development mode."""
        try:
            body = await self._request_object(
                "GET", f"{root}/server_info?config_format=json", max_retries=0
            )
        except (EngineConnectionError, EngineGenerationError, EngineTimeoutError):
            return None
        state = read_server_info(body)
        if state is None:
            return None
        return replace(state, source="/server_info", has_acceptance_metrics=bool(state.is_active))

    async def _read_metrics(self, root: str) -> SpeculativeState:
        try:
            response = await self._request(
                "GET", f"{root}/metrics", max_retries=self.config.max_retries
            )
        except EngineConnectionError as exc:
            return SpeculativeState(is_active=None, detail=f"its metrics are not readable: {exc}")
        return replace(read_metrics(response.text), source="/metrics")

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
