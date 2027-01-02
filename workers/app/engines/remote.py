"""What the adapters for servers (vLLM, SGLang, llama.cpp) have in common. Everything a
server sends is untrusted: whatever is wrong with it has to become an engine
error, because an error of any other kind aborts the whole benchmark."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.engines.base import InferenceEngine
from app.engines.quantization_names import contradicts
from app.engines.retry import call_with_retries, stream_errors
from app.engines.types import (
    EngineConfig,
    EngineError,
    EngineGenerationError,
    EngineNotAvailableError,
    GenerationRequest,
    HealthStatus,
    ModelInfo,
    ResourceUsage,
    TokenUsage,
)

# What reading a field of an unexpected type can raise.
SHAPE_ERRORS = (KeyError, IndexError, TypeError, AttributeError)
STREAM_END = "[DONE]"


def _parse_object(raw: str | bytes, label: str) -> dict:
    """The content stays out of the message: it is shown to users."""
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):
        parsed = None
    if not isinstance(parsed, dict):
        raise EngineGenerationError(f"Unexpected {label} response: not a JSON object")
    return parsed


class RemoteEngine(InferenceEngine):
    """Talks to a server that is already running and never starts one itself."""

    label: str

    def __init__(self, config: EngineConfig) -> None:
        super().__init__(config)
        if not config.endpoint_url:
            raise EngineNotAvailableError(f"{self.label} engine requires an endpoint_url")
        self._endpoint_url = config.endpoint_url.rstrip("/")
        self._client: httpx.AsyncClient | None = None
        self._model_name = config.model_path or config.name
        # Where the weights came from, if the server tells.
        self._weights_path: str | None = None

    async def initialize(self) -> None:
        headers = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        self._client = httpx.AsyncClient(
            base_url=self._endpoint_url,
            timeout=self.config.timeout_seconds,
            headers=headers,
            # The caller decides how many requests run at once. With a limit
            # here, the others would wait unseen and look like engine latency.
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
        )

    async def shutdown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def load_model(self) -> None:
        """The server loaded its model when it started. This confirms that it
        is the configured one: results of another model must not be saved under
        that name. Without a configured model, whatever is served counts."""
        await self._find_model(self.config.max_retries)

    async def _find_model(self, max_retries: int) -> None:
        served = await self._list_models(max_retries)
        wanted = self.config.model_path
        if wanted is None and served:
            self._model_name = served[0]
        elif wanted is not None and wanted not in served:
            raise EngineNotAvailableError(
                f"The {self.label} server serves {', '.join(served) or 'no model'}, "
                f"but this engine is configured for {wanted}"
            )
        self._check_label()

    def _check_label(self) -> None:
        """The method is a label that the user chose. Without this check, one
        AWQ server would pass for FP16 and AWQ in the same comparison."""
        method = self.config.quantization
        if contradicts(method, self._model_name, self._weights_path):
            raise EngineNotAvailableError(
                f"The {self.label} server serves {self._weights_path or self._model_name}, "
                f"which is not {str(method).upper()}. Start a server for each format"
            )

    async def _list_models(self, max_retries: int) -> list[str]:
        """The names of the models that the server offers."""
        raise NotImplementedError

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            name=self._model_name,
            engine_type=self.config.engine_type,
            extra={"endpoint_url": self.config.endpoint_url},
        )

    async def get_health(self) -> HealthStatus:
        """Healthy means that a run would find its model, not only that some
        web server answers at this address."""
        try:
            await self._check_ready()
            await self._find_model(max_retries=0)
        except EngineError as exc:
            return HealthStatus(healthy=False, detail=str(exc))
        return HealthStatus(healthy=True, detail=f"{self.label} server reachable")

    async def _check_ready(self) -> None:
        """For servers with a health check of their own."""

    async def get_resource_usage(self) -> ResourceUsage:
        # Neither server has a stable, generic endpoint for this; left empty
        # rather than guessed.
        return ResourceUsage()

    async def _request(
        self, method: str, path: str, *, max_retries: int, payload: dict | None = None
    ) -> httpx.Response:
        client = self._client
        assert client is not None

        async def call() -> httpx.Response:
            response = await client.request(method, path, json=payload)
            response.raise_for_status()
            return response

        return await call_with_retries(call, max_retries)

    async def _request_object(self, method: str, path: str, **options: Any) -> dict:
        response = await self._request(method, path, **options)
        return _parse_object(response.content, self.label)

    async def _stream_objects(self, path: str, payload: dict) -> AsyncIterator[dict]:
        """The objects of a server-sent event stream. A stream that is empty or
        stops without its end mark did not deliver a whole answer."""
        assert self._client is not None
        has_events = False
        with stream_errors():
            async with self._client.stream("POST", path, json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == STREAM_END:
                        if not has_events:
                            break
                        return
                    event = _parse_object(data, self.label)
                    if "error" in event:
                        raise EngineGenerationError("The engine failed while streaming")
                    has_events = True
                    yield event
        raise EngineGenerationError(
            "The engine ended the stream early" if has_events else "The engine sent no answer"
        )

    async def _find_version(self, path: str) -> str | None:
        """Only informs, so a server without this address is fine."""
        try:
            version = (await self._request_object("GET", path, max_retries=0)).get("version")
        except EngineError:
            return None
        return version if isinstance(version, str) else None

    def _shape_error(self) -> EngineGenerationError:
        return EngineGenerationError(f"Unexpected {self.label} response shape")


def report_usage(counts: object, request: GenerationRequest) -> None:
    """Token counts are optional, so unusable ones are ignored."""
    if request.on_usage is None or not isinstance(counts, dict):
        return
    input_tokens, output_tokens = counts.get("prompt_tokens"), counts.get("completion_tokens")
    if type(input_tokens) is int and type(output_tokens) is int:
        request.on_usage(TokenUsage(input_tokens, output_tokens))
