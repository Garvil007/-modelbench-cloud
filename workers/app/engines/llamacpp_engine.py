from __future__ import annotations

import asyncio
import time

from app.engines.base import InferenceEngine
from app.engines.quantization_names import named_methods
from app.engines.remote import SHAPE_ERRORS
from app.engines.speculative import SpeculativeState
from app.engines.types import EngineConfig, EngineNotAvailableError, EngineTimeoutError, LoadMetrics
from app.engines.vllm_engine import VLLMEngine

LOAD_CHECK_INTERVAL_SECONDS = 0.1
# Reading a large file from a slow disk takes much longer than any request.
MIN_LOAD_TIMEOUT_SECONDS = 600.0
BYTES_PER_GB = 1024**3


class LlamaCppEngine(VLLMEngine):
    """Adapter for a running llama.cpp server (`llama-server`), which runs GGUF
    files. Its API follows OpenAI's, like that of vLLM.

    A server that was started without a model is a router: it offers every file
    it finds and loads the one that is asked for. Only then can one engine
    compare quantizations. The method is never just a label here: the file has
    to carry it in its name, or the run is refused."""

    label = "llama.cpp"
    selects_quantization = True

    def __init__(self, config: EngineConfig) -> None:
        super().__init__(config)
        # Loading and `/props` are not part of the OpenAI API below `/v1`; the
        # other addresses work without it.
        self._endpoint_url = self._endpoint_url.removesuffix("/v1")
        self._load_metrics = LoadMetrics()

    async def _find_model(self, max_retries: int) -> None:
        models = await self._read_models(max_retries)
        self._model_name = await self._choose(list(models))

    async def load_model(self) -> None:
        await self._find_model(self.config.max_retries)
        models = await self._read_models(self.config.max_retries)
        load_seconds = None
        # Only a router reports a status.
        if _status(models[self._model_name]) not in (None, "loaded"):
            load_seconds = await self._load()
            models = await self._read_models(self.config.max_retries)
        size = (models.get(self._model_name, {}).get("meta") or {}).get("size")
        self._load_metrics = LoadMetrics(
            load_time_seconds=load_seconds,
            model_size_disk_gb=size / BYTES_PER_GB if type(size) is int else None,
        )

    async def detect_speculative(self) -> SpeculativeState:
        """Its API follows OpenAI's, but vLLM's own addresses mean nothing here."""
        return await InferenceEngine.detect_speculative(self)

    def get_load_metrics(self) -> LoadMetrics:
        """The size is that of the weights in the file. The load time includes
        starting the model's process, and is missing if it was loaded already."""
        return self._load_metrics

    async def _read_models(self, max_retries: int) -> dict[str, dict]:
        body = await self._request_object("GET", "/models", max_retries=max_retries)
        try:
            return {str(model["id"]): dict(model) for model in body["data"]}
        except (*SHAPE_ERRORS, ValueError) as exc:
            raise self._shape_error() from exc

    async def _choose(self, served: list[str]) -> str:
        wanted, method = self.config.model_path, self.config.quantization
        offer = ", ".join(served) or "no model"
        if wanted in served:
            matching = [wanted]
        else:
            # `owner/repo` or the start of a file name stands for all its files.
            matching = [name for name in served if wanted is None or _is_variant(name, wanted)]
        if method is not None:
            matching = [name for name in matching if method in await self._methods(name, served)]
        if len(matching) == 1:
            return matching[0]
        what = " ".join(part for part in (wanted, method and method.upper()) if part)
        if not matching:
            raise EngineNotAvailableError(
                f"The {self.label} server offers {offer}, but nothing named {what or 'as a model'}"
            )
        raise EngineNotAvailableError(
            f"Several models match {what or 'this engine'}: {', '.join(matching)}. "
            "Name one of them in the engine"
        )

    async def _methods(self, name: str, served: list[str]) -> set[str]:
        """With `--alias` the name can hide the file, which a server with one
        model still reports."""
        found = named_methods(name)
        if found or len(served) != 1:
            return found
        path = (await self._request_object("GET", "/props", max_retries=0)).get("model_path")
        return named_methods(path) if isinstance(path, str) else set()

    async def _load(self) -> float:
        start = time.perf_counter()
        deadline = start + max(MIN_LOAD_TIMEOUT_SECONDS, self.config.timeout_seconds)
        status = _status((await self._read_models(0)).get(self._model_name, {}))
        if status != "loading":
            await self._request(
                "POST", "/models/load", payload={"model": self._model_name}, max_retries=0
            )
        while time.perf_counter() < deadline:
            model = (await self._read_models(self.config.max_retries)).get(self._model_name, {})
            if _status(model) == "loaded":
                return time.perf_counter() - start
            if _has_failed(model):
                raise EngineNotAvailableError(
                    f"The {self.label} server could not load {self._model_name}. "
                    "Its log has the reason, often too little memory"
                )
            await asyncio.sleep(LOAD_CHECK_INTERVAL_SECONDS)
        raise EngineTimeoutError(f"{self._model_name} was not loaded in time")


def _status(model: dict) -> str | None:
    status = model.get("status")
    return status.get("value") if isinstance(status, dict) else None


def _has_failed(model: dict) -> bool:
    status = model.get("status")
    return isinstance(status, dict) and status.get("failed") is True


def _is_variant(name: str, wanted: str) -> bool:
    rest = name.lower().removeprefix(wanted.lower())
    return rest != name.lower() and rest[:1] in (":", "-", ".", "_")
