from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

from app.engines.base import InferenceEngine
from app.engines.types import (
    EngineGenerationError,
    EngineNotAvailableError,
    EngineType,
    GenerationRequest,
    GenerationResult,
    HealthStatus,
    ModelInfo,
    ResourceUsage,
)

_DTYPE_NAMES = {"float32", "float16", "bfloat16", "auto"}


class TransformersEngine(InferenceEngine):
    """Local Hugging Face Transformers engine: loads a real model in-process
    and runs real generation on CPU or GPU.

    `torch`/`transformers` are only imported here, lazily, so a machine that
    never uses this engine (e.g. one only running the vLLM/SGLang adapters)
    does not need those heavy, GPU-toolchain-dependent packages installed.
    """

    def __init__(self, config) -> None:
        super().__init__(config)
        if not config.model_path:
            raise EngineNotAvailableError("Transformers engine requires a model_path")
        if config.dtype not in _DTYPE_NAMES:
            raise EngineNotAvailableError(
                f"Unsupported dtype '{config.dtype}'; expected one of {sorted(_DTYPE_NAMES)}"
            )
        self._model = None
        self._tokenizer = None
        self._resolved_device: str | None = None
        self._resolved_dtype: str | None = None
        self._torch = None

    def _import_backend(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise EngineNotAvailableError(
                "The 'transformers' engine requires torch + transformers, which "
                "are not installed in this environment. Install "
                "workers/requirements-transformers.txt to use it."
            ) from exc
        return torch, AutoModelForCausalLM, AutoTokenizer

    async def initialize(self) -> None:
        torch, _, _ = self._import_backend()
        self._torch = torch

        if self.config.device == "auto":
            self._resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._resolved_device = self.config.device

        if self.config.dtype == "auto":
            self._resolved_dtype = "float16" if self._resolved_device == "cuda" else "float32"
        else:
            self._resolved_dtype = self.config.dtype

    async def load_model(self) -> None:
        torch, model_cls, tokenizer_cls = self._import_backend()
        dtype = getattr(torch, self._resolved_dtype)

        def _load():
            tokenizer = tokenizer_cls.from_pretrained(self.config.model_path)
            model = model_cls.from_pretrained(self.config.model_path, dtype=dtype)
            model.to(self._resolved_device)
            model.eval()
            return tokenizer, model

        # Loading is blocking CPU/IO work; keep it off the event loop.
        self._tokenizer, self._model = await asyncio.to_thread(_load)

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        if self._model is None or self._tokenizer is None:
            raise EngineGenerationError("Model not loaded; call load_model() first")

        def _run() -> tuple[str, int, str]:
            inputs = self._tokenizer(request.prompt, return_tensors="pt").to(self._resolved_device)
            input_len = inputs["input_ids"].shape[1]
            with self._torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=request.max_tokens,
                    temperature=max(request.temperature, 1e-5),
                    top_p=request.top_p,
                    do_sample=request.temperature > 0,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            generated_ids = output_ids[0][input_len:]
            text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
            finish_reason = "length" if len(generated_ids) >= request.max_tokens else "stop"
            return text, len(generated_ids), finish_reason

        start = time.perf_counter()
        text, tokens_generated, finish_reason = await asyncio.to_thread(_run)
        elapsed_ms = (time.perf_counter() - start) * 1000

        return GenerationResult(
            text=text,
            tokens_generated=tokens_generated,
            finish_reason=finish_reason,
            generation_time_ms=elapsed_ms,
        )

    async def generate_stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        if self._model is None or self._tokenizer is None:
            raise EngineGenerationError("Model not loaded; call load_model() first")

        from transformers import TextIteratorStreamer

        streamer = TextIteratorStreamer(self._tokenizer, skip_special_tokens=True)
        inputs = self._tokenizer(request.prompt, return_tensors="pt").to(self._resolved_device)
        generation_kwargs = dict(
            **inputs,
            max_new_tokens=request.max_tokens,
            temperature=max(request.temperature, 1e-5),
            top_p=request.top_p,
            do_sample=request.temperature > 0,
            pad_token_id=self._tokenizer.eos_token_id,
            streamer=streamer,
        )

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        def _run_generation() -> None:
            try:
                with self._torch.no_grad():
                    self._model.generate(**generation_kwargs)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        def _pump_streamer() -> None:
            for chunk in streamer:
                loop.call_soon_threadsafe(queue.put_nowait, chunk)

        import threading

        threading.Thread(target=_run_generation, daemon=True).start()
        threading.Thread(target=_pump_streamer, daemon=True).start()

        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            yield chunk

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            name=self.config.model_path or self.config.name,
            engine_type=EngineType.TRANSFORMERS,
            device=self._resolved_device,
            dtype=self._resolved_dtype,
        )

    async def get_health(self) -> HealthStatus:
        if self._model is None:
            return HealthStatus(healthy=False, detail="Model not loaded")
        return HealthStatus(healthy=True, detail=f"Model loaded on {self._resolved_device}")

    async def get_resource_usage(self) -> ResourceUsage:
        usage = ResourceUsage()
        try:
            import psutil

            process = psutil.Process()
            usage.cpu_percent = process.cpu_percent(interval=None)
            usage.memory_mb = process.memory_info().rss / (1024 * 1024)
        except ImportError:
            pass

        if self._torch is not None and self._resolved_device == "cuda":
            try:
                usage.gpu_memory_mb = self._torch.cuda.memory_allocated() / (1024 * 1024)
            except Exception:
                pass

        return usage

    async def shutdown(self) -> None:
        if self._model is not None and self._resolved_device == "cuda" and self._torch is not None:
            del self._model
            self._torch.cuda.empty_cache()
        self._model = None
        self._tokenizer = None
