from __future__ import annotations

import asyncio
import gc
import logging
import os
import threading
import time
from collections.abc import AsyncIterator
from fnmatch import fnmatch
from typing import Any

from app.engines.base import InferenceEngine
from app.engines.types import (
    EngineGenerationError,
    EngineNotAvailableError,
    EngineType,
    GenerationRequest,
    GenerationResult,
    HealthStatus,
    LoadMetrics,
    ModelInfo,
    ResourceUsage,
    TokenUsage,
)

logger = logging.getLogger(__name__)

_DTYPE_NAMES = {"float32", "float16", "bfloat16", "auto"}

# Maps a quantization-comparison method name to the plain torch dtype this
# adapter loads the model in. INT8/INT4 aren't here -- they use a
# BitsAndBytesConfig instead of a plain dtype, built in _quantization_kwargs.
_QUANTIZATION_DTYPE = {
    "fp32": "float32",
    "fp16": "float16",
    "bf16": "bfloat16",
}
_BNB_QUANTIZATIONS = {"int8", "int4"}
_UNSUPPORTED_QUANTIZATIONS = {"awq", "gptq"}
_CONFIG_FILES = ["*.json", "*.txt", "*.model", "*.jinja"]


def _download_model(model_path: str) -> None:
    """Puts a Hub model in the local cache. Fetches one weight format only, the
    one transformers prefers. If the Hub can't be read, the load that follows
    uses the cache or reports the problem."""
    if os.path.isdir(model_path):
        return
    try:
        from huggingface_hub import list_repo_files, snapshot_download

        files = list_repo_files(model_path)
        has_safetensors = any("/" not in f and f.endswith(".safetensors") for f in files)
        weights = "*.safetensors" if has_safetensors else "*.bin"
        wanted = [
            f
            for f in files
            if "/" not in f and any(fnmatch(f, p) for p in [*_CONFIG_FILES, weights])
        ]
        snapshot_download(model_path, allow_patterns=wanted)
    except Exception as exc:
        logger.warning("Could not download %s ahead of loading: %s", model_path, exc)


class TransformersEngine(InferenceEngine):
    """Local Hugging Face Transformers engine: loads a real model in-process
    and runs real generation on CPU or GPU.

    `torch`/`transformers` are only imported here, lazily, so a machine that
    never uses this engine (e.g. one only running the vLLM/SGLang adapters)
    does not need those heavy, GPU-toolchain-dependent packages installed.
    """

    supports_seed = True
    selects_quantization = True

    def __init__(self, config) -> None:
        super().__init__(config)
        if not config.model_path:
            raise EngineNotAvailableError("Transformers engine requires a model_path")
        quantization = (config.quantization or "").lower() or None
        if quantization in _UNSUPPORTED_QUANTIZATIONS:
            raise EngineNotAvailableError(
                f"The transformers engine does not support '{quantization}' quantization; "
                "AWQ/GPTQ checkpoints require their own serving engine (e.g. vLLM)."
            )
        if (
            quantization is not None
            and quantization not in _QUANTIZATION_DTYPE
            and (quantization not in _BNB_QUANTIZATIONS)
        ):
            raise EngineNotAvailableError(f"Unknown quantization method '{quantization}'")
        if quantization is None and config.dtype not in _DTYPE_NAMES:
            raise EngineNotAvailableError(
                f"Unsupported dtype '{config.dtype}'; expected one of {sorted(_DTYPE_NAMES)}"
            )
        self._quantization = quantization
        self._model = None
        self._tokenizer = None
        self._resolved_device: str | None = None
        self._resolved_dtype: str | None = None
        self._torch = None
        self._load_time_seconds: float | None = None
        self._gpu_memory_mb: float | None = None
        self._peak_gpu_memory_mb: float | None = None
        self._model_size_disk_gb: float | None = None
        self._process = None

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
        if self._resolved_device.startswith("cuda:"):
            # From here on "cuda" is this device, also for the memory readings.
            torch.cuda.set_device(self._resolved_device)
            self._resolved_device = "cuda"

        if self._quantization in _BNB_QUANTIZATIONS and self._resolved_device != "cuda":
            raise EngineNotAvailableError(
                f"'{self._quantization}' quantization requires a CUDA device; "
                f"resolved device is '{self._resolved_device}'"
            )

        if self._quantization in _QUANTIZATION_DTYPE:
            self._resolved_dtype = _QUANTIZATION_DTYPE[self._quantization]
        elif self._quantization in _BNB_QUANTIZATIONS:
            # bitsandbytes manages storage dtype itself; compute happens in fp16.
            self._resolved_dtype = "float16"
        elif self.config.dtype == "auto":
            self._resolved_dtype = "float16" if self._resolved_device == "cuda" else "float32"
        else:
            self._resolved_dtype = self.config.dtype

    def _quantization_config(self):
        """Builds the BitsAndBytesConfig for int8/int4, or None when this
        run isn't using bitsandbytes. Raises EngineNotAvailableError (never
        silently falls back to unquantized) if bitsandbytes isn't
        installed, since a load_time/memory measurement taken without it
        would misrepresent the requested configuration."""
        if self._quantization not in _BNB_QUANTIZATIONS:
            return None
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise EngineNotAvailableError(
                f"'{self._quantization}' quantization requires bitsandbytes, which is not "
                "installed. Install workers/requirements-transformers.txt with bitsandbytes "
                "to use it."
            ) from exc
        if self._quantization == "int8":
            return BitsAndBytesConfig(load_in_8bit=True)
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=self._torch.float16,
        )

    def _measure_disk_size_gb(self) -> float | None:
        """Best-effort size-on-disk of the model repo, read from the local
        Hugging Face cache. None (never a guess) if the cache can't be
        inspected or the repo isn't a cached HF repo id (e.g. a local
        directory path, which isn't sized here)."""
        try:
            from huggingface_hub import scan_cache_dir
        except ImportError:
            return None
        try:
            cache_info = scan_cache_dir()
            for repo in cache_info.repos:
                if repo.repo_id == self.config.model_path:
                    return repo.size_on_disk / (1024**3)
        except Exception:
            return None
        return None

    async def load_model(self) -> None:
        torch, model_cls, tokenizer_cls = self._import_backend()
        quant_config = self._quantization_config()
        # Never run Python code that ships inside a model repository.
        load_kwargs: dict = {"trust_remote_code": False}
        if quant_config is not None:
            load_kwargs["quantization_config"] = quant_config
            load_kwargs["device_map"] = self._resolved_device
        else:
            load_kwargs["dtype"] = getattr(torch, self._resolved_dtype)

        def _load():
            tokenizer = tokenizer_cls.from_pretrained(
                self.config.model_path, trust_remote_code=False
            )
            model = model_cls.from_pretrained(self.config.model_path, **load_kwargs)
            if quant_config is None:
                model.to(self._resolved_device)
            model.eval()
            return tokenizer, model

        # The load time must not depend on the internet connection.
        await asyncio.to_thread(_download_model, self.config.model_path)

        if self._resolved_device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        # Loading is blocking CPU/IO work; keep it off the event loop.
        self._tokenizer, self._model = await asyncio.to_thread(_load)
        self._load_time_seconds = time.perf_counter() - start

        if self._resolved_device == "cuda":
            self._gpu_memory_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            self._peak_gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        self.applies_chat_template = bool(getattr(self._tokenizer, "chat_template", None))
        self._model_size_disk_gb = self._measure_disk_size_gb()
        self._start_cpu_interval()

    def _encode(self, prompt: str) -> Any:
        """Chat models get their chat template, as they do from a vLLM server.
        Without it, an instruction-tuned model continues the text instead of
        answering it."""
        if self.applies_chat_template:
            inputs = self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
        else:
            inputs = self._tokenizer(prompt, return_tensors="pt")
        return inputs.to(self._resolved_device)

    def _start_cpu_interval(self) -> None:
        try:
            import psutil
        except ImportError:
            return
        self._process = psutil.Process()
        self._process.cpu_percent(interval=None)

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        if self._model is None or self._tokenizer is None:
            raise EngineGenerationError("Model not loaded; call load_model() first")

        def _run() -> tuple[str, int, str]:
            inputs = self._encode(request.prompt)
            input_len = inputs["input_ids"].shape[1]
            if request.seed is not None:
                self._torch.manual_seed(request.seed)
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
        try:
            text, tokens_generated, finish_reason = await asyncio.to_thread(_run)
        except Exception as exc:
            raise EngineGenerationError(f"{type(exc).__name__}: {exc}") from exc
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

        from transformers import StoppingCriteria, StoppingCriteriaList, TextStreamer

        torch = self._torch
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | Exception | None] = asyncio.Queue()

        # Set when the caller stops listening, e.g. on a timeout. Generation would
        # otherwise go on in its thread and slow down the next requests.
        abandoned = threading.Event()

        class _StopWhenAbandoned(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full(
                    (input_ids.shape[0],), abandoned.is_set(), device=input_ids.device
                )

        def _post(item: str | Exception | None) -> None:
            if not abandoned.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, item)

        class _QueueStreamer(TextStreamer):
            def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
                _post(text)

        def _generate() -> None:
            # Without skip_prompt the prompt is the first chunk, which would be
            # timed as the first token and counted as output.
            streamer = _QueueStreamer(self._tokenizer, skip_prompt=True, skip_special_tokens=True)
            inputs = self._encode(request.prompt)
            if request.seed is not None:
                self._torch.manual_seed(request.seed)
            with self._torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=request.max_tokens,
                    temperature=max(request.temperature, 1e-5),
                    top_p=request.top_p,
                    do_sample=request.temperature > 0,
                    pad_token_id=self._tokenizer.eos_token_id,
                    streamer=streamer,
                    stopping_criteria=StoppingCriteriaList([_StopWhenAbandoned()]),
                )
            if request.on_usage is not None:
                input_tokens = inputs["input_ids"].shape[1]
                request.on_usage(TokenUsage(input_tokens, output_ids.shape[1] - input_tokens))

        def _run() -> None:
            # The outcome is queued by the thread that queued the text, so it
            # always arrives after the last chunk.
            outcome: Exception | None = None
            try:
                _generate()
            except Exception as exc:
                outcome = exc
            _post(outcome)

        threading.Thread(target=_run, daemon=True).start()

        try:
            while (item := await queue.get()) is not None:
                if isinstance(item, Exception):
                    raise EngineGenerationError(f"{type(item).__name__}: {item}") from item
                yield item
        finally:
            abandoned.set()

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

            process = self._process or psutil.Process()
            # The first call on a process object has nothing to compare with and
            # returns 0, so it only counts if load_model() started the interval.
            if self._process is not None:
                usage.cpu_percent = process.cpu_percent(interval=None)
            usage.memory_mb = process.memory_info().rss / (1024 * 1024)
        except ImportError:
            pass

        if self._torch is not None and self._resolved_device == "cuda":
            try:
                usage.gpu_memory_mb = self._torch.cuda.memory_allocated() / (1024 * 1024)
                usage.gpu_name = self._torch.cuda.get_device_name()
            except Exception:
                pass

        return usage

    async def shutdown(self) -> None:
        self._model = None
        self._tokenizer = None
        if self._resolved_device == "cuda" and self._torch is not None:
            # Also after a failed load, which can leave weights in a reference cycle.
            gc.collect()
            self._torch.cuda.empty_cache()

    def get_load_metrics(self) -> LoadMetrics:
        # The peak covers loading and every request so far: the KV cache and
        # activations come on top of the weights.
        if self._model is not None and self._resolved_device == "cuda":
            self._peak_gpu_memory_mb = self._torch.cuda.max_memory_allocated() / (1024 * 1024)
        return LoadMetrics(
            load_time_seconds=self._load_time_seconds,
            gpu_memory_mb=self._gpu_memory_mb,
            peak_gpu_memory_mb=self._peak_gpu_memory_mb,
            model_size_disk_gb=self._model_size_disk_gb,
        )
