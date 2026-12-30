import enum
from typing import Literal


class JobStatus(str, enum.Enum):
    PENDING = "pending"
    QUEUED = "queued"
    INITIALIZING = "initializing"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATUSES = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


class UserRole(str, enum.Enum):
    ADMIN = "admin"
    MEMBER = "member"


class ModelSource(str, enum.Enum):
    MANUAL = "manual"
    HUGGINGFACE = "huggingface"


class EngineType(str, enum.Enum):
    TRANSFORMERS = "transformers"
    VLLM = "vllm"
    SGLANG = "sglang"


class QuantizationMethod(str, enum.Enum):
    """Numerical precision / quantization scheme a benchmark run can use.

    Not every value is valid for every (model, hardware, engine) triple --
    see SUPPORTED_QUANTIZATION_BY_ENGINE. Compatibility is checked, never
    assumed, when a quantization comparison is created or run.
    """

    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"
    INT4 = "int4"
    AWQ = "awq"
    GPTQ = "gptq"


# Which quantization methods each engine adapter can plausibly run.
# TRANSFORMERS loads the model in-process, so it can apply FP32/FP16/BF16
# directly and INT8/INT4 via bitsandbytes; AWQ/GPTQ require the checkpoint
# itself to already be quantized in that format. VLLM/SGLANG only talk to an
# already-running remote server, so the quantization is whatever that server
# was started with -- these engines can still be *labelled* with a method for
# comparison purposes, but loading-time/memory metrics are not measurable
# locally for them (documented as such in the comparison result).
SUPPORTED_QUANTIZATION_BY_ENGINE: dict[EngineType, list[QuantizationMethod]] = {
    EngineType.TRANSFORMERS: [
        QuantizationMethod.FP32,
        QuantizationMethod.FP16,
        QuantizationMethod.BF16,
        QuantizationMethod.INT8,
        QuantizationMethod.INT4,
    ],
    EngineType.VLLM: [
        QuantizationMethod.FP16,
        QuantizationMethod.BF16,
        QuantizationMethod.INT8,
        QuantizationMethod.AWQ,
        QuantizationMethod.GPTQ,
    ],
    EngineType.SGLANG: [
        QuantizationMethod.FP16,
        QuantizationMethod.BF16,
        QuantizationMethod.AWQ,
        QuantizationMethod.GPTQ,
    ],
}

# Metrics that require the engine to load the model in this process. Remote
# engines (vLLM/SGLang) cannot report these for the server they talk to.
LOCALLY_MEASURABLE_LOAD_METRICS = {EngineType.TRANSFORMERS}

# Must match the worker (workers/app/benchmark/prompts.py).
PromptDataset = Literal["general", "coding", "summarization"]
