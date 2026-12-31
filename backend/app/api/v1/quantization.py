import uuid
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import limit_jobs
from app.crud import crud
from app.db.session import get_db
from app.models.enums import SUPPORTED_QUANTIZATION_BY_ENGINE, EngineType
from app.schemas.benchmarks import BenchmarkJobRead, BenchmarkResultRead
from app.schemas.common import ApiEnvelope
from app.schemas.quantization import (
    QuantizationComparisonCreate,
    QuantizationComparisonDetail,
    QuantizationComparisonRead,
    QuantizationComparisonRow,
    QuantizationMethodResult,
    QuantizationResultRead,
    SupportedQuantizationRead,
)
from app.services.dispatch import dispatch_job
from app.services.worker_status import dispatch_options

router = APIRouter(prefix="/quantization-comparisons", tags=["quantization"])

_NOTES = {
    EngineType.TRANSFORMERS: (
        "Loads the model in this process. FP32/FP16/BF16 are applied directly; "
        "INT8/INT4 require bitsandbytes + a CUDA device and are skipped "
        "otherwise. AWQ, GPTQ and GGUF models need a server that runs them."
    ),
    EngineType.VLLM: (
        "The format of a vLLM server is fixed when it starts. The method you "
        "choose here is only a label for the results; it does not change the "
        "server. Load time, GPU memory and disk size are not measured."
    ),
    EngineType.SGLANG: (
        "The format of an SGLang server is fixed when it starts. The method you "
        "choose here is only a label for the results; it does not change the "
        "server. Load time, GPU memory and disk size are not measured."
    ),
    EngineType.LLAMACPP: (
        "Runs GGUF files. Start llama-server without a model, so that it can switch "
        "between the files it finds. A method without a matching file is skipped. "
        "GPU memory is not measured."
    ),
}

# Metrics compared against baseline in the comparison table, in display order.
_COMPARISON_METRICS = [
    "model_load_time_seconds",
    "gpu_memory_mb",
    "peak_gpu_memory_mb",
    "model_size_disk_gb",
    "quality_score",
    "throughput_tokens_per_sec",
    "latency_p95_ms",
    "ttft_avg_ms",
]


@router.get("/supported-configs", response_model=ApiEnvelope[SupportedQuantizationRead])
async def get_supported_configs(
    engine_type: EngineType = Query(...),
) -> ApiEnvelope[SupportedQuantizationRead]:
    """Documents which quantization methods are plausible for an engine
    type, and why -- this is never inferred from the model or hardware
    actually present, only from what each adapter is capable of running."""
    methods = SUPPORTED_QUANTIZATION_BY_ENGINE.get(engine_type, [])
    data = SupportedQuantizationRead(
        engine_type=engine_type.value,
        supported_methods=[m.value for m in methods],
        notes=_NOTES.get(engine_type, ""),
    )
    return ApiEnvelope(success=True, data=data)


@router.get("", response_model=ApiEnvelope[list[QuantizationComparisonRead]])
async def list_quantization_comparisons(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[list[QuantizationComparisonRead]]:
    comparisons = await crud.list_quantization_comparisons(db, skip, limit)
    return ApiEnvelope(
        success=True,
        data=[QuantizationComparisonRead.model_validate(c) for c in comparisons],
    )


@router.post(
    "",
    response_model=ApiEnvelope[QuantizationComparisonRead],
    status_code=201,
    dependencies=[Depends(limit_jobs)],
)
async def create_quantization_comparison(
    payload: QuantizationComparisonCreate, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[QuantizationComparisonRead]:
    options = await dispatch_options(db, payload.inference_engine_id)
    comparison = await crud.create_quantization_comparison(db, payload)

    await dispatch_job(db, "quantization.run", comparison, options)
    return ApiEnvelope(success=True, data=QuantizationComparisonRead.model_validate(comparison))


@router.get("/{comparison_id}", response_model=ApiEnvelope[QuantizationComparisonRead])
async def get_quantization_comparison(
    comparison_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[QuantizationComparisonRead]:
    comparison = await crud.get_quantization_comparison(db, comparison_id)
    return ApiEnvelope(success=True, data=QuantizationComparisonRead.model_validate(comparison))


@router.post("/{comparison_id}/cancel", response_model=ApiEnvelope[QuantizationComparisonRead])
async def cancel_quantization_comparison(
    comparison_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[QuantizationComparisonRead]:
    comparison = await crud.cancel_quantization_comparison(db, comparison_id)
    return ApiEnvelope(success=True, data=QuantizationComparisonRead.model_validate(comparison))


def _pct_diff(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None or baseline == 0:
        return None
    return ((value - baseline) / abs(baseline)) * 100


@router.get("/{comparison_id}/results", response_model=ApiEnvelope[QuantizationComparisonDetail])
async def get_quantization_comparison_results(
    comparison_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[QuantizationComparisonDetail]:
    comparison = await crud.get_quantization_comparison_detail(db, comparison_id)

    methods: list[QuantizationMethodResult] = []
    raw_rows: dict[str, dict[str, Any]] = {}
    for job in comparison.jobs:
        qr = job.quantization_result
        # Without a successful request the stored timings are zeros, not measurements.
        measured = job.result if job.result and job.result.successful_requests else None
        row: dict[str, Any] = {
            "quantization": job.quantization or (qr.quantization_method if qr else "unknown"),
            "supported": qr.supported if qr else False,
            "skip_reason": qr.skip_reason if qr else None,
            "model_load_time_seconds": qr.model_load_time_seconds if qr else None,
            "gpu_memory_mb": qr.gpu_memory_mb if qr else None,
            "peak_gpu_memory_mb": qr.peak_gpu_memory_mb if qr else None,
            "model_size_disk_gb": qr.model_size_disk_gb if qr else None,
            "quality_score": qr.quality_score if qr else None,
            "throughput_tokens_per_sec": measured.throughput_tokens_per_sec if measured else None,
            "latency_p95_ms": measured.latency_p95_ms if measured else None,
            "ttft_avg_ms": measured.ttft_avg_ms if measured else None,
        }
        raw_rows[row["quantization"]] = row
        methods.append(
            QuantizationMethodResult(
                quantization=row["quantization"],
                job=BenchmarkJobRead.model_validate(job),
                benchmark_result=(
                    BenchmarkResultRead.model_validate(job.result) if job.result else None
                ),
                quantization_result=QuantizationResultRead.model_validate(qr) if qr else None,
            )
        )

    baseline_row = raw_rows.get(comparison.baseline_quantization)
    comparison_table = [
        QuantizationComparisonRow(
            quantization=row["quantization"],
            supported=row["supported"],
            skip_reason=row["skip_reason"],
            model_load_time_seconds=row["model_load_time_seconds"],
            gpu_memory_mb=row["gpu_memory_mb"],
            peak_gpu_memory_mb=row["peak_gpu_memory_mb"],
            model_size_disk_gb=row["model_size_disk_gb"],
            quality_score=row["quality_score"],
            throughput_tokens_per_sec=row["throughput_tokens_per_sec"],
            latency_p95_ms=row["latency_p95_ms"],
            ttft_avg_ms=row["ttft_avg_ms"],
            is_baseline=row["quantization"] == comparison.baseline_quantization,
            pct_vs_baseline={
                metric: _pct_diff(row[metric], baseline_row[metric] if baseline_row else None)
                for metric in _COMPARISON_METRICS
            },
        )
        for row in raw_rows.values()
    ]

    detail = QuantizationComparisonDetail(
        comparison=QuantizationComparisonRead.model_validate(comparison),
        methods=methods,
        comparison_table=comparison_table,
    )
    return ApiEnvelope(success=True, data=detail)
