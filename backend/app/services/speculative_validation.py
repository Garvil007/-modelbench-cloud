"""Checks a speculative decoding configuration against the engine, the model and
the GPU that were chosen for a run."""

import json
import shlex

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import InvalidInputError
from app.crud import crud
from app.models import BenchmarkConfiguration, GpuDevice, InferenceEngine, ModelEntry
from app.models.enums import CompatibilityStatus, EngineType, SpeculativeMethod
from app.schemas.benchmarks import BenchmarkJobCreate
from app.schemas.speculative import (
    CONFIGURATION_KEY,
    SpeculativeCheckRead,
    SpeculativeCheckRequest,
    SpeculativeDecodingConfig,
    SpeculativeIssue,
)
from app.services.speculative_support import ENGINE_SUPPORT, METHOD_LABELS, assess

_SGLANG_ALGORITHMS = {
    SpeculativeMethod.EAGLE3: "EAGLE3",
    SpeculativeMethod.EAGLE: "EAGLE",
    SpeculativeMethod.DRAFT_MODEL: "STANDALONE",
}


def _required(config: SpeculativeDecodingConfig) -> list[SpeculativeIssue]:
    issues = []
    if config.method is None:
        issues.append(SpeculativeIssue(field="method", message="Choose a speculative method"))
    if config.draft_model is None:
        needs = METHOD_LABELS[config.method] if config.method else "Speculative decoding"
        issues.append(
            SpeculativeIssue(
                field="draft_model",
                message=f"{needs} needs a draft model: the name the server was started with",
            )
        )
    if config.num_speculative_tokens is None:
        issues.append(
            SpeculativeIssue(
                field="num_speculative_tokens", message="Set the number of speculative tokens"
            )
        )
    return issues


def _check_target(
    config: SpeculativeDecodingConfig, engine: InferenceEngine, model: ModelEntry
) -> tuple[str | None, list[SpeculativeIssue]]:
    """The run is saved under the registered model and sent to the engine's
    model, so the target cannot be a third one."""
    expected = engine.model_path or model.hf_model_id
    target = config.target_model or expected
    if target is None:
        message = "Name the target model: neither the engine nor the registered model does"
    elif expected and target != expected:
        owner = f"The engine {engine.name}" if engine.model_path else "The selected model"
        message = f"{owner} runs {expected}, not {target}"
    elif target == config.draft_model:
        issue = SpeculativeIssue(
            field="draft_model", message="The draft model has to differ from the target model"
        )
        return target, [issue]
    else:
        return target, []
    return target, [SpeculativeIssue(field="target_model", message=message)]


def _check_options(
    config: SpeculativeDecodingConfig, engine_type: EngineType
) -> list[SpeculativeIssue]:
    engine = ENGINE_SUPPORT[engine_type]
    known = {option.name: option for option in engine.options}
    issues = []
    for name, value in config.engine_options.items():
        option = known.get(name)
        if option is None:
            offer = ", ".join(known) or "none"
            message = f"{engine.label} has no option {name[:50]!r} here. Available: {offer}"
        elif not option.min <= value <= option.max:
            message = f"{option.label} must be from {option.min} to {option.max}"
        else:
            continue
        issues.append(SpeculativeIssue(field="engine_options", message=message))
    if not issues and engine_type == EngineType.SGLANG:
        issues += _check_tree(config)
    return issues


def _check_tree(config: SpeculativeDecodingConfig) -> list[SpeculativeIssue]:
    tokens = config.num_speculative_tokens
    steps = config.engine_options.get("num_steps", tokens)
    branches = config.engine_options.get("eagle_topk", 1)
    if not steps or not tokens:
        return []
    # The first step drafts one token per branch, later ones branch each of them.
    capacity = branches + (steps - 1) * branches**2
    if branches == 1 and steps != tokens:
        # SGLang would silently change the token count to match the steps.
        message = (
            f"With one branch per step, {steps} draft steps propose {steps} tokens, not {tokens}"
        )
    elif tokens > capacity:
        message = (
            f"{steps} draft steps with {branches} branches propose at most {capacity} tokens, "
            f"not {tokens}"
        )
    else:
        return []
    return [SpeculativeIssue(field="engine_options", message=message)]


def _check_gpu(
    config: SpeculativeDecodingConfig, gpu: GpuDevice | None
) -> tuple[list[SpeculativeIssue], list[str]]:
    needed = config.hardware_requirements.min_gpu_memory_gb
    if needed is None:
        return [], []
    if gpu is None or gpu.memory_gb is None:
        return [], [f"The requirement of {needed:g} GB was not checked: no GPU with a known size"]
    if gpu.memory_gb >= needed:
        return [], []
    message = f"{gpu.name} has {gpu.memory_gb:g} GB of memory, but {needed:g} GB are required"
    return [SpeculativeIssue(field="hardware_requirements", message=message)], []


def launch_command(
    config: SpeculativeDecodingConfig, engine_type: EngineType, target: str
) -> str | None:
    """The documented way to start such a server. ModelBench never runs it."""
    if not (config.method and config.draft_model and config.num_speculative_tokens):
        return None
    tokens = config.num_speculative_tokens
    if engine_type == EngineType.VLLM:
        settings = {
            "method": config.method.value,
            "model": config.draft_model,
            **({"revision": config.draft_revision} if config.draft_revision else {}),
            "num_speculative_tokens": tokens,
        }
        revision = ["--revision", config.target_revision] if config.target_revision else []
        return shlex.join(
            ["vllm", "serve", target, *revision, "--speculative-config", json.dumps(settings)]
        )
    algorithm = _SGLANG_ALGORITHMS.get(config.method)
    if engine_type != EngineType.SGLANG or algorithm is None:
        return None
    flags = {
        "--model-path": target,
        "--revision": config.target_revision,
        "--speculative-algorithm": algorithm,
        "--speculative-draft-model-path": config.draft_model,
        "--speculative-draft-model-revision": config.draft_revision,
        "--speculative-num-steps": config.engine_options.get("num_steps", tokens),
        "--speculative-eagle-topk": config.engine_options.get("eagle_topk", 1),
        # SGLang also counts the token that the target model adds itself.
        "--speculative-num-draft-tokens": tokens + 1,
    }
    words = [
        str(word) for flag, value in flags.items() if value is not None for word in (flag, value)
    ]
    return shlex.join(["python", "-m", "sglang.launch_server", *words])


def check_speculative(
    config: SpeculativeDecodingConfig,
    engine: InferenceEngine,
    model: ModelEntry,
    gpu: GpuDevice | None = None,
) -> SpeculativeCheckRead:
    engine_type = engine.engine_type
    support = ENGINE_SUPPORT[engine_type]
    if not support.releases:
        # Any further problem would only distract from this one.
        return SpeculativeCheckRead(
            is_valid=False,
            compatibility=CompatibilityStatus.UNSUPPORTED,
            issues=[SpeculativeIssue(field="engine", message=support.notes)],
            notes=[],
            target_model=None,
            launch_command=None,
        )
    target, target_issues = _check_target(config, engine, model)
    gpu_issues, notes = _check_gpu(config, gpu)
    issues = [
        *_required(config),
        *target_issues,
        *_check_options(config, engine_type),
        *gpu_issues,
    ]
    status = CompatibilityStatus.UNVERIFIED
    if config.method:
        assessment = assess(engine_type, config.method, model.architecture, engine.version)
        status = assessment.status
        if status == CompatibilityStatus.UNSUPPORTED:
            issues += [SpeculativeIssue(field="method", message=m) for m in assessment.reasons]
        else:
            notes = [*assessment.reasons, *notes]
    command = None
    if not issues and target is not None:
        command = launch_command(config, engine_type, target)
    return SpeculativeCheckRead(
        is_valid=not issues,
        compatibility=status,
        issues=issues,
        notes=notes,
        target_model=target,
        launch_command=command,
    )


async def check_request(db: AsyncSession, request: SpeculativeCheckRequest) -> SpeculativeCheckRead:
    engine = await crud.get_inference_engine(db, request.inference_engine_id)
    model = await crud.get_model(db, request.model_id)
    gpu = await db.get(GpuDevice, request.gpu_device_id) if request.gpu_device_id else None
    return check_speculative(request.speculative_decoding, engine, model, gpu)


async def resolve_configuration(
    db: AsyncSession, payload: BenchmarkJobCreate
) -> BenchmarkConfiguration | None:
    """What to save with a run so that its worker knows what to verify. None for
    a standard run, which is stored exactly as before."""
    config = payload.speculative_decoding
    if config is None or not config.enabled:
        await _refuse_hidden_speculation(db, payload)
        return None
    if payload.configuration_id is not None:
        raise InvalidInputError("Send either configuration_id or speculative_decoding, not both")
    check = await check_request(
        db,
        SpeculativeCheckRequest(
            model_id=payload.model_id,
            inference_engine_id=payload.inference_engine_id,
            gpu_device_id=payload.gpu_device_id,
            speculative_decoding=config,
        ),
    )
    if not check.is_valid:
        problems = "; ".join(issue.message for issue in check.issues)
        raise InvalidInputError(f"Speculative decoding cannot run like this: {problems}")
    saved = {
        **config.model_dump(mode="json"),
        "target_model": check.target_model,
        "compatibility": check.compatibility.value,
        "compatibility_notes": check.notes,
    }
    return BenchmarkConfiguration(
        name="Speculative decoding",
        quantization=payload.quantization,
        batch_size=payload.batch_size,
        concurrency=payload.concurrency,
        input_tokens=payload.input_tokens,
        output_tokens=payload.output_tokens,
        extra_params={CONFIGURATION_KEY: saved},
    )


async def _refuse_hidden_speculation(db: AsyncSession, payload: BenchmarkJobCreate) -> None:
    """Otherwise the configuration of another run would skip the checks for this
    engine and model."""
    if payload.configuration_id is None:
        return
    configuration = await db.get(BenchmarkConfiguration, payload.configuration_id)
    if configuration and CONFIGURATION_KEY in (configuration.extra_params or {}):
        raise InvalidInputError(
            "This configuration uses speculative decoding. Send speculative_decoding instead"
        )
