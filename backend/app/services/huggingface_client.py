"""Reusable client for the public Hugging Face Hub API.

Only metadata is ever fetched here (search results, model config, file
listings) — model weights are never downloaded. Parameter counts come from
the Hub's `safetensors.total` field when the model exposes it; otherwise a
best-effort count is parsed out of the model name (e.g. "Llama-3-8B" -> 8B)
and explicitly flagged as `parameters_estimated=True` so callers never
present a guess as a measured fact.
"""

import asyncio
import json
import logging
import re
from datetime import datetime

import httpx
from redis.exceptions import RedisError

from app.core.config import get_settings
from app.core.exceptions import InvalidInputError, NotFoundError, UpstreamServiceError
from app.db.redis import redis_client
from app.schemas.huggingface import HFModelDetail, HFModelSummary, HFSearchResult

logger = logging.getLogger("app.huggingface")

settings = get_settings()

_PARAM_NAME_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*[bB](?:illion)?\b")
_GGUF_QUANT_PATTERN = re.compile(r"(?i)(q\d(?:_[0-9a-z]+)*|f16|f32|bf16)")
_REPO_ID_PATTERN = re.compile(r"[A-Za-z0-9][\w.-]*(/[A-Za-z0-9_][\w.-]*)?", re.ASCII)
_MAX_RETRIES = 2


async def _read_cache(key: str) -> dict | list | None:
    """The cache only saves time, so the lookup works without it."""
    try:
        cached = await redis_client.get(key)
        return json.loads(cached) if cached else None
    except (RedisError, OSError, ValueError) as exc:
        logger.warning("Model cache is not readable (%s)", type(exc).__name__)
        return None


async def _write_cache(key: str, value: dict | list, ttl_seconds: int) -> None:
    try:
        await redis_client.set(key, json.dumps(value), ex=ttl_seconds)
    except (RedisError, OSError) as exc:
        logger.warning("Model cache is not writable (%s)", type(exc).__name__)


def _headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if settings.huggingface_token:
        headers["Authorization"] = f"Bearer {settings.huggingface_token}"
    return headers


async def _request(path: str, params: dict | None = None) -> dict | list:
    url = f"{settings.huggingface_api_base}{path}"

    async with httpx.AsyncClient(timeout=15.0) as client:
        for attempt in range(_MAX_RETRIES + 1):
            try:
                response = await client.get(url, params=params, headers=_headers())
            except httpx.RequestError as exc:
                if attempt < _MAX_RETRIES:
                    await asyncio.sleep(1 + attempt)
                    continue
                logger.warning("Hugging Face is unreachable: %r", exc)
                raise UpstreamServiceError(
                    "Hugging Face is not reachable right now", status_code=502
                ) from exc

            if response.status_code in (401, 403, 404):
                # The Hugging Face Hub API returns 401 both for a model that
                # truly doesn't exist and for one that is private/gated to
                # us, to avoid confirming the existence of private repos.
                # We cannot tell those apart, so we say so rather than guess.
                raise NotFoundError(
                    "Model not found, or it is private/gated on Hugging Face and "
                    "not accessible without an authorized access token."
                )
            if response.status_code == 429:
                if attempt < _MAX_RETRIES:
                    await asyncio.sleep(2 + attempt * 2)
                    continue
                raise UpstreamServiceError(
                    "Hugging Face API rate limit reached. Try again shortly.",
                    status_code=429,
                )
            if response.status_code >= 500:
                if attempt < _MAX_RETRIES:
                    await asyncio.sleep(1 + attempt)
                    continue
                raise UpstreamServiceError(
                    f"Hugging Face API returned {response.status_code}", status_code=502
                )

            try:
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPStatusError, ValueError) as exc:
                logger.warning("Unusable Hugging Face response: %r", exc)
                raise UpstreamServiceError(
                    "Hugging Face sent an answer that cannot be used", status_code=502
                ) from exc

    raise AssertionError("every attempt returns or raises")


def _estimate_params_billion(hf_model_id: str) -> float | None:
    match = _PARAM_NAME_PATTERN.search(hf_model_id)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _extract_formats_and_quant(siblings: list[dict]) -> tuple[list[str], list[str]]:
    filenames = [s.get("rfilename", "") for s in siblings]
    formats: set[str] = set()
    quant: set[str] = set()

    for name in filenames:
        lower = name.lower()
        if lower.endswith(".safetensors"):
            formats.add("safetensors")
            if "bnb" in lower or "8bit" in lower or "4bit" in lower:
                quant.add("bitsandbytes")
        elif lower.endswith(".bin"):
            formats.add("pytorch")
        elif lower.endswith(".gguf"):
            formats.add("gguf")
            match = _GGUF_QUANT_PATTERN.search(lower)
            if match:
                quant.add(f"gguf:{match.group(1)}")
        elif lower.endswith(".onnx"):
            formats.add("onnx")
        elif lower.endswith(".tflite"):
            formats.add("tflite")
        elif "awq" in lower:
            quant.add("AWQ")
        elif "gptq" in lower:
            quant.add("GPTQ")

    return sorted(formats), sorted(quant)


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _to_summary(raw: dict) -> HFModelSummary:
    hf_model_id = raw.get("id") or raw.get("modelId") or ""
    config = raw.get("config") or {}
    architectures = config.get("architectures") or []
    safetensors = raw.get("safetensors") or {}
    exact_params = safetensors.get("total")

    if exact_params:
        parameters_billion: float | None = round(exact_params / 1e9, 3)
        parameters_estimated = False
    else:
        parameters_billion = _estimate_params_billion(hf_model_id)
        parameters_estimated = parameters_billion is not None

    return HFModelSummary(
        hf_model_id=hf_model_id,
        name=hf_model_id.split("/")[-1] if hf_model_id else "",
        author=raw.get("author"),
        architecture=architectures[0] if architectures else None,
        task=raw.get("pipeline_tag"),
        license=next(
            (t.split(":", 1)[1] for t in raw.get("tags", []) if t.startswith("license:")), None
        ),
        downloads=raw.get("downloads"),
        likes=raw.get("likes"),
        tags=raw.get("tags", []),
        is_gated=bool(raw.get("gated")),
        is_private=bool(raw.get("private")),
        parameters_billion=parameters_billion,
        parameters_estimated=parameters_estimated,
        model_url=f"https://huggingface.co/{hf_model_id}",
        last_modified=_parse_datetime(raw.get("lastModified")),
    )


def _to_detail(raw: dict) -> HFModelDetail:
    summary = _to_summary(raw)
    siblings = raw.get("siblings") or []
    model_formats, quantization_formats = _extract_formats_and_quant(siblings)

    estimated_memory_gb = None
    if summary.parameters_billion:
        # fp16 weights (2 bytes/param) plus ~20% overhead for activations and
        # the KV cache; actual usage depends on quantization, batch size and
        # context length, so this is a rough sizing estimate only.
        estimated_memory_gb = round(summary.parameters_billion * 2 * 1.2, 2)

    card_data = raw.get("cardData") or {}
    card_summary = None
    if isinstance(card_data.get("tags"), list) and card_data.get("tags"):
        card_summary = ", ".join(card_data["tags"][:5])

    return HFModelDetail(
        **summary.model_dump(),
        model_formats=model_formats,
        quantization_formats=quantization_formats,
        estimated_memory_gb=estimated_memory_gb,
        sibling_files=[s.get("rfilename", "") for s in siblings],
        card_summary=card_summary,
    )


def _cache_key_for_search(
    query: str | None,
    task: str | None,
    architecture: str | None,
    min_params: float | None,
    max_params: float | None,
) -> str:
    return f"hf:search:{query}:{task}:{architecture}:{min_params}:{max_params}"


async def search_models(
    query: str | None,
    task: str | None,
    architecture: str | None,
    min_params_billion: float | None,
    max_params_billion: float | None,
    limit: int,
    offset: int,
) -> HFSearchResult:
    cache_key = _cache_key_for_search(
        query, task, architecture, min_params_billion, max_params_billion
    )
    raw_items = await _read_cache(cache_key)
    if raw_items is None:
        params: dict = {
            "limit": 100,
            "full": "true",
            "config": "true",
            "sort": "downloads",
            "direction": -1,
        }
        if query:
            params["search"] = query
        if task:
            params["pipeline_tag"] = task

        raw_items = await _request("/api/models", params=params)
        if not isinstance(raw_items, list):
            raw_items = []
        await _write_cache(cache_key, raw_items, settings.huggingface_search_cache_ttl_seconds)

    summaries = [_to_summary(item) for item in raw_items]

    if architecture:
        needle = architecture.lower()
        summaries = [s for s in summaries if s.architecture and needle in s.architecture.lower()]
    if min_params_billion is not None:
        summaries = [
            s
            for s in summaries
            if s.parameters_billion is not None and s.parameters_billion >= min_params_billion
        ]
    if max_params_billion is not None:
        summaries = [
            s
            for s in summaries
            if s.parameters_billion is not None and s.parameters_billion <= max_params_billion
        ]

    total = len(summaries)
    page = summaries[offset : offset + limit]
    return HFSearchResult(
        items=page, total=total, limit=limit, offset=offset, has_more=offset + limit < total
    )


async def get_model_detail(hf_model_id: str) -> HFModelDetail:
    # The id becomes part of a request path that carries our access token, so
    # "../" must not be able to reach another Hub endpoint.
    if not _REPO_ID_PATTERN.fullmatch(hf_model_id):
        raise InvalidInputError("A Hugging Face model id looks like 'owner/name'")
    cache_key = f"hf:model:{hf_model_id}"
    raw = await _read_cache(cache_key)
    if not isinstance(raw, dict):
        raw = await _request(f"/api/models/{hf_model_id}", params={"full": "true"})
        if not isinstance(raw, dict):
            raise NotFoundError(f"Model '{hf_model_id}' not found on Hugging Face Hub")
        await _write_cache(cache_key, raw, settings.huggingface_detail_cache_ttl_seconds)

    return _to_detail(raw)
