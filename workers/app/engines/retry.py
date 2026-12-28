from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager

import httpx

from app.engines.types import EngineConnectionError, EngineGenerationError, EngineTimeoutError

# Retrying is only "safe" for idempotent reads and for failures that are
# clearly transient (connection drop, timeout, 5xx). A 4xx means the request
# itself was invalid — retrying it would just repeat the same error.
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


@contextmanager
def stream_errors() -> Iterator[None]:
    """Turns HTTP failures of a streamed request into engine errors, so a
    benchmark counts one failed request instead of aborting. Streams are not
    retried: a retry would hide the failure and distort the timings."""
    try:
        yield
    except httpx.HTTPStatusError as exc:
        raise EngineGenerationError(
            f"Engine endpoint returned {exc.response.status_code}"
        ) from exc
    except httpx.TransportError as exc:
        raise EngineConnectionError(str(exc)) from exc


async def call_with_retries[T](
    fn: Callable[[], Awaitable[T]],
    max_retries: int,
    base_delay_seconds: float = 0.5,
) -> T:
    attempt = 0
    while True:
        try:
            return await fn()
        except httpx.TimeoutException as exc:
            if attempt >= max_retries:
                raise EngineTimeoutError(str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in _RETRYABLE_STATUS or attempt >= max_retries:
                raise EngineConnectionError(
                    f"Engine endpoint returned {exc.response.status_code}: "
                    f"{exc.response.text[:500]}"
                ) from exc
        except httpx.TransportError as exc:
            if attempt >= max_retries:
                raise EngineConnectionError(str(exc)) from exc

        await asyncio.sleep(base_delay_seconds * (2**attempt))
        attempt += 1
