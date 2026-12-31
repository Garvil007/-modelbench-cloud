from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager

import httpx

from app.engines.types import (
    EngineConnectionError,
    EngineGenerationError,
    EngineNotFoundError,
    EngineTimeoutError,
)

# Retrying is only "safe" for idempotent reads and for failures that are
# clearly transient (connection drop, timeout, 5xx). A 4xx means the request
# itself was invalid — retrying it would just repeat the same error.
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


_HINTS = {
    401: "check the engine's API key",
    403: "check the engine's API key",
    404: "check the engine's address and model",
}


def _describe_status(exc: httpx.HTTPStatusError) -> str:
    """Leaves out the server's own words, which can quote internals."""
    status = exc.response.status_code
    hint = f" ({_HINTS[status]})" if status in _HINTS else ""
    return f"Engine endpoint returned {status}{hint}"


def _describe(exc: httpx.HTTPError) -> str:
    """Timeouts and dropped connections often come without a text."""
    return str(exc) or type(exc).__name__


@contextmanager
def stream_errors() -> Iterator[None]:
    """Turns HTTP failures of a streamed request into engine errors, so a
    benchmark counts one failed request instead of aborting. Streams are not
    retried: a retry would hide the failure and distort the timings."""
    try:
        yield
    except httpx.HTTPStatusError as exc:
        raise EngineGenerationError(_describe_status(exc)) from exc
    except httpx.TimeoutException as exc:
        raise EngineTimeoutError(_describe(exc)) from exc
    except httpx.HTTPError as exc:
        raise EngineConnectionError(_describe(exc)) from exc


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
                raise EngineTimeoutError(_describe(exc)) from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == httpx.codes.NOT_FOUND:
                raise EngineNotFoundError(_describe_status(exc)) from exc
            if status not in _RETRYABLE_STATUS or attempt >= max_retries:
                raise EngineConnectionError(_describe_status(exc)) from exc
        except httpx.HTTPError as exc:
            if attempt >= max_retries:
                raise EngineConnectionError(_describe(exc)) from exc

        await asyncio.sleep(base_delay_seconds * (2**attempt))
        attempt += 1
