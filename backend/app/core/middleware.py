import asyncio
import contextlib
import logging
from collections.abc import Callable

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.exceptions import error_envelope

logger = logging.getLogger("app.errors")


MEGABYTE = 1024 * 1024
# What an oversized upload may still send after the refusal, see _finish_politely.
DRAIN_LIMIT_BYTES = 64 * MEGABYTE
DRAIN_LIMIT_SECONDS = 15.0
# Without this the server would go on reading an endless upload after the answer.
CLOSE_CONNECTION = {"Connection": "close"}


def describe_size(size: int) -> str:
    return f"{size / MEGABYTE:g} MB" if size >= MEGABYTE else f"{size} bytes"


class RequestSizeLimitMiddleware:
    """Refuses oversized bodies while they are being read, so a missing or false
    Content-Length does not get around the limit. A path in `path_limits` has a
    larger limit, but only for a request with a valid token: the body is held in
    memory before the endpoint can check who sent it."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        default_limit: int,
        path_limits: dict[str, int] | None = None,
        is_signed_in: Callable[[str], bool] = lambda _authorization: True,
    ) -> None:
        self.app = app
        self.default_limit = default_limit
        self.path_limits = path_limits or {}
        self.is_signed_in = is_signed_in

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope["headers"])
        limit, refusal = self._limit(scope, headers)
        declared = headers.get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            await refusal(scope, receive, _finish_politely(receive, send))
            return

        received = 0
        is_oversized = False

        async def limited_receive() -> Message:
            nonlocal received, is_oversized
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                is_oversized = True
                raise HTTPException(status_code=413)
            return message

        polite_send = _finish_politely(receive, send)
        has_refused = False

        async def replacing_send(message: Message) -> None:
            """Whatever the app made of the interrupted body, answer with the
            real reason."""
            nonlocal has_refused
            if not is_oversized:
                await send(message)
            elif not has_refused:
                has_refused = True
                await refusal(scope, receive, polite_send)

        await self.app(scope, limited_receive, replacing_send)

    def _limit(self, scope: Scope, headers: dict[bytes, bytes]) -> tuple[int, JSONResponse]:
        """The limit of this request and the answer to one that exceeds it."""
        larger = self.path_limits.get(scope["path"].rstrip("/"))
        limit = self.default_limit if larger is None else larger
        if larger is not None and larger > self.default_limit:
            authorization = headers.get(b"authorization", b"").decode("latin-1")
            if not self.is_signed_in(authorization):
                refusal = JSONResponse(
                    error_envelope("Sign in to continue"),
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer", **CLOSE_CONNECTION},
                )
                return self.default_limit, refusal
        message = f"The request is too large. The limit is {describe_size(limit)}."
        refusal = JSONResponse(error_envelope(message), status_code=413, headers=CLOSE_CONNECTION)
        return limit, refusal


def _finish_politely(receive: Receive, send: Send) -> Send:
    """Sends the answer at once but ends it only after the client stopped
    sending. Closing the connection earlier makes the operating system discard
    the answer, and the client reports a broken connection instead of the reason.
    What still arrives is thrown away, up to a limit."""

    async def polite_send(message: Message) -> None:
        if message["type"] != "http.response.body" or message.get("more_body"):
            await send(message)
            return
        await send({**message, "more_body": True})
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(_drain(receive), DRAIN_LIMIT_SECONDS)
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    return polite_send


async def _drain(receive: Receive) -> None:
    remaining = DRAIN_LIMIT_BYTES
    while remaining > 0:
        message = await receive()
        if message["type"] != "http.request" or not message.get("more_body"):
            return
        remaining -= len(message.get("body", b""))


class UnhandledErrorMiddleware:
    """Turns an unexpected exception into the JSON envelope. Starlette's own
    handler sits outside CORS, so a browser would report a network failure
    instead of the server error."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        has_started = False

        async def tracked_send(message: Message) -> None:
            nonlocal has_started
            has_started = has_started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, tracked_send)
        except Exception:
            if has_started:
                raise
            logger.exception("Unhandled error on %s %s", scope["method"], scope["path"])
            response = JSONResponse(error_envelope("Internal server error"), status_code=500)
            await response(scope, receive, send)


class SecurityHeadersMiddleware:
    HEADERS = [
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"referrer-policy", b"no-referrer"),
        (b"cache-control", b"no-store"),
    ]

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                present = {name.lower() for name, _ in message["headers"]}
                extra = [(k, v) for k, v in self.HEADERS if k not in present]
                message = {**message, "headers": [*message["headers"], *extra]}
            await send(message)

        await self.app(scope, receive, send_with_headers)
