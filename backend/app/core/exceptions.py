import logging
import socket

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import DBAPIError
from starlette.exceptions import HTTPException

logger = logging.getLogger("app.errors")

# PostgreSQL error codes that a request can cause although it passed validation.
_FOREIGN_KEY_VIOLATION = "23503"
_UNIQUE_VIOLATION = "23505"
# A null character, text or a number the column cannot hold. 22000 is what the
# driver reports for a number that is too large to send at all.
_UNSTORABLE_VALUE = frozenset({"22000", "22001", "22003", "22021", "22P05"})


class NotFoundError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class ConflictError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class InvalidInputError(Exception):
    """Raised for input that is well-formed JSON but fails domain validation."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class UpstreamServiceError(Exception):
    """Raised when an external service (e.g. the Hugging Face Hub API) fails,
    rate-limits us, or denies access to a gated/private resource."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class UnauthorizedError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class ForbiddenError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class RateLimitedError(Exception):
    def __init__(self, retry_after_seconds: int) -> None:
        self.message = f"Too many requests. Try again in {retry_after_seconds} seconds."
        self.retry_after_seconds = retry_after_seconds
        super().__init__(self.message)


def _describe_validation(exc: RequestValidationError) -> str:
    """Names each field and problem, but never echoes the submitted value: it
    can be a password."""
    problems = [
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
    ]
    return "Validation error: " + "; ".join(problems)


# Server is shutting down or starting, or the connection broke.
_UNAVAILABLE_CLASSES = ("08", "57P")
UNAVAILABLE = "The service is temporarily unavailable. Try again in a moment."


def _describe_database_error(exc: DBAPIError) -> tuple[int, str] | None:
    """Status and message for an error the request caused, or None when the
    fault is ours."""
    code = getattr(exc.orig, "sqlstate", None)
    if exc.connection_invalidated or str(code).startswith(_UNAVAILABLE_CLASSES):
        return status.HTTP_503_SERVICE_UNAVAILABLE, UNAVAILABLE
    if code == _UNIQUE_VIOLATION:
        return status.HTTP_409_CONFLICT, "This already exists"
    if code == _FOREIGN_KEY_VIOLATION:
        return status.HTTP_404_NOT_FOUND, "Something this request refers to does not exist"
    if code in _UNSTORABLE_VALUE:
        return (
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "The request contains a number or character that cannot be stored",
        )
    return None


def error_envelope(error: str) -> dict:
    return {"success": False, "data": None, "error": error}


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(NotFoundError)
    async def not_found_handler(request: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND, content=error_envelope(exc.message)
        )

    @app.exception_handler(ConflictError)
    async def conflict_handler(request: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT, content=error_envelope(exc.message)
        )

    @app.exception_handler(InvalidInputError)
    async def invalid_input_handler(request: Request, exc: InvalidInputError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=error_envelope(exc.message)
        )

    @app.exception_handler(UpstreamServiceError)
    async def upstream_handler(request: Request, exc: UpstreamServiceError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=error_envelope(exc.message))

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=error_envelope(_describe_validation(exc)),
        )

    @app.exception_handler(DBAPIError)
    async def database_handler(request: Request, exc: DBAPIError) -> JSONResponse:
        described = _describe_database_error(exc)
        if described is None:
            raise exc
        # Without the exception text: it contains the submitted values.
        logger.warning("Database refused %s %s: %s", request.method, request.url.path, described[1])
        return JSONResponse(status_code=described[0], content=error_envelope(described[1]))

    # The driver lets these through when it cannot reach the database at all.
    @app.exception_handler(ConnectionError)
    @app.exception_handler(socket.gaierror)
    async def unreachable_handler(request: Request, exc: OSError) -> JSONResponse:
        logger.error(
            "%s %s needs a service that is not reachable (%s)",
            request.method,
            request.url.path,
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=error_envelope(UNAVAILABLE)
        )

    @app.exception_handler(UnauthorizedError)
    async def unauthorized_handler(request: Request, exc: UnauthorizedError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content=error_envelope(exc.message),
            headers={"WWW-Authenticate": "Bearer"},
        )

    @app.exception_handler(ForbiddenError)
    async def forbidden_handler(request: Request, exc: ForbiddenError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN, content=error_envelope(exc.message)
        )

    @app.exception_handler(RateLimitedError)
    async def rate_limited_handler(request: Request, exc: RateLimitedError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content=error_envelope(exc.message),
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )

    @app.exception_handler(HTTPException)
    async def http_handler(request: Request, exc: HTTPException) -> JSONResponse:
        """Raised by the framework, e.g. for an unknown route."""
        return JSONResponse(
            status_code=exc.status_code,
            content=error_envelope(str(exc.detail)),
            headers=exc.headers,
        )
