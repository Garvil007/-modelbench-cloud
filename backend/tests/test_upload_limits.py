"""Uploads against a real server over a real socket. In-process test clients
hand over the whole body at once, so they cannot show what a client sees when
the server answers before the upload is complete."""

import asyncio
import json
import socket
import threading
import time
import uuid
from collections.abc import Iterator

import httpx
import pytest
import uvicorn

from app.core.config import get_settings
from app.core.security import create_access_token
from app.main import app

SETTINGS = get_settings()
LIMIT = SETTINGS.max_dataset_request_bytes
DATASETS = "/api/v1/evaluation-datasets"
MB = 1024 * 1024


@pytest.fixture(scope="module")
def server() -> Iterator[tuple[str, int]]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off")
    instance = uvicorn.Server(config)

    def run() -> None:
        loop = asyncio.SelectorEventLoop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(instance.serve())
        loop.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while not instance.started:
        time.sleep(0.02)
    yield "127.0.0.1", port
    instance.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def authorization() -> str:
    """Correctly signed, which is all that is checked before a body is read."""
    return f"Bearer {create_access_token(uuid.uuid4(), 'x')[0]}"


def _post(
    server: tuple[str, int], size: int, *, authorization: str | None = None, path: str = DATASETS
) -> tuple[int, dict]:
    """Sends the whole body before reading, as many HTTP clients do."""
    with socket.create_connection(server, timeout=30) as conn:
        head = f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        if authorization:
            head += f"Authorization: {authorization}\r\n"
        conn.sendall(f"{head}Content-Length: {size}\r\n\r\n".encode())
        chunk = b"x" * 65536
        for start in range(0, size, len(chunk)):
            conn.sendall(chunk[: size - start])
        raw = b""
        while b"\r\n\r\n" not in raw or not raw.rstrip().endswith(b"}"):
            received = conn.recv(65536)
            if not received:
                break
            raw += received
    headers, _, body = raw.partition(b"\r\n\r\n")
    return int(headers.split()[1]), json.loads(body)


@pytest.mark.parametrize("size", [LIMIT + 1, LIMIT + 5 * MB, 3 * LIMIT])
def test_an_oversized_upload_gets_an_answer_not_a_broken_connection(
    server: tuple[str, int], authorization: str, size: int
) -> None:
    status, body = _post(server, size, authorization=authorization)

    assert status == 413
    assert body["success"] is False
    assert "16 MB" in body["error"]


@pytest.mark.parametrize("size", [LIMIT - 1, LIMIT])
def test_an_upload_up_to_the_limit_is_read(
    server: tuple[str, int], authorization: str, size: int
) -> None:
    status, _ = _post(server, size, authorization=authorization)

    # Not JSON, so it is refused for its content and not for its size.
    assert status == 422


def test_a_large_upload_without_signing_in_is_not_read(server: tuple[str, int]) -> None:
    status, body = _post(server, 4 * MB)

    assert status == 401
    assert body["error"] == "Sign in to continue"


def test_a_forged_token_does_not_raise_the_limit(server: tuple[str, int]) -> None:
    assert _post(server, 4 * MB, authorization="Bearer a.b.c")[0] == 401


def test_other_endpoints_answer_too(server: tuple[str, int], authorization: str) -> None:
    status, body = _post(server, 8 * MB, authorization=authorization, path="/api/v1/models")

    assert status == 413
    assert "1 MB" in body["error"]


def test_an_endless_upload_is_cut_off(server: tuple[str, int], authorization: str) -> None:
    """Without a length the server cannot know the size in advance."""

    def forever() -> Iterator[bytes]:
        while True:
            yield b"x" * MB

    sent = 0

    def counted() -> Iterator[bytes]:
        nonlocal sent
        for chunk in forever():
            sent += len(chunk)
            yield chunk

    url = f"http://{server[0]}:{server[1]}{DATASETS}"
    with httpx.Client(timeout=30) as http:
        try:
            response = http.post(url, content=counted(), headers={"Authorization": authorization})
            assert response.status_code == 413
        except httpx.TransportError:
            pass
    assert sent < 10 * LIMIT


async def test_oversized_uploads_at_the_same_time_all_get_an_answer(
    server: tuple[str, int], authorization: str
) -> None:
    results = await asyncio.gather(
        *(
            asyncio.to_thread(_post, server, LIMIT + 1, authorization=authorization)
            for _ in range(6)
        )
    )

    assert [status for status, _ in results] == [413] * 6
