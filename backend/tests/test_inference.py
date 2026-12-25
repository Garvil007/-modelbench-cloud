import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from app.db.session import engine as async_engine
from app.main import app


class _MockOpenAIServer(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/models":
            body = json.dumps({"data": [{"id": "mock-model"}]}).encode()
        else:
            body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length) if length else None
        body = json.dumps(
            {
                "choices": [
                    {"message": {"content": "hello from mock backend test"}, "finish_reason": "stop"}
                ],
                "usage": {"completion_tokens": 4},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def mock_openai_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.asyncio
async def test_list_engines_returns_seeded_engines() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/engines")
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        names = [e["name"] for e in body["data"]]
        assert "tiny-gpt2-cpu" in names


@pytest.mark.asyncio
async def test_get_unknown_engine_returns_404() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(f"/api/v1/engines/{uuid.uuid4()}")
        assert response.status_code == 404
        assert response.json()["success"] is False


@pytest.mark.asyncio
async def test_generate_against_real_mock_server_end_to_end(mock_openai_server) -> None:
    """Exercises the full playground path: API -> Celery dispatch -> real
    worker -> real vLLM-compatible adapter -> real HTTP call to a mock
    server, and back. Requires a live Celery worker consuming the queue.
    """
    engine_id = uuid.uuid4()
    async with async_engine.begin() as conn:
        await conn.execute(
            text(
                """
                INSERT INTO inference_engines
                    (id, name, engine_type, endpoint_url, dtype, device,
                     timeout_seconds, max_retries, is_active, created_at, updated_at)
                VALUES
                    (:id, :name, 'vllm', :endpoint_url, 'auto', 'auto', 30, 1, true, now(), now())
                """
            ),
            {
                "id": str(engine_id),
                "name": f"test-mock-vllm-{engine_id}",
                "endpoint_url": mock_openai_server,
            },
        )

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            model_response = await client.post(
                "/api/v1/models",
                json={"name": f"test-gen-model-{uuid.uuid4()}", "provider": "test-provider"},
            )
            assert model_response.status_code == 201
            model_id = model_response.json()["data"]["id"]

            response = await client.post(
                "/api/v1/inference/generate",
                json={
                    "model_id": model_id,
                    "engine_id": str(engine_id),
                    "prompt": "hello",
                    "temperature": 0.7,
                    "max_tokens": 16,
                },
            )
            assert response.status_code == 200
            body = response.json()
            assert body["success"] is True
            assert body["data"]["text"] == "hello from mock backend test"
            assert body["data"]["tokens_generated"] == 4
            assert body["data"]["generation_time_ms"] > 0
    finally:
        async with async_engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM inference_engines WHERE id = :id"), {"id": str(engine_id)}
            )
