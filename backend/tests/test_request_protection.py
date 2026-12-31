import uuid
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.api.v1 import health as health_api
from app.core import rate_limit
from app.core.config import DEVELOPMENT_JWT_SECRET, Settings, get_settings
from app.core.exceptions import RateLimitedError, UpstreamServiceError
from app.core.security import create_access_token
from app.main import app, create_app

ORIGIN = get_settings().cors_origins[0]
PRODUCTION = {
    "environment": "production",
    "debug": False,
    "jwt_secret": "r" * 48,
    "cors_origins": ["https://app.example.com"],
}


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


async def test_cors_allows_only_the_configured_origin(client: AsyncClient) -> None:
    async def preflight(origin: str) -> str | None:
        response = await client.options(
            "/api/v1/models",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        return response.headers.get("access-control-allow-origin")

    assert await preflight(ORIGIN) == ORIGIN
    assert await preflight("https://evil.example") is None


async def test_oversized_body_is_refused_with_cors_headers(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/models", content=b"x" * (1024 * 1024 + 1), headers={"Origin": ORIGIN}
    )

    assert response.status_code == 413
    assert response.json()["success"] is False
    assert response.headers["access-control-allow-origin"] == ORIGIN


async def test_oversized_body_without_a_length_is_refused(client: AsyncClient) -> None:
    async def chunks() -> AsyncIterator[bytes]:
        for _ in range(20):
            yield b"x" * 100_000

    response = await client.post("/api/v1/models", content=chunks())

    assert "content-length" not in response.request.headers
    assert response.status_code == 413


async def test_dataset_upload_has_its_own_larger_limit(client: AsyncClient) -> None:
    body = b"x" * (2 * 1024 * 1024)
    token, _ = create_access_token(uuid.uuid4(), "x")

    async def upload(**headers: str) -> int:
        url = "/api/v1/evaluation-datasets"
        return (await client.post(url, content=body, headers=headers)).status_code

    assert await upload(authorization=f"Bearer {token}") == 422
    assert await upload() == 401


async def test_unexpected_error_is_an_envelope_the_browser_can_read(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail() -> bool:
        raise RuntimeError("postgresql://user:hunter2@internal")

    monkeypatch.setattr(health_api, "check_db_connection", fail)

    response = await client.get("/api/v1/health", headers={"Origin": ORIGIN})

    assert response.status_code == 500
    assert response.json()["error"] == "Internal server error"
    assert response.headers["access-control-allow-origin"] == ORIGIN
    assert response.headers["x-content-type-options"] == "nosniff"


async def test_unknown_route_uses_the_envelope(client: AsyncClient) -> None:
    response = await client.get("/api/v1/nope")

    assert response.status_code == 404
    assert response.json() == {"success": False, "data": None, "error": "Not Found"}


async def test_rate_limit_counts_per_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rate_limit.time, "time", lambda: 1_000_000_010)
    scope = f"test-{uuid.uuid4()}"
    for _ in range(3):
        await rate_limit.enforce_rate_limit(scope, "first", 3)

    with pytest.raises(RateLimitedError) as caught:
        await rate_limit.enforce_rate_limit(scope, "first", 3)
    await rate_limit.enforce_rate_limit(scope, "second", 3)

    assert 0 < caught.value.retry_after_seconds <= 60


@pytest.mark.real_auth
async def test_repeated_sign_in_attempts_are_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    # A fixed clock, so the attempts cannot straddle two windows.
    monkeypatch.setattr(rate_limit.time, "time", lambda: 1_000_000_010)
    limit = get_settings().rate_limit_login_per_minute
    transport = ASGITransport(app=app, client=(f"test-{uuid.uuid4()}", 1))
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        responses = [
            await http.post(
                "/api/v1/auth/login",
                json={"email": f"{uuid.uuid4()}@example.com", "password": "guess"},
            )
            for _ in range(limit + 1)
        ]

    assert [r.status_code for r in responses] == [401] * limit + [429]
    assert int(responses[-1].headers["retry-after"]) > 0


async def test_without_redis_sign_in_closes_and_reads_stay_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(**_: object) -> None:
        raise RedisConnectionError("down")

    monkeypatch.setattr(rate_limit.redis_client, "pipeline", broken)

    await rate_limit.enforce_rate_limit("api", "me", 1)
    with pytest.raises(UpstreamServiceError):
        await rate_limit.enforce_rate_limit("login", "me", 1, fail_closed=True)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"jwt_secret": DEVELOPMENT_JWT_SECRET}, "JWT_SECRET"),
        ({"jwt_secret": "short"}, "JWT_SECRET"),
        ({"debug": True}, "DEBUG"),
        ({"cors_origins": ["*"]}, "CORS_ORIGINS"),
        ({"cors_origins": ["http://app.example.com"]}, "CORS_ORIGINS"),
        ({"cors_origins": ["https://app.example.com/"]}, "CORS_ORIGINS"),
        ({"cors_origins": ["https://localhost"]}, "CORS_ORIGINS"),
        ({"cors_origins": []}, "CORS_ORIGINS"),
    ],
)
def test_unsafe_production_settings_do_not_start(change: dict, problem: str) -> None:
    secrets = {"redis_url": "rediss://default:hunter2@redis:6379/0"}

    with pytest.raises(ValueError, match=problem) as caught:
        Settings(_env_file=None, **{**PRODUCTION, **secrets, **change})

    assert "hunter2" not in str(caught.value)


def test_production_hides_the_api_docs() -> None:
    production = create_app(Settings(_env_file=None, **PRODUCTION))

    assert production.openapi_url is None
    assert production.docs_url is None


@pytest.mark.parametrize("model_id", ["../../whoami-v2", "a/../b", "a/b/c", "a/b?x=1", "a%2fb"])
async def test_model_id_cannot_reach_another_hub_endpoint(
    client: AsyncClient, model_id: str
) -> None:
    response = await client.post("/api/v1/models/from-huggingface", json={"hf_model_id": model_id})

    assert response.status_code == 422
