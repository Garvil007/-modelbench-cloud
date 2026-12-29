import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete

from app import cli
from app.core.config import get_settings
from app.core.security import ALGORITHM, AUDIENCE, ISSUER, hash_password, password_version
from app.crud import users
from app.db.session import AsyncSessionLocal
from app.main import app
from app.models import User, UserRole

pytestmark = pytest.mark.real_auth

BACKEND_DIR = Path(__file__).resolve().parent.parent
PASSWORD = "correct horse battery"
PUBLIC_PATHS = {"/api/v1/health", "/api/v1/auth/login"}


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    # A fresh address per test keeps one test's sign-ins out of another's limit.
    transport = ASGITransport(app=app, client=(f"test-{uuid.uuid4()}", 1))
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


@pytest.fixture
async def member() -> AsyncIterator[User]:
    email = f"pytest-{uuid.uuid4()}@example.com"
    async with AsyncSessionLocal() as db:
        user = await users.create_user(db, email, hash_password(PASSWORD), UserRole.MEMBER)
    yield user
    async with AsyncSessionLocal() as db:
        await db.execute(delete(User).where(User.id == user.id))
        await db.commit()


async def _sign_in(client: AsyncClient, email: str) -> dict[str, str]:
    response = await client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['data']['access_token']}"}


async def test_every_other_route_refuses_anonymous_requests(client: AsyncClient) -> None:
    checked = 0
    for path, operations in app.openapi()["paths"].items():
        if path in PUBLIC_PATHS:
            continue
        for method in operations:
            url = path.replace("{hf_model_id}", "owner/name")
            while "{" in url:
                url = url[: url.index("{")] + str(uuid.uuid4()) + url[url.index("}") + 1 :]
            response = await client.request(method, url)
            assert response.status_code == 401, f"{method} {path}: {response.status_code}"
            checked += 1
    assert checked > 30


async def test_sign_in_gives_access_and_hides_the_password_hash(
    client: AsyncClient, member: User
) -> None:
    headers = await _sign_in(client, member.email.upper())

    me = await client.get("/api/v1/auth/me", headers=headers)

    assert me.status_code == 200
    assert me.json()["data"] == {
        "id": str(member.id),
        "email": member.email,
        "full_name": None,
        "role": "member",
    }
    assert (await client.get("/api/v1/models", headers=headers)).status_code == 200


async def test_wrong_password_and_unknown_account_look_the_same(
    client: AsyncClient, member: User
) -> None:
    wrong = await client.post(
        "/api/v1/auth/login", json={"email": member.email, "password": "wrong"}
    )
    unknown = await client.post(
        "/api/v1/auth/login", json={"email": f"{uuid.uuid4()}@example.com", "password": "wrong"}
    )

    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


async def test_validation_error_does_not_echo_the_password(client: AsyncClient) -> None:
    response = await client.post("/api/v1/auth/login", json={"password": "s3cret" * 100})

    assert response.status_code == 422
    assert "email" in response.json()["error"]
    assert "s3cret" not in response.text


async def test_disabling_an_account_ends_its_session(client: AsyncClient, member: User) -> None:
    headers = await _sign_in(client, member.email)
    async with AsyncSessionLocal() as db:
        await users.update_user(db, member.email, is_active=False)

    assert (await client.get("/api/v1/auth/me", headers=headers)).status_code == 401
    again = await client.post(
        "/api/v1/auth/login", json={"email": member.email, "password": PASSWORD}
    )
    assert again.status_code == 401


async def test_changing_a_password_ends_existing_sessions(
    client: AsyncClient, member: User
) -> None:
    headers = await _sign_in(client, member.email)
    async with AsyncSessionLocal() as db:
        await users.update_user(db, member.email, hashed_password=hash_password("another one"))

    assert (await client.get("/api/v1/auth/me", headers=headers)).status_code == 401


@pytest.mark.parametrize(
    "change",
    [
        {"exp": datetime(2020, 1, 1, tzinfo=UTC)},
        {"aud": "someone-else"},
        {"iss": "someone-else"},
        {"sub": "not-a-uuid"},
        {"ver": "old"},
        {"key": "x" * 40},
        {"alg": "none"},
    ],
    ids=lambda change: next(iter(change)),
)
async def test_forged_and_expired_tokens_are_refused(
    client: AsyncClient, member: User, change: dict
) -> None:
    def token(**overrides: object) -> str:
        key = overrides.pop("key", get_settings().jwt_secret.get_secret_value())
        algorithm = overrides.pop("alg", ALGORITHM)
        claims = {
            "sub": str(member.id),
            "ver": password_version(member.hashed_password),
            "iss": ISSUER,
            "aud": AUDIENCE,
            "exp": datetime.now(UTC) + timedelta(minutes=5),
            **overrides,
        }
        return jwt.encode(claims, None if algorithm == "none" else key, algorithm=algorithm)

    good = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token()}"})
    bad = await client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {token(**change)}"}
    )

    assert good.status_code == 200
    assert bad.status_code == 401


async def test_only_an_admin_may_delete_a_dataset(client: AsyncClient, member: User) -> None:
    path = f"/api/v1/evaluation-datasets/{uuid.uuid4()}"
    headers = await _sign_in(client, member.email)

    assert (await client.delete(path, headers=headers)).status_code == 403

    async with AsyncSessionLocal() as db:
        await users.update_user(db, member.email, role=UserRole.ADMIN)
    assert (await client.delete(path, headers=headers)).status_code == 404


def _cli(*arguments: str, password: str = PASSWORD) -> subprocess.CompletedProcess[str]:
    # A separate process: the command runs its own event loop.
    return subprocess.run(
        [sys.executable, "-m", "app.cli", *arguments],
        cwd=BACKEND_DIR,
        env={**os.environ, cli.PASSWORD_VARIABLE: password},
        capture_output=True,
        text=True,
        timeout=60,
    )


async def test_cli_creates_a_user_who_can_sign_in(client: AsyncClient) -> None:
    email = f"pytest-{uuid.uuid4()}@example.com"
    try:
        created = _cli("create-user", "--email", email, "--role", "admin")
        duplicate = _cli("create-user", "--email", email)

        assert created.returncode == 0, created.stderr
        assert PASSWORD not in created.stdout + created.stderr
        assert duplicate.returncode == 1
        await _sign_in(client, email)
    finally:
        async with AsyncSessionLocal() as db:
            await db.execute(delete(User).where(User.email == email))
            await db.commit()


def test_cli_refuses_a_short_password() -> None:
    result = _cli("create-user", "--email", "short@example.com", password="short")

    assert result.returncode == 1
    assert "at least 12" in result.stderr
