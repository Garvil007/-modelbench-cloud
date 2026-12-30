import socket
import sys
from types import SimpleNamespace

import pytest

from app import gpu_check, healthcheck
from app.core.config import WorkerSettings
from app.db import sync_database_url
from app.engines.types import EngineNotAvailableError
from app.services import reporter as reporter_module
from app.services.reporter import WorkerReporter
from app.tasks.inference import build_engine_config


def _row(**changes: object) -> dict:
    return {
        "name": "engine",
        "engine_type": "vllm",
        "endpoint_url": "http://localhost:8001/v1",
        **changes,
    }


@pytest.mark.parametrize(
    "model_path", ["someone/unreviewed-model", "/etc", "../models/x", "sshleifer/tiny-gpt2/", None]
)
def test_only_listed_models_are_loaded(model_path: str | None) -> None:
    with pytest.raises(EngineNotAvailableError, match="ALLOWED_MODEL_IDS"):
        build_engine_config(_row(engine_type="transformers", model_path=model_path))


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data",
        "http://localhost@evil.example/v1",
        "http://localhost.evil.example/v1",
        "file://localhost/etc/passwd",
        "",
    ],
)
def test_only_listed_servers_are_contacted(url: str) -> None:
    with pytest.raises(EngineNotAvailableError, match="ALLOWED_ENGINE_HOSTS"):
        build_engine_config(_row(endpoint_url=url))


def test_listed_engines_are_accepted() -> None:
    local = _row(engine_type="transformers", model_path="sshleifer/tiny-gpt2")

    assert build_engine_config(local).model_path == "sshleifer/tiny-gpt2"
    assert build_engine_config(_row()).endpoint_url == "http://localhost:8001/v1"


def test_api_key_comes_from_the_worker_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGINE_API_KEY_VLLM", "sk-real")

    assert build_engine_config(_row(api_key="env:ENGINE_API_KEY_VLLM")).api_key == "sk-real"
    with pytest.raises(EngineNotAvailableError, match="must start with"):
        build_engine_config(_row(api_key="env:DATABASE_URL"))
    with pytest.raises(EngineNotAvailableError, match="is not set"):
        build_engine_config(_row(api_key="env:ENGINE_API_KEY_MISSING"))


def test_heartbeat_survives_a_database_outage(monkeypatch: pytest.MonkeyPatch) -> None:
    writes: list[tuple] = []
    redis = SimpleNamespace(set=lambda key, value, ex: writes.append((key, ex)))

    def broken_database() -> None:
        raise ConnectionError("database is down")

    monkeypatch.setattr(reporter_module, "sample_resources", broken_database)

    settings = WorkerSettings(_env_file=None, worker_queue="gpu")
    WorkerReporter(settings, redis, broken_database).report_once()

    assert writes == [("modelbench:worker:gpu", 30)]


def test_healthcheck_asks_only_this_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[list[str]] = []

    def ping(destination: list[str], timeout: float) -> list:
        asked.append(destination)
        return []

    monkeypatch.setattr(healthcheck.celery_app.control, "ping", ping)

    assert healthcheck.check_worker_alive() is False
    assert asked == [[f"celery@{socket.gethostname()}"]]


def test_gpu_worker_needs_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    def torch_with(available: bool) -> SimpleNamespace:
        return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available))

    monkeypatch.setitem(sys.modules, "torch", torch_with(False))
    assert "NVIDIA Container Toolkit" in (gpu_check.gpu_problem() or "")
    monkeypatch.setitem(sys.modules, "torch", torch_with(True))
    assert gpu_check.gpu_problem() is None


@pytest.mark.parametrize(
    "url",
    ["postgres://u:p@h/db?sslmode=require", "postgresql+asyncpg://u:p@h/db?ssl=require"],
)
def test_managed_database_urls_are_accepted(url: str) -> None:
    parsed = sync_database_url(url)

    assert parsed.drivername == "postgresql+psycopg2"
    assert dict(parsed.query) == {"sslmode": "require"}
