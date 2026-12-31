"""Fixtures shared by the tests that need a migrated database. Those tests are
skipped when there isn't one."""

import uuid
from collections.abc import Callable, Iterator

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import OperationalError

from app.db import engine


class FakeRedis:
    def __init__(self) -> None:
        self.keys: set[str] = set()
        self.queues: dict[str, list[bytes]] = {}
        self.unacked: list[bytes] = []

    def set(self, key: str, value: str, ex: int) -> None:
        self.keys.add(key)

    def exists(self, key: str) -> int:
        return int(key in self.keys)

    def lrange(self, key: str, start: int, end: int) -> list[bytes]:
        return self.queues.get(key, [])

    def hvals(self, key: str) -> list[bytes]:
        return self.unacked


@pytest.fixture
def redis() -> FakeRedis:
    return FakeRedis()


def _has_database() -> bool:
    try:
        return inspect(engine).has_table("benchmark_jobs")
    except OperationalError:
        return False


@pytest.fixture
def add() -> Iterator[Callable[..., str]]:
    """Inserts rows that satisfy the schema and removes them afterwards."""
    if not _has_database():
        pytest.skip("needs a migrated database")
    ids = {"model": str(uuid.uuid4()), "engine": str(uuid.uuid4())}
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO models (id, name, provider, source, created_at, updated_at) "
                "VALUES (:model, :model, 'test', 'manual', now(), now())"
            ),
            ids,
        )
        conn.execute(
            text(
                "INSERT INTO inference_engines (id, name, engine_type, dtype, device, "
                "timeout_seconds, max_retries, is_active, is_demo, created_at, updated_at) VALUES "
                "(:engine, :engine, 'vllm', 'auto', 'auto', 1, 0, true, false, now(), now())"
            ),
            ids,
        )

    def insert(table: str, status: str = "running", age: int = 600, **extra: object) -> str:
        row_id = str(uuid.uuid4())
        if table == "load_tests":
            extra = {"concurrency_levels": "[1]", "num_requests": 1, **extra}
        elif table == "quantization_comparisons":
            extra = {
                "num_requests": 1,
                "quantization_methods": '["fp16", "awq"]',
                "baseline_quantization": "fp16",
                "run_quality_eval": False,
                **extra,
            }
        else:
            extra = {
                "num_requests": 1,
                "batch_size": 1,
                "concurrency": 1,
                "completed_requests": 0,
                **extra,
            }
        columns = "".join(f", {name}" for name in extra)
        values = "".join(f", :{name}" for name in extra)
        with engine.begin() as conn:
            conn.execute(
                text(
                    f"INSERT INTO {table} (id, model_id, inference_engine_id, input_tokens, "
                    "output_tokens, max_output_tokens, temperature, prompt_dataset, "
                    f"status, created_at, updated_at, started_at{columns}) VALUES (:id, :model, "
                    ":engine, 1, 1, 1, 0, 'general', :status, now(), now(), "
                    f"now() - make_interval(secs => :age){values})"
                ),
                {**ids, "id": row_id, "status": status, "age": age, **extra},
            )
        return row_id

    yield insert

    with engine.begin() as conn:
        for table in ("benchmark_jobs", "load_tests", "quantization_comparisons"):
            conn.execute(text(f"DELETE FROM {table} WHERE model_id = :model"), ids)
        conn.execute(text("DELETE FROM inference_engines WHERE id = :engine"), ids)
        conn.execute(text("DELETE FROM models WHERE id = :model"), ids)
