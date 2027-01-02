"""What may be started, and what a run remembers. That the server really runs it
is checked by the worker (workers/tests/test_speculative.py)."""

import shlex
import uuid
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select

from app.db.session import AsyncSessionLocal
from app.main import app
from app.models.enums import CompatibilityStatus, EngineType, SpeculativeMethod
from app.models.tables import BenchmarkConfiguration, GpuDevice, InferenceEngine, ModelEntry
from app.services import dispatch
from app.services.speculative_support import ENGINE_SUPPORT, assess, parse_version

SUPPORTED, UNVERIFIED, UNSUPPORTED = (
    CompatibilityStatus.SUPPORTED,
    CompatibilityStatus.UNVERIFIED,
    CompatibilityStatus.UNSUPPORTED,
)
LLAMA = "LlamaForCausalLM"
WORKLOAD = {"input_tokens": 8, "output_tokens": 8}
URL = "/api/v1/speculative-decoding"


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    tasks: list[str] = []
    monkeypatch.setattr(
        dispatch.celery_client, "send_task", lambda name, **options: tasks.append(name)
    )
    return tasks


class Target(SimpleNamespace):
    name: str
    ids: dict[str, str]

    def speculative(self, **change: object) -> dict:
        return {
            "enabled": True,
            "method": "eagle3",
            "draft_model": "org/draft",
            "num_speculative_tokens": 3,
        } | change

    def job(self, **change: object) -> dict:
        return {**self.ids, **WORKLOAD, "speculative_decoding": self.speculative(**change)}


async def make_target(
    engine_type: EngineType = EngineType.VLLM,
    architecture: str | None = LLAMA,
    version: str | None = None,
) -> Target:
    name = f"org/target-{uuid.uuid4()}"
    async with AsyncSessionLocal() as db:
        model = ModelEntry(name=name, provider="test", hf_model_id=name, architecture=architecture)
        engine = InferenceEngine(
            name=f"speculative-{uuid.uuid4()}",
            engine_type=engine_type,
            model_path=name,
            version=version,
        )
        db.add_all([model, engine])
        await db.commit()
        return Target(
            name=name, ids={"model_id": str(model.id), "inference_engine_id": str(engine.id)}
        )


async def _count_configurations() -> int:
    async with AsyncSessionLocal() as db:
        return (await db.scalar(select(func.count(BenchmarkConfiguration.id)))) or 0


@pytest.mark.parametrize("engine_type", [EngineType.VLLM, EngineType.SGLANG])
async def test_a_valid_configuration_is_saved_with_the_run(
    client: AsyncClient, sent: list[str], engine_type: EngineType
) -> None:
    target = await make_target(engine_type)
    response = await client.post("/api/v1/benchmarks", json=target.job(draft_revision="main"))

    assert response.status_code == 201, response.text
    created = response.json()["data"]
    assert sent == ["benchmarks.run"]
    saved = created["speculative_decoding"]
    assert saved["method"] == "eagle3"
    assert saved["target_model"] == target.name
    assert (saved["draft_model"], saved["draft_revision"]) == ("org/draft", "main")
    assert saved["compatibility"] == "supported"
    # Every way to read the run shows it.
    path = f"/api/v1/benchmarks/{created['id']}"
    assert (await client.get(path)).json()["data"]["speculative_decoding"] == saved
    detail = (await client.get(f"{path}/results")).json()["data"]
    assert detail["job"]["speculative_decoding"] == saved
    listed = (await client.get("/api/v1/benchmarks")).json()["data"]
    assert next(j for j in listed if j["id"] == created["id"])["speculative_decoding"] == saved
    cancelled = await client.post(f"{path}/cancel")
    assert cancelled.json()["data"]["speculative_decoding"] == saved


@pytest.mark.parametrize("settings", [None, {"enabled": False}, {}])
async def test_a_standard_run_is_stored_as_before(
    client: AsyncClient, sent: list[str], settings: dict | None
) -> None:
    target, before = await make_target(), await _count_configurations()
    job = {**target.ids, **WORKLOAD, "speculative_decoding": settings}
    response = await client.post("/api/v1/benchmarks", json=job)

    created = response.json()["data"]
    assert response.status_code == 201
    assert created["configuration_id"] is None
    assert created["speculative_decoding"] is None
    assert await _count_configurations() == before
    assert sent == ["benchmarks.run"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"draft_model": None}, "EAGLE-3 needs a draft model"),
        ({"method": None}, "Choose a speculative method"),
        ({"num_speculative_tokens": None}, "number of speculative tokens"),
        ({"num_speculative_tokens": 0}, "greater than or equal to 1"),
        ({"num_speculative_tokens": -3}, "greater than or equal to 1"),
        ({"num_speculative_tokens": 65}, "less than or equal to 64"),
        ({"num_speculative_tokens": 2.5}, "valid integer"),
        ({"draft_model": "   "}, "at least 1 character"),
        ({"method": "lookahead"}, "eagle3"),
        ({"target_model": "org/other"}, "not org/other"),
        ({"engine_options": {"eagle_topk": 2}}, "has no option 'eagle_topk'"),
        ({"draft_model": "a\x00b"}, "should match pattern"),
        ({"draft_model": "org/x\nrm -rf"}, "should match pattern"),
        ({"num_speculative_tokens": True}, "valid integer"),
        ({"engine_options": {"eagle_topk": True}}, "valid integer"),
        ({"surprise": 1}, "Extra inputs are not permitted"),
    ],
)
async def test_an_invalid_configuration_starts_nothing(
    client: AsyncClient, sent: list[str], change: dict, message: str
) -> None:
    target, before = await make_target(), await _count_configurations()
    response = await client.post("/api/v1/benchmarks", json=target.job(**change))
    assert response.status_code == 422
    assert message in response.json()["error"]
    assert sent == []
    assert await _count_configurations() == before


@pytest.mark.parametrize(
    "saved",
    [
        {"enabled": True, "method": "retired", "num_speculative_tokens": 500},
        {"enabled": True, "draft_model": "a\nb", "surprise": 1},
        {},
    ],
)
async def test_an_old_run_that_breaks_newer_rules_stays_readable(
    client: AsyncClient, sent: list[str], saved: dict
) -> None:
    created = (await client.post("/api/v1/benchmarks", json=(await make_target()).job())).json()
    async with AsyncSessionLocal() as db:
        row = await db.get(BenchmarkConfiguration, created["data"]["configuration_id"])
        assert row is not None
        row.extra_params = {"speculative_decoding": saved}
        await db.commit()
    assert (await client.get("/api/v1/benchmarks")).status_code == 200
    path = f"/api/v1/benchmarks/{created['data']['id']}"
    assert (await client.get(path)).json()["data"]["speculative_decoding"] is not None


async def test_the_draft_has_to_be_another_model(client: AsyncClient, sent: list[str]) -> None:
    target = await make_target()
    response = await client.post("/api/v1/benchmarks", json=target.job(draft_model=target.name))
    assert response.status_code == 422 and "differ from the target" in response.json()["error"]


@pytest.mark.parametrize("engine_type", [EngineType.TRANSFORMERS, EngineType.LLAMACPP])
async def test_an_engine_without_support_is_refused(
    client: AsyncClient, sent: list[str], engine_type: EngineType
) -> None:
    target = await make_target(engine_type)
    response = await client.post("/api/v1/benchmarks", json=target.job())
    assert response.status_code == 422
    assert "ModelBench's" in response.json()["error"]
    assert sent == []


async def test_an_architecture_the_engine_has_no_code_for_is_refused(
    client: AsyncClient, sent: list[str]
) -> None:
    target = await make_target(architecture="GPT2LMHeadModel")
    response = await client.post("/api/v1/benchmarks", json=target.job())
    assert response.status_code == 422
    assert "no EAGLE-3 support for GPT2LMHeadModel" in response.json()["error"]
    assert sent == []


async def test_the_settings_of_another_run_cannot_skip_the_checks(
    client: AsyncClient, sent: list[str]
) -> None:
    first = await client.post("/api/v1/benchmarks", json=(await make_target()).job())
    configuration_id = first.json()["data"]["configuration_id"]
    other = await make_target(EngineType.TRANSFORMERS)
    job = {**other.ids, **WORKLOAD, "configuration_id": configuration_id}
    response = await client.post("/api/v1/benchmarks", json=job)
    assert response.status_code == 422
    both = (await make_target()).job() | {"configuration_id": configuration_id}
    response = await client.post("/api/v1/benchmarks", json=both)
    assert response.status_code == 422 and "not both" in response.json()["error"]
    assert sent == ["benchmarks.run"]


async def test_a_chosen_gpu_has_to_meet_the_stated_requirement(client: AsyncClient) -> None:
    target = await make_target()
    async with AsyncSessionLocal() as db:
        gpu = GpuDevice(name=f"small-{uuid.uuid4()}", vendor="test", memory_gb=4)
        db.add(gpu)
        await db.commit()
    settings = target.speculative(hardware_requirements={"min_gpu_memory_gb": 16})
    request = {**target.ids, "speculative_decoding": settings}

    checked = await client.post(f"{URL}/validate", json=request | {"gpu_device_id": str(gpu.id)})
    data = checked.json()["data"]
    assert data["is_valid"] is False
    assert data["issues"][0]["field"] == "hardware_requirements"

    data = (await client.post(f"{URL}/validate", json=request)).json()["data"]
    assert data["is_valid"] is True
    assert any("was not checked" in note for note in data["notes"])


async def test_validation_lists_every_problem_and_starts_nothing(
    client: AsyncClient, sent: list[str]
) -> None:
    target = await make_target()
    request = {**target.ids, "speculative_decoding": {"enabled": True}}
    data = (await client.post(f"{URL}/validate", json=request)).json()["data"]
    assert [issue["field"] for issue in data["issues"]] == [
        "method",
        "draft_model",
        "num_speculative_tokens",
    ]
    assert data["launch_command"] is None
    assert sent == []


async def test_the_launch_command_quotes_what_the_user_typed(client: AsyncClient) -> None:
    draft = "org/draft'; rm -rf / #"
    for engine_type, flag in (
        (EngineType.VLLM, "--speculative-config"),
        (EngineType.SGLANG, "--speculative-draft-model-path"),
    ):
        target = await make_target(engine_type)
        request = {**target.ids, "speculative_decoding": target.speculative(draft_model=draft)}
        data = (await client.post(f"{URL}/validate", json=request)).json()["data"]
        words = shlex.split(data["launch_command"])
        assert draft in words[words.index(flag) + 1]


async def test_sglang_counts_the_token_of_the_target_model_too(client: AsyncClient) -> None:
    target = await make_target(EngineType.SGLANG)
    request = {**target.ids, "speculative_decoding": target.speculative()}
    data = (await client.post(f"{URL}/validate", json=request)).json()["data"]
    assert "--speculative-num-steps 3" in data["launch_command"]
    assert data["launch_command"].endswith("--speculative-num-draft-tokens 4")

    wrong = target.speculative(engine_options={"num_steps": 5})
    data = (
        await client.post(f"{URL}/validate", json=request | {"speculative_decoding": wrong})
    ).json()["data"]
    assert data["is_valid"] is False and "propose 5 tokens, not 3" in data["issues"][0]["message"]


@pytest.mark.parametrize(
    ("tokens", "options", "problem"),
    [
        (6, {"num_steps": 2, "eagle_topk": 2}, None),
        (7, {"num_steps": 2, "eagle_topk": 2}, "at most 6 tokens, not 7"),
        (4, {"eagle_topk": 65}, "must be from 1 to 64"),
        (4, {"num_steps": 0}, "must be from 1 to 64"),
        (4, {"eagle_topk": 1}, None),
    ],
)
async def test_sglang_trees_have_a_largest_size(
    client: AsyncClient, tokens: int, options: dict, problem: str | None
) -> None:
    target = await make_target(EngineType.SGLANG)
    settings = target.speculative(num_speculative_tokens=tokens, engine_options=options)
    request = {**target.ids, "speculative_decoding": settings}
    data = (await client.post(f"{URL}/validate", json=request)).json()["data"]
    assert data["is_valid"] is (problem is None)
    assert problem is None or problem in data["issues"][0]["message"]


@pytest.mark.parametrize(
    ("engine_type", "method", "architecture", "version", "expected"),
    [
        (EngineType.VLLM, "eagle3", LLAMA, None, SUPPORTED),
        (EngineType.VLLM, "eagle3", LLAMA, "0.20.0", SUPPORTED),
        (EngineType.VLLM, "eagle3", LLAMA, "0.99.0", UNVERIFIED),
        (EngineType.VLLM, "eagle3", LLAMA, "0.9.0", UNVERIFIED),
        (EngineType.VLLM, "eagle3", None, None, UNVERIFIED),
        (EngineType.VLLM, "eagle3", "MistralForCausalLM", "0.10.2", UNSUPPORTED),
        (EngineType.VLLM, "eagle3", "MistralForCausalLM", "0.36.0+cpu", SUPPORTED),
        (EngineType.VLLM, "eagle3", "MistralForCausalLM", None, UNVERIFIED),
        (EngineType.VLLM, "eagle", "Qwen2ForCausalLM", None, UNVERIFIED),
        (EngineType.VLLM, "medusa", LLAMA, "0.10.2", SUPPORTED),
        (EngineType.VLLM, "medusa", LLAMA, "0.36.0", UNSUPPORTED),
        (EngineType.VLLM, "medusa", LLAMA, None, UNVERIFIED),
        (EngineType.VLLM, "draft_model", LLAMA, "0.10.2", UNSUPPORTED),
        (EngineType.VLLM, "draft_model", LLAMA, "0.36.0", SUPPORTED),
        (EngineType.SGLANG, "medusa", LLAMA, None, UNSUPPORTED),
        (EngineType.SGLANG, "draft_model", LLAMA, None, SUPPORTED),
        (EngineType.SGLANG, "eagle3", "GPT2LMHeadModel", None, UNSUPPORTED),
        (EngineType.SGLANG, "eagle3", "GPT2LMHeadModel", "9.0", UNVERIFIED),
    ],
)
def test_support_depends_on_version_method_and_architecture(
    engine_type, method, architecture, version, expected
) -> None:
    result = assess(engine_type, SpeculativeMethod(method), architecture, version)
    assert result.status == expected
    assert result.reasons or expected == SUPPORTED, "anything else needs a reason"


def test_every_release_says_something_about_every_method() -> None:
    assert set(ENGINE_SUPPORT) == set(EngineType)
    for support in ENGINE_SUPPORT.values():
        versions = [release.version for release in support.releases]
        assert versions == sorted(versions)
        for release in support.releases:
            assert set(release.methods) == set(SpeculativeMethod)


@pytest.mark.parametrize("text", [None, "", "nightly", "1"])
def test_an_unreadable_version_is_unknown(text: str | None) -> None:
    assert parse_version(text) is None


async def test_capabilities_do_not_promise_more_than_was_checked(client: AsyncClient) -> None:
    async def methods(**query: str) -> dict[str, str]:
        data = (await client.get(f"{URL}/capabilities", params=query)).json()["data"]
        return {"supported": data["is_supported"]} | {
            method["method"]: method["status"] for method in data["methods"]
        }

    assert await methods(engine_type="vllm", architecture=LLAMA) == {
        "supported": True,
        "eagle3": "supported",
        "eagle": "supported",
        "medusa": "unverified",
        "draft_model": "unverified",
    }
    assert set((await methods(engine_type="llamacpp")).values()) == {False, "unsupported"}


@pytest.mark.parametrize(("version", "saved"), [("0.36.0", "0.36.0"), ("<b>", None), (None, None)])
async def test_detection_remembers_the_version_of_the_server(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, version: str | None, saved: str | None
) -> None:
    target = await make_target()
    answer = {"is_active": True, "source": "/metrics", "engine_version": version}
    monkeypatch.setattr(
        dispatch.celery_client,
        "send_task",
        lambda name, **options: SimpleNamespace(get=lambda timeout: answer),
    )
    engine_id = target.ids["inference_engine_id"]
    response = await client.post(f"{URL}/engines/{engine_id}/detect")
    assert response.status_code == 200
    assert response.json()["data"]["is_active"] is True
    assert response.json()["data"]["method"] is None
    engine = (await client.get(f"/api/v1/engines/{engine_id}")).json()["data"]
    assert engine["version"] == saved


@pytest.mark.real_auth
async def test_signing_in_is_required(client: AsyncClient) -> None:
    for method, path in (
        ("GET", "capabilities?engine_type=vllm"),
        ("POST", "validate"),
        ("POST", f"engines/{uuid.uuid4()}/detect"),
    ):
        assert (await client.request(method, f"{URL}/{path}")).status_code == 401
