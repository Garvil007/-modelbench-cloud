import pytest

from app.engines.quantization_names import contradicts, named_methods


@pytest.mark.parametrize(
    ("name", "methods"),
    [
        ("Qwen/Qwen2.5-0.5B-Instruct", set()),
        ("Qwen/Qwen2.5-0.5B-Instruct-AWQ", {"awq"}),
        ("Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4", {"gptq", "int4"}),
        ("bartowski/Llama-3.2-1B-GGUF:Q4_K_M", {"q4_k_m"}),
        ("/models/qwen2.5-0.5b-instruct-q8_0.gguf", {"q8_0"}),
        ("qwen2.5-0.5b-instruct-fp16.gguf", {"fp16"}),
        ("model-F16", {"fp16"}),
        ("model-BF16", {"bf16"}),
        ("model.Q6_K.gguf", {"q6_k"}),
        # Only the model's own name counts, not the directory it is in.
        ("/models/awq/plain-model", set()),
        ("hawqeye-7b", set()),
    ],
)
def test_reads_the_method_from_a_name(name: str, methods: set[str]) -> None:
    assert named_methods(name) == methods


def test_only_a_name_that_says_otherwise_is_a_contradiction() -> None:
    assert contradicts("fp16", "Qwen2.5-AWQ")
    assert contradicts("fp16", "my-alias", "Qwen/Qwen2.5-AWQ")
    assert not contradicts("awq", "Qwen2.5-AWQ")
    assert not contradicts("int4", "Qwen2.5-GPTQ-Int4")
    assert not contradicts("fp16", "Qwen2.5", None)
    assert not contradicts(None, "Qwen2.5-AWQ")
