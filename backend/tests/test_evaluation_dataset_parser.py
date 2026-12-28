import json
from pathlib import Path

import pytest

from app.core.exceptions import InvalidInputError
from app.services import evaluation_dataset
from app.services.evaluation_dataset import parse_jsonl

SAMPLE = Path(__file__).parents[2] / "frontend" / "public" / "evaluation-sample.jsonl"


def test_parses_all_fields_and_optional_fields_default_to_none() -> None:
    parsed = parse_jsonl(
        '{"prompt": "a", "expected_output": "b", "reference_answer": "c", "metadata": {"k": 1}}\n'
        "\n"
        '{"prompt": "only"}\n'
    )

    assert len(parsed.examples) == 2
    assert parsed.examples[0].metadata == {"k": 1}
    assert parsed.examples[1].expected_output is None
    assert parsed.examples[1].reference_answer is None


def test_fingerprint_ignores_formatting_but_not_content_or_order() -> None:
    first = parse_jsonl('{"prompt": "a", "expected_output": "b"}\n{"prompt": "c"}')
    reformatted = parse_jsonl(
        '\ufeff{"expected_output":"b","prompt":"a"}\r\n\r\n{"prompt":"c","metadata":null}\r\n'
    )
    edited = parse_jsonl('{"prompt": "a", "expected_output": "B"}\n{"prompt": "c"}')
    reordered = parse_jsonl('{"prompt": "c"}\n{"prompt": "a", "expected_output": "b"}')

    assert first.sha256 == reformatted.sha256
    assert len({first.sha256, edited.sha256, reordered.sha256}) == 3


def test_unicode_line_separator_inside_a_string_does_not_split_the_line() -> None:
    parsed = parse_jsonl('{"prompt": "one\u2028two"}')
    assert parsed.examples[0].prompt == "one\u2028two"


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("{not json", "invalid JSON"),
        ("[1]", "expected a JSON object"),
        ('{"expected_output": "x"}', "'prompt' is required"),
        ('{"prompt": "  "}', "'prompt' is required"),
        ('{"prompt": "a", "expected": "x"}', "unknown field(s) expected"),
        ('{"prompt": "a", "expected_output": 5}', "'expected_output' must be a string"),
        ('{"prompt": "a", "metadata": []}', "'metadata' must be an object"),
        ('{"prompt": "a", "metadata": {"response_format": "xml"}}', "response_format"),
        ('{"prompt": "a", "metadata": {"json_schema": {"type": "nope"}}}', "JSON Schema"),
        ('{"prompt": "a", "metadata": {"x": NaN}}', "NaN"),
        (
            '{"prompt": "a", "expected_output": "Bo", "metadata": {"response_format": "json"}}',
            "must be valid JSON",
        ),
        ('{"prompt": "a\\u0000"}', "NUL"),
    ],
)
def test_invalid_line_is_rejected_with_its_line_number(line: str, message: str) -> None:
    with pytest.raises(InvalidInputError) as error:
        parse_jsonl('{"prompt": "ok"}\n' + line)

    assert error.value.message.startswith("Line 2: ")
    assert message in error.value.message


def test_empty_oversized_and_surrogate_datasets_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(InvalidInputError, match="empty"):
        parse_jsonl(" \n\n")
    with pytest.raises(InvalidInputError, match="surrogate"):
        parse_jsonl('{"prompt": "\\ud800"}')
    monkeypatch.setattr(evaluation_dataset, "MAX_EXAMPLES", 1)
    with pytest.raises(InvalidInputError, match="limit is 1"):
        parse_jsonl('{"prompt": "a"}\n{"prompt": "b"}')


def test_shipped_sample_dataset_is_valid_and_covers_every_example_kind() -> None:
    parsed = parse_jsonl(SAMPLE.read_text(encoding="utf-8"))

    assert any(e.expected_output for e in parsed.examples)
    assert any(e.reference_answer for e in parsed.examples)
    assert any("json_schema" in (e.metadata or {}) for e in parsed.examples)
    for example in parsed.examples:
        if example.expects_structure and example.expected_output:
            json.loads(example.expected_output)
