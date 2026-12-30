"""Parses and validates evaluation datasets in JSONL form."""

import hashlib
import json
from dataclasses import dataclass

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from app.core.exceptions import InvalidInputError

MAX_EXAMPLES = 2_000
MAX_TEXT_CHARS = 32_000
# Deeper data parses here but cannot be written back out as a response.
MAX_METADATA_DEPTH = 50
TEXT_FIELDS = ("prompt", "expected_output", "reference_answer")
ALLOWED_FIELDS = {*TEXT_FIELDS, "metadata"}


@dataclass(frozen=True)
class ParsedExample:
    prompt: str
    expected_output: str | None
    reference_answer: str | None
    metadata: dict | None

    @property
    def expects_structure(self) -> bool:
        metadata = self.metadata or {}
        return metadata.get("response_format") == "json" or "json_schema" in metadata


@dataclass(frozen=True)
class ParsedDataset:
    examples: list[ParsedExample]
    sha256: str


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


def _is_deeper_than(value: object, limit: int) -> bool:
    """Walks level by level instead of recursing, so depth cannot exhaust the stack."""
    level = [value]
    for _ in range(limit + 1):
        level = [
            child
            for item in level
            if isinstance(item, dict | list)
            for child in (item.values() if isinstance(item, dict) else item)
        ]
        if not level:
            return False
    return True


def _validate_metadata(metadata: object) -> str | None:
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        return "'metadata' must be an object"
    if _is_deeper_than(metadata, MAX_METADATA_DEPTH):
        return f"'metadata' is nested more than {MAX_METADATA_DEPTH} levels deep"
    if metadata.get("response_format") not in (None, "json", "text"):
        return "'metadata.response_format' must be 'json' or 'text'"
    if "json_schema" in metadata:
        if metadata.get("response_format") == "text":
            return "'metadata.json_schema' conflicts with response_format 'text'"
        try:
            Draft202012Validator.check_schema(metadata["json_schema"])
        except SchemaError as exc:
            return f"'metadata.json_schema' is not a valid JSON Schema: {exc.message[:200]}"
    return None


def _validate_text(record: dict) -> str | None:
    prompt = record.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return "'prompt' is required and must be a non-empty string"
    for name in TEXT_FIELDS:
        value = record.get(name)
        if value is None:
            continue
        if not isinstance(value, str):
            return f"'{name}' must be a string"
        if len(value) > MAX_TEXT_CHARS:
            return f"'{name}' exceeds {MAX_TEXT_CHARS} characters"
    return None


def _validate_expected_json(example: ParsedExample) -> str | None:
    """Such an example would fail exact match whatever the model answered."""
    if not example.expects_structure or example.expected_output is None:
        return None
    try:
        json.loads(example.expected_output, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return "'expected_output' must be valid JSON when the example expects JSON"
    return None


def _parse_line(line: str, number: int) -> ParsedExample:
    def fail(reason: str) -> InvalidInputError:
        return InvalidInputError(f"Line {number}: {reason}")

    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise fail(f"invalid JSON ({exc})") from exc
    if not isinstance(record, dict):
        raise fail("expected a JSON object")

    # Rejecting unknown fields catches typos such as "expected" that would
    # otherwise silently turn a metric off.
    unknown = sorted(set(record) - ALLOWED_FIELDS)
    if unknown:
        raise fail(f"unknown field(s) {', '.join(unknown)[:200]}; put extra data in 'metadata'")
    if "\\u0000" in line:
        raise fail("NUL characters are not supported")
    reason = _validate_text(record) or _validate_metadata(record.get("metadata"))
    if reason:
        raise fail(reason)

    example = ParsedExample(
        prompt=record["prompt"],
        expected_output=record.get("expected_output"),
        reference_answer=record.get("reference_answer"),
        metadata=record.get("metadata"),
    )
    reason = _validate_expected_json(example)
    if reason:
        raise fail(reason)
    return example


def _fingerprint(examples: list[ParsedExample]) -> str:
    """SHA-256 over canonical JSON lines, so key order, blank lines and
    formatting don't change a dataset's identity but any content change does."""
    digest = hashlib.sha256()
    for example in examples:
        canonical = json.dumps(
            {name: getattr(example, name) for name in sorted(ALLOWED_FIELDS)},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest.update(canonical.encode("utf-8") + b"\n")
    return digest.hexdigest()


def parse_jsonl(content: str) -> ParsedDataset:
    # Not str.splitlines(): that also splits on U+2028 and similar characters,
    # which are legal inside a JSON string.
    lines = content.removeprefix("\ufeff").split("\n")
    numbered = [(number, line) for number, line in enumerate(lines, start=1) if line.strip()]
    if not numbered:
        raise InvalidInputError("Dataset is empty")
    if len(numbered) > MAX_EXAMPLES:
        raise InvalidInputError(
            f"Dataset has {len(numbered)} examples; the limit is {MAX_EXAMPLES}"
        )
    examples = [_parse_line(line, number) for number, line in numbered]
    try:
        return ParsedDataset(examples=examples, sha256=_fingerprint(examples))
    except UnicodeEncodeError as exc:
        raise InvalidInputError("Dataset contains an invalid Unicode surrogate") from exc
