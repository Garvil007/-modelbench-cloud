"""Reads the quantization from the name of a model or file. For models on a
server the name is the only evidence there is of what the server loaded."""

import re

_SEPARATOR = r"(?:^|[-_.:/\\ ])"
_MARKS = {
    "awq": "awq",
    "gptq": "gptq",
    "int8": "int8",
    "int4": "int4",
    r"f(?:p)?32": "fp32",
    r"f(?:p)?16": "fp16",
    "bf16": "bf16",
}
_GGUF = re.compile(_SEPARATOR + r"(i?q\d_(?:k(?:_[a-z]+)?|\d))(?=$|[-_.:/\\ ])", re.IGNORECASE)


def named_methods(name: str) -> set[str]:
    """Every method that the last part of a name mentions. More than one is
    possible: `-GPTQ-Int4` is GPTQ with four bits."""
    last_part = re.split(r"[/\\]", name)[-1]
    found = {match.group(1).lower() for match in _GGUF.finditer(last_part)}
    for pattern, method in _MARKS.items():
        if re.search(_SEPARATOR + pattern + r"(?=$|[-_.: ])", last_part, re.IGNORECASE):
            found.add(method)
    return found


def contradicts(method: str | None, *names: str | None) -> bool:
    """Whether a name says that the model has another format. A name that says
    nothing contradicts nothing."""
    if method is None:
        return False
    found = set().union(*(named_methods(name) for name in names if name))
    return bool(found) and method not in found
