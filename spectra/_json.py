"""Bounded binary and unambiguous JSON input for public commands."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

DEFAULT_MAX_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024


def matches_json(value: Any, expected: Any) -> bool:
    """Compare decoded JSON without treating true, 1 and 1.0 as equal."""
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            matches_json(value[key], item) for key, item in expected.items()
        )
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            matches_json(a, b) for a, b in zip(value, expected)
        )
    return value == expected


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON number: {value}")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("JSON number is outside the finite floating-point range")
    return parsed


def read_bounded(path: Path, *, max_bytes: int) -> bytes:
    """Read at most one byte past the cap without allocating the cap up front."""
    if type(max_bytes) is not int or not 1 <= max_bytes <= sys.maxsize - 1:
        raise ValueError("max-bytes must be a positive bounded integer")
    # A cap is a limit, not a request to allocate that many bytes immediately.
    # Read at most one byte past it, in fixed-size chunks, even for huge caps.
    raw = bytearray()
    with Path(path).open("rb") as source:
        while len(raw) <= max_bytes:
            chunk = source.read(min(_READ_CHUNK_BYTES, max_bytes + 1 - len(raw)))
            if not chunk:
                break
            raw.extend(chunk)
    if len(raw) > max_bytes:
        raise ValueError(f"{path} exceeds max-bytes ({max_bytes}-byte limit)")
    return bytes(raw)


def load_file(path: Path, *, max_bytes: int = DEFAULT_MAX_BYTES) -> Any:
    """Reject duplicate keys, nonfinite numbers, excess bytes and deep nesting.

    The byte cap bounds input, not total decoder memory or CPU time. This is not
    a resource sandbox. Existing Python evidence APIs are intentionally unchanged.
    """
    if type(max_bytes) is not int or not 1 <= max_bytes <= sys.maxsize - 1:
        raise ValueError("max-json-bytes must be a positive integer no greater than sys.maxsize - 1")
    return decode_bytes(read_bounded(path, max_bytes=max_bytes))


def decode_bytes(raw: bytes) -> Any:
    """Decode one UTF-8 JSON document from an already bounded buffer."""
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=_reject_constant, parse_float=_finite_float)
    except RecursionError as error:
        raise ValueError("JSON nesting exceeds the decoder limit") from error
