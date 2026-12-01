"""Canonical hashing: the foundation of caching and loop detection.

If two logically-equal calls hash differently, the cache misses and the loop
detector is blind. If two different calls hash the same, you serve wrong
answers. So this module is tiny, strict, and heavily tested.
"""
from __future__ import annotations

import datetime as dt
import decimal
import hashlib
import json
import uuid
from typing import Any

MAX_JSON_DEPTH = 64
MAX_JSON_BYTES = 1_048_576  # 1 MiB


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def strict_json_loads(raw: str, *, max_bytes: int = MAX_JSON_BYTES) -> Any:
    """Parse JSON while rejecting duplicate keys, NaN/Infinity, and oversized payloads."""
    if len(raw.encode("utf-8")) > max_bytes:
        raise ValueError(f"JSON payload exceeds max_bytes ({max_bytes})")
    return json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
    )


def _normalize(obj: Any, *, seen: set[int], depth: int, max_depth: int) -> Any:
    """Validate and normalize values for deterministic canonical JSON.

    Raises:
        TypeError: For non-string dict keys or non-JSON-serializable types.
        ValueError: For circular references, depth > max_depth, or lone surrogates.
    """
    if depth > max_depth:
        raise ValueError(f"Nesting depth exceeds max_depth ({max_depth})")

    if isinstance(obj, float):
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, decimal.Decimal):
        if not obj.is_finite():
            raise ValueError(f"Non-finite Decimal is not allowed: {obj}")
        # Preserve exact numeric representation without trailing exponent/zero drift.
        return format(obj.normalize(), "f") if obj != 0 else "0"
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, dt.datetime):
        if obj.tzinfo is not None:
            return obj.astimezone(dt.UTC).isoformat()
        return obj.isoformat()
    if isinstance(obj, dt.date):
        return obj.isoformat()
    if isinstance(obj, str):
        # Reject lone UTF-16 surrogates early so canonical_json and UTF-8 hashing agree.
        obj.encode("utf-8")
        return obj
    if isinstance(obj, dict):
        obj_id = id(obj)
        if obj_id in seen:
            raise ValueError("Circular reference detected")
        seen.add(obj_id)
        try:
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if not isinstance(k, str):
                    raise TypeError(f"JSON object keys must be str, got {type(k).__name__}")
                out[k] = _normalize(v, seen=seen, depth=depth + 1, max_depth=max_depth)
            return out
        finally:
            seen.remove(obj_id)
    if isinstance(obj, (list, tuple)):
        obj_id = id(obj)
        if obj_id in seen:
            raise ValueError("Circular reference detected")
        seen.add(obj_id)
        try:
            return [
                _normalize(v, seen=seen, depth=depth + 1, max_depth=max_depth) for v in obj
            ]
        finally:
            seen.remove(obj_id)
    return obj


def canonical_json(
    obj: Any,
    *,
    max_depth: int = MAX_JSON_DEPTH,
    max_bytes: int = MAX_JSON_BYTES,
) -> str:
    """Key-order independent, whitespace-free canonical JSON.

    Normalizes `-0.0` to `0.0` and tuples to JSON arrays.

    Raises:
        TypeError: On non-string dict keys or non-JSON-serializable values.
        ValueError: On NaN/Infinity, lone surrogates, circular references,
            or payloads exceeding `max_depth` / `max_bytes`.
    """
    normalized = _normalize(obj, seen=set(), depth=0, max_depth=max_depth)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    if len(encoded.encode("utf-8")) > max_bytes:
        raise ValueError(f"Canonical JSON exceeds max_bytes ({max_bytes})")
    return encoded


def args_hash(tool: str, args: dict[str, Any], tool_version: str = "1") -> str:
    """Stable identity for a tool invocation. Bump tool_version to invalidate cache."""
    payload = canonical_json({"tool": tool, "version": tool_version, "args": args})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
