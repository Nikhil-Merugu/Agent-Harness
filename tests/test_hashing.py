import datetime as dt
import decimal
import uuid

import pytest

from harness.core.hashing import args_hash, canonical_json, strict_json_loads


def test_key_order_does_not_matter() -> None:
    assert args_hash("t", {"a": 1, "b": 2}) == args_hash("t", {"b": 2, "a": 1})


def test_nested_key_order_does_not_matter() -> None:
    assert canonical_json({"x": {"b": 1, "a": 2}}) == canonical_json({"x": {"a": 2, "b": 1}})


def test_different_args_different_hash() -> None:
    assert args_hash("t", {"a": 1}) != args_hash("t", {"a": 2})


def test_different_tool_different_hash() -> None:
    assert args_hash("t1", {"a": 1}) != args_hash("t2", {"a": 1})


def test_version_bump_invalidates() -> None:
    assert args_hash("t", {"a": 1}, "1") != args_hash("t", {"a": 1}, "2")


def test_type_distinguished() -> None:
    # 1 vs "1" vs True vs 1.0 must not collide silently
    assert args_hash("t", {"a": 1}) != args_hash("t", {"a": "1"})
    assert args_hash("t", {"a": 1}) != args_hash("t", {"a": True})
    assert args_hash("t", {"a": 1}) != args_hash("t", {"a": 1.0})


def test_nan_and_infinity_rejected() -> None:
    with pytest.raises(ValueError):
        canonical_json({"a": float("nan")})
    with pytest.raises(ValueError):
        canonical_json({"a": float("inf")})


def test_negative_zero_normalized() -> None:
    assert canonical_json({"a": -0.0}) == canonical_json({"a": 0.0})
    assert args_hash("t", {"a": -0.0}) == args_hash("t", {"a": 0.0})


def test_non_string_dict_keys_rejected() -> None:
    with pytest.raises(TypeError):
        canonical_json({1: "a"})


def test_lone_surrogates_rejected_consistently() -> None:
    with pytest.raises(ValueError):
        canonical_json({"text": "\ud800"})
    with pytest.raises(ValueError):
        args_hash("t", {"text": "\ud800"})


def test_circular_references_and_depth_cap() -> None:
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ValueError, match="Circular"):
        canonical_json(cyclic)

    shared = {"k": 1}
    assert canonical_json([shared, shared]) == '[{"k":1},{"k":1}]'

    deep: dict[str, object] = {"v": 1}
    for _ in range(100):
        deep = {"n": deep}
    with pytest.raises(ValueError, match="max_depth"):
        canonical_json(deep)


def test_size_cap_and_strict_json_loads() -> None:
    with pytest.raises(ValueError, match="max_bytes"):
        canonical_json({"s": "x" * 200}, max_bytes=100)

    with pytest.raises(ValueError, match="Duplicate"):
        strict_json_loads('{"a": 1, "a": 2}')

    with pytest.raises(ValueError, match="Non-finite"):
        strict_json_loads('{"a": NaN}')


def test_datetime_uuid_and_decimal_canonicalization() -> None:
    uid = uuid.UUID("12345678-1234-5678-1234-567812345678")
    utc_dt = dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.UTC)
    plus2_dt = dt.datetime(2026, 1, 2, 5, 4, 5, tzinfo=dt.timezone(dt.timedelta(hours=2)))

    assert canonical_json({"ts": utc_dt}) == canonical_json({"ts": plus2_dt})
    assert canonical_json({"d": decimal.Decimal("12.300")}) == canonical_json(
        {"d": decimal.Decimal("12.3")}
    )
    assert canonical_json({"id": uid}) == '{"id":"12345678-1234-5678-1234-567812345678"}'
