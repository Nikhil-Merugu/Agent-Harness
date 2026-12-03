from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import anyio
import pytest
from pydantic import BaseModel, ConfigDict

from harness import (
    Budgets,
    ContractViolation,
    Harness,
    HarnessHaltError,
    HarnessViolationError,
    Ok,
    ReasonCode,
    SideEffect,
    ToolCall,
    ToolRegistry,
    tool,
)


class StrictAddArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    a: int
    b: int


class CustomObj:
    pass


def test_decorator_wraps_function_and_supports_direct_call() -> None:
    h = Harness()

    @h.tool(side_effect=SideEffect.PURE)
    def add(a: int, b: int = 1) -> int:
        return a + b

    assert add(2, 3) == 5
    assert add(4) == 5

    with h.session(task="add") as session:
        res = session.execute_sync(ToolCall(call_id="c1", tool="add", args={"a": 10}))
        assert isinstance(res, Ok)
        assert res.value == 11
        # Active session context routes direct call through the active session
        assert add(1, 2) == 3
        assert session.tool_calls == 2


def test_decorator_returns_repair_string_and_raises_on_reject_or_halt() -> None:
    h = Harness()

    @h.tool(schema=StrictAddArgs, side_effect=SideEffect.PURE)
    def strict_add(a: int, b: int) -> int:
        return a + b

    @h.tool(schema=StrictAddArgs, side_effect=SideEffect.PURE, raise_on_repair=True)
    def strict_add_raising(a: int, b: int) -> int:
        return a + b

    @h.tool(side_effect=SideEffect.WRITE, allowed=False)
    def forbidden_write(x: int) -> int:
        return x

    bad_int: Any = "not_an_int"
    # Default: REPAIR returns one-line ContractViolation.render() string for LLM loop ingestion
    repair_msg = strict_add(bad_int, 2)
    assert isinstance(repair_msg, str)
    assert repair_msg.startswith("ContractViolation[SCHEMA_INVALID] strict_add:")

    with pytest.raises(HarnessViolationError) as exc_info:
        strict_add_raising(bad_int, 2)
    assert exc_info.value.violation.code is ReasonCode.SCHEMA_INVALID

    # REJECT raises HarnessHaltError with checkpoint
    with pytest.raises(HarnessHaltError) as halt_info:
        forbidden_write(1)
    assert halt_info.value.halt.reason is ReasonCode.TOOL_NOT_ALLOWED
    assert "state" in halt_info.value.checkpoint


def test_auto_schema_handles_complex_hints_and_rejects_untyped_params() -> None:
    h = Harness()

    @h.tool(side_effect=SideEffect.PURE)
    def search(
        query: str,
        tags: list[str],
        meta: dict[str, Any],
        limit: Optional[int] = None,  # noqa: UP045 - verify typing.Optional handling
    ) -> dict[str, Any]:
        return {"query": query, "tags": tags, "meta": meta, "limit": limit}

    with h.session(task="hints") as session:
        ok = session.execute_sync(
            ToolCall(
                call_id="c1",
                tool="search",
                args={"query": "x", "tags": ["a"], "meta": {"k": 1}},
            )
        )
        bad_coerce = session.execute_sync(
            ToolCall(
                call_id="c2",
                tool="search",
                args={"query": "x", "tags": ["a"], "meta": {}, "limit": "5"},
            )
        )
        bad_extra = session.execute_sync(
            ToolCall(
                call_id="c3",
                tool="search",
                args={"query": "x", "tags": ["a"], "meta": {}, "extra": 1},
            )
        )

    assert isinstance(ok, Ok)
    assert isinstance(bad_coerce, ContractViolation)
    assert bad_coerce.code is ReasonCode.SCHEMA_INVALID
    assert isinstance(bad_extra, ContractViolation)
    assert bad_extra.code is ReasonCode.SCHEMA_INVALID

    with pytest.raises(TypeError, match="requires a type annotation"):

        @h.tool
        def untyped(x) -> int:  # type: ignore[no-untyped-def]
            return int(x)


def test_require_session_prevents_outside_calls() -> None:
    h = Harness()

    @h.tool(require_session=True)
    def guarded(x: int) -> int:
        return x

    with pytest.raises(RuntimeError, match="requires an active Session"):
        guarded(1)

    with h.session(task="active"):
        assert guarded(7) == 7


def test_registry_prevents_duplicates_unless_replaced() -> None:
    reg = ToolRegistry()

    @tool(registry=reg)
    def ping() -> str:
        return "pong"

    with pytest.raises(ValueError, match="already registered"):
        reg.register(ping)

    spec = reg.register(ping, replace=True)
    assert spec.name == "ping"
    assert "ping" in reg
    assert [s.name for s in reg.list()] == ["ping"]


def test_sync_and_async_timeouts_enforced_promptly() -> None:
    h = Harness()

    @h.tool(timeout_ms=50, side_effect=SideEffect.READ)
    def slow_sync() -> str:
        time.sleep(2.0)
        return "done"

    @h.tool(timeout_ms=50, side_effect=SideEffect.READ)
    async def slow_async() -> str:
        await anyio.sleep(2.0)
        return "done"

    @h.tool(side_effect=SideEffect.READ)
    async def fast_async(x: int) -> int:
        await anyio.sleep(0.01)
        return x * 2

    async def _run() -> None:
        with h.session(task="timeout") as session:
            t0 = time.monotonic()
            r_sync = await session.execute(ToolCall(call_id="c1", tool="slow_sync", args={}))
            d_sync = time.monotonic() - t0

            t1 = time.monotonic()
            r_async = await session.execute(ToolCall(call_id="c2", tool="slow_async", args={}))
            d_async = time.monotonic() - t1

            r_ok = await session.execute(ToolCall(call_id="c3", tool="fast_async", args={"x": 21}))

        assert isinstance(r_sync, ContractViolation)
        assert r_sync.code is ReasonCode.TOOL_TIMEOUT
        assert d_sync < 0.35

        assert isinstance(r_async, ContractViolation)
        assert r_async.code is ReasonCode.TOOL_TIMEOUT
        assert d_async < 0.35

        assert isinstance(r_ok, Ok)
        assert r_ok.value == 42

    anyio.run(_run)


def test_exceptions_normalized_for_sync_and_async_tools() -> None:
    h = Harness()

    @h.tool(side_effect=SideEffect.READ)
    def div_zero() -> float:
        return 1 / 0

    @h.tool(side_effect=SideEffect.READ)
    def conn_err() -> str:
        raise ConnectionError("down")

    @h.tool(side_effect=SideEffect.READ)
    async def boom_async() -> str:
        raise ValueError("async boom")

    with h.session(task="errors") as session:
        r1 = session.execute_sync(ToolCall(call_id="c1", tool="div_zero", args={}))
        r2 = session.execute_sync(ToolCall(call_id="c2", tool="conn_err", args={}))
        r3 = session.execute_sync(ToolCall(call_id="c3", tool="boom_async", args={}))

    assert isinstance(r1, ContractViolation)
    assert r1.code is ReasonCode.TOOL_ERROR
    assert "ZeroDivisionError" in r1.message

    assert isinstance(r2, ContractViolation)
    assert r2.code is ReasonCode.TOOL_ERROR
    assert "ConnectionError" in r2.message

    assert isinstance(r3, ContractViolation)
    assert r3.code is ReasonCode.TOOL_ERROR
    assert "ValueError: async boom" in r3.message


def test_retry_only_for_non_write_tools() -> None:
    h = Harness()
    read_attempts = 0
    write_attempts = 0

    @h.tool(side_effect=SideEffect.READ, untrusted=False, retries=2)
    def flaky_read() -> str:
        nonlocal read_attempts
        read_attempts += 1
        if read_attempts < 3:
            raise OSError("transient")
        return "ok"

    @h.tool(side_effect=SideEffect.WRITE, retries=3)
    def flaky_write() -> str:
        nonlocal write_attempts
        write_attempts += 1
        raise OSError("write failed")

    with h.session(task="retries", budgets=Budgets(max_steps=10)) as session:
        r_read = session.execute_sync(ToolCall(call_id="c1", tool="flaky_read", args={}))
        r_write = session.execute_sync(ToolCall(call_id="c2", tool="flaky_write", args={}))

    assert isinstance(r_read, Ok)
    assert r_read.value == "ok"
    assert read_attempts == 3

    assert isinstance(r_write, ContractViolation)
    assert r_write.code is ReasonCode.TOOL_ERROR
    assert write_attempts == 1


def test_output_size_cap_and_non_json_output_rejected() -> None:
    h = Harness()

    @h.tool(max_output_bytes=32, retries=2, side_effect=SideEffect.PURE)
    def big_output() -> str:
        return "x" * 5_000_000

    @h.tool(side_effect=SideEffect.READ)
    def bad_obj() -> Any:
        return CustomObj()

    @h.tool(side_effect=SideEffect.READ)
    def bad_bytes() -> Any:
        return b"\xff\xfe"

    with h.session(task="cap") as session:
        r_big = session.execute_sync(ToolCall(call_id="c1", tool="big_output", args={}))
        r_obj = session.execute_sync(ToolCall(call_id="c2", tool="bad_obj", args={}))
        r_bytes = session.execute_sync(ToolCall(call_id="c3", tool="bad_bytes", args={}))

    assert isinstance(r_big, ContractViolation)
    assert r_big.code is ReasonCode.OUTPUT_TOO_LARGE
    assert isinstance(r_obj, ContractViolation)
    assert r_obj.code is ReasonCode.TOOL_ERROR
    assert isinstance(r_bytes, ContractViolation)
    assert r_bytes.code is ReasonCode.TOOL_ERROR


def test_fail_closed_defaults_and_ergonomic_aliases(tmp_path: Path) -> None:
    h = Harness(budgets=Budgets(max_steps=10), trace_dir=tmp_path)

    # Default side_effect is SideEffect.WRITE
    @h.tool
    def default_tool(x: int) -> int:
        return x

    # Default READ is untrusted=True; explicit untrusted=False opts out
    @h.tool(side_effect=SideEffect.READ)
    def external_read() -> str:
        return "external"

    @h.tool(side_effect=SideEffect.READ, untrusted=False)
    def trusted_read() -> str:
        return "internal"

    def check_positive(call: ToolCall, state: dict[str, Any]) -> ContractViolation | None:
        if call.args["n"] <= 0:
            return ContractViolation(
                code=ReasonCode.PRECONDITION_FAILED,
                tool=call.tool,
                message="n must be > 0",
            )
        return None

    @h.tool(
        side_effect=SideEffect.PURE,
        pre_flight=[check_positive],
        ttl_seconds=60,
        depends_on_state=["mode"],
    )
    def pure_calc(n: int) -> int:
        return n * 2

    assert h.registry.get("default_tool") is not None
    assert h.registry.get("default_tool").side_effect is SideEffect.WRITE  # type: ignore[union-attr]
    assert h.registry.get("external_read").is_untrusted is True  # type: ignore[union-attr]
    assert h.registry.get("trusted_read").is_untrusted is False  # type: ignore[union-attr]
    assert h.registry.get("pure_calc").is_untrusted is False  # type: ignore[union-attr]

    with pytest.raises(ValueError, match="cannot be untrusted=True"):

        @h.tool(side_effect=SideEffect.PURE, untrusted=True)
        def bad_pure(x: int) -> int:
            return x

    async def _run() -> None:
        async with h.session(run_id="async_ctx", initial_state={"mode": "fast"}) as session:
            assert isinstance(
                await session.execute(ToolCall(call_id="c1", tool="trusted_read", args={})),
                Ok,
            )
            assert not session.is_tainted

            bad_pre = await session.execute(ToolCall(call_id="c2", tool="pure_calc", args={"n": 0}))
            assert isinstance(bad_pre, ContractViolation)
            assert bad_pre.code is ReasonCode.PRECONDITION_FAILED

            assert isinstance(
                await session.execute(ToolCall(call_id="c3", tool="external_read", args={})),
                Ok,
            )
            assert session.is_tainted

            # Default-WRITE tool is automatically blocked once tainted
            blocked = await session.execute(
                ToolCall(call_id="c4", tool="default_tool", args={"x": 1})
            )
            assert isinstance(blocked, ContractViolation)
            assert blocked.code is ReasonCode.TAINTED_WRITE_BLOCKED

    anyio.run(_run)

    # Trace file was automatically created, flushed, and finalized on __aexit__
    from harness import RunStatus, read_trace
    from harness.trace.events import RunFinished

    events = read_trace(tmp_path / "async_ctx.jsonl")
    assert isinstance(events[-1], RunFinished)
    assert events[-1].status is RunStatus.DONE
