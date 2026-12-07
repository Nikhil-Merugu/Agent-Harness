"""Layer 1 tests: Canonical hashing, serialization, schema repair bounds, budgets, loops, and checkpoints."""
from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import pytest
from pydantic import BaseModel, ConfigDict

from harness import (
    Budgets,
    ContractViolation,
    Halt,
    Harness,
    LocalMem0Adapter,
    MemoryType,
    Ok,
    ReasonCode,
    RunStatus,
    Session,
    SideEffect,
    ToolCall,
    read_trace,
)
from harness.core.hashing import args_hash, canonical_json
from harness.guards import CircuitBreaker
from harness.trace.events import RunStarted
from harness.trace.replay import TraceReplayEngine


class _CountArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    count: int


def test_canonical_hashing_normalization_rejection_and_version_bump() -> None:
    uid = uuid.UUID("12345678-1234-5678-1234-567812345678")
    ts = datetime(2026, 12, 5, 6, 30, 0, tzinfo=UTC)

    a = {"b": -0.0, "a": {"z": 1, "u": uid, "t": ts}}
    b = {"a": {"t": ts, "u": uid, "z": 1}, "b": 0.0}
    assert canonical_json(a) == canonical_json(b)
    assert (
        hashlib.sha256(canonical_json(a).encode("utf-8")).hexdigest()
        == hashlib.sha256(canonical_json(b).encode("utf-8")).hexdigest()
    )

    for bad in (
        float("nan"),
        float("inf"),
        float("-inf"),
        object(),
        (x for x in range(2)),
        b"raw-bytes",
    ):
        with pytest.raises((TypeError, ValueError)):
            canonical_json({"x": bad})

    k_v1 = args_hash("fetch", {"q": "abc"}, tool_version="v1")
    k_v2 = args_hash("fetch", {"q": "abc"}, tool_version="v2")
    assert k_v1 != k_v2


def test_schema_repair_loop_bounds_and_exhaustion(tmp_path: Path) -> None:
    h = Harness(budgets=Budgets(max_steps=10, max_repairs=2), trace_dir=tmp_path)
    calls = 0

    @h.tool(side_effect=SideEffect.PURE, schema=_CountArgs)
    def echo_count(count: int) -> dict[str, int]:
        nonlocal calls
        calls += 1
        return {"count": count}

    async def _run() -> None:
        with h.session(task="schema bounds") as sess:
            r1 = await sess.execute('{"tool": "echo_count", "args": {"count": ', call_id="m1")
            assert isinstance(r1, ContractViolation)
            assert r1.code is ReasonCode.UNPARSEABLE_OUTPUT

            r2 = await sess.execute(
                {"tool": "echo_count", "args": {"count": "not-int"}}, call_id="m2"
            )
            assert isinstance(r2, ContractViolation)
            assert r2.code is ReasonCode.SCHEMA_INVALID

            r3 = await sess.execute(
                {"tool": "echo_count", "args": {"count": 1, "extra": True}}, call_id="m3"
            )
            assert isinstance(r3, Halt)
            assert r3.reason is ReasonCode.REPAIR_EXHAUSTED
            assert r3.status is RunStatus.HALTED_NEEDS_HUMAN
            assert calls == 0

    anyio.run(_run)


def test_budgets_mocked_wall_time_loops_breaker_and_checkpoints(tmp_path: Path) -> None:
    now = 100.0

    def _mono() -> float:
        return now

    # 1. Mocked monotonic clock triggers BUDGET_WALL_TIME before execution
    h_wall = Harness(budgets=Budgets(max_wall_time_ms=50, max_steps=10), trace_dir=tmp_path / "wall")
    ran = False

    @h_wall.tool(side_effect=SideEffect.PURE)
    def fast_op(x: int) -> dict[str, int]:
        nonlocal ran
        ran = True
        return {"x": x}

    async def _run_wall() -> None:
        nonlocal now
        with h_wall.session(task="wall budget", monotonic=_mono) as sess:
            now += 0.1  # 100ms > 50ms
            res = await sess.execute(ToolCall(call_id="w1", tool="fast_op", args={"x": 1}))
            assert isinstance(res, Halt)
            assert res.status is RunStatus.BUDGET_EXCEEDED
            assert res.reason is ReasonCode.BUDGET_WALL_TIME
            assert ran is False

    anyio.run(_run_wall)

    # 2. Cycle detector: A->B->A->B ping-pong + allow_repeat=N permits N+1 and halts on N+2
    h_loop = Harness(budgets=Budgets(max_steps=15, max_tool_calls=15), trace_dir=tmp_path / "loop")

    @h_loop.tool(side_effect=SideEffect.READ, untrusted=False)
    def tool_a(v: str) -> dict[str, str]:
        return {"a": v}

    @h_loop.tool(side_effect=SideEffect.READ, untrusted=False)
    def tool_b(v: str) -> dict[str, str]:
        return {"b": v}

    @h_loop.tool(side_effect=SideEffect.READ, untrusted=False, allow_repeat=1)
    def poll_ok(job: str) -> dict[str, str]:
        return {"job": job}

    async def _run_loops() -> None:
        with h_loop.session(task="ping pong") as s1:
            assert isinstance(await s1.execute(ToolCall(call_id="l1", tool="tool_a", args={"v": "1"})), Ok)
            assert isinstance(await s1.execute(ToolCall(call_id="l2", tool="tool_b", args={"v": "1"})), Ok)
            halt_pp = await s1.execute(ToolCall(call_id="l3", tool="tool_a", args={"v": "1"}))
            assert isinstance(halt_pp, Halt)
            assert halt_pp.reason is ReasonCode.LOOP_DETECTED

        with h_loop.session(task="allow_repeat") as s2:
            assert isinstance(await s2.execute(ToolCall(call_id="p1", tool="poll_ok", args={"job": "j"})), Ok)
            assert isinstance(await s2.execute(ToolCall(call_id="p2", tool="poll_ok", args={"job": "j"})), Ok)
            halt_rep = await s2.execute(ToolCall(call_id="p3", tool="poll_ok", args={"job": "j"}))
            assert isinstance(halt_rep, Halt)
            assert halt_rep.reason is ReasonCode.LOOP_DETECTED

    anyio.run(_run_loops)

    # 3. Guard rejections never trip CircuitBreaker; tool errors/timeouts trip OPEN -> HALF_OPEN -> CLOSED
    now_clock = 0.0
    breaker = CircuitBreaker(failure_threshold=2, cooldown_ms=50, monotonic=lambda: now_clock)
    assert breaker.state_of("svc").value == "closed"
    breaker.record_failure("svc")
    breaker.record_failure("svc")
    assert breaker.state_of("svc").value == "open"
    now_clock = 0.06
    breaker.record_success("svc")
    assert breaker.state_of("svc").value == "closed"

    h_brk = Harness(budgets=Budgets(max_steps=10, max_repairs=5), trace_dir=tmp_path / "brk")
    fail_downstream = True

    @h_brk.tool(side_effect=SideEffect.READ, untrusted=False, schema=_CountArgs, allow_repeat=5)
    def flaky_svc(count: int) -> dict[str, int]:
        if fail_downstream:
            raise RuntimeError("downstream boom")
        return {"count": count}

    async def _run_brk() -> None:
        nonlocal fail_downstream
        t_clock = 100.0
        with h_brk.session(
            task="breaker session",
            monotonic=lambda: t_clock,
            breaker_threshold=2,
            breaker_cooldown_ms=100,
            halt_on_circuit_open=False,
        ) as sb:
            # 3 consecutive SCHEMA_INVALID rejections must NOT trip CircuitBreaker
            for _ in range(3):
                bad = await sb.execute({"tool": "flaky_svc", "args": {"count": "bad"}}, call_id="b0")
                assert isinstance(bad, ContractViolation)
                assert bad.code is ReasonCode.SCHEMA_INVALID
            # Next two real tool errors trip OPEN
            assert isinstance(await sb.execute(ToolCall(call_id="f1", tool="flaky_svc", args={"count": 1})), ContractViolation)
            assert isinstance(await sb.execute(ToolCall(call_id="f2", tool="flaky_svc", args={"count": 2})), ContractViolation)
            opened = await sb.execute(ToolCall(call_id="f3", tool="flaky_svc", args={"count": 3}))
            assert isinstance(opened, ContractViolation)
            assert opened.code is ReasonCode.CIRCUIT_OPEN
            # Advance past cooldown -> HALF_OPEN probe succeeds -> CLOSED
            t_clock += 0.2
            fail_downstream = False
            assert isinstance(await sb.execute(ToolCall(call_id="f4", tool="flaky_svc", args={"count": 4})), Ok)

    anyio.run(_run_brk)

    # Checkpoint preserves state_hash, remaining budget counters, taint, and prerequisite history
    h_ckpt = Harness(budgets=Budgets(max_steps=5, max_tool_calls=5), trace_dir=tmp_path / "ckpt")

    @h_ckpt.tool(side_effect=SideEffect.READ, untrusted=True)
    def verify_step(uid: str) -> dict[str, Any]:
        return {"uid": uid}

    @h_ckpt.tool(side_effect=SideEffect.WRITE, requires=["verify_step"], allow_when_tainted=True)
    def write_step(val: str) -> dict[str, str]:
        return {"val": val}

    async def _run_ckpt() -> None:
        with h_ckpt.session(task="ckpt restore", initial_state={"k": "v"}) as s:
            assert isinstance(await s.execute(ToolCall(call_id="c1", tool="verify_step", args={"uid": "1"})), Ok)
            s.state.update({"k": "v2"})
            cp = s.checkpoint(RunStatus.HALTED_NEEDS_HUMAN, ReasonCode.TOOL_NOT_ALLOWED)
            expected_hash = s.state.hash()

        resumed = Session.from_checkpoint(h_ckpt.registry, cp, task="ckpt restore")
        with resumed:
            assert resumed.state.hash() == expected_hash
            assert resumed.is_tainted is True
            assert resumed.steps == 1
            res = await resumed.execute(ToolCall(call_id="c2", tool="write_step", args={"val": "done"}))
            assert isinstance(res, Ok)

    anyio.run(_run_ckpt)


def test_multi_turn_conversational_session_persistence(tmp_path: Path) -> None:
    """Turn 1 DONE -> continue_turn preserves state, taint, Mem0 & trace, resets step/repair."""
    trace_dir = tmp_path / "mt_traces"
    h = Harness(
        budgets=Budgets(max_steps=3, max_tool_calls=10, max_repairs=1),
        trace_dir=trace_dir,
    )

    class _MemStore:
        def __init__(self) -> None:
            self.rows = [
                {
                    "id": "m1",
                    "memory": "VIP customers prefer priority handling",
                    "score": 0.98,
                    "metadata": {"memory_type": "user_preference"},
                }
            ]
            self.vector_store = self
            self.client = self

        def close(self) -> None:
            pass

        def add(self, messages: Any, *, user_id: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
            return {"id": "m2", "user_id": user_id, "metadata": metadata or {}}

        def search(self, query: str, *, user_id: str, limit: int = 5, filters: dict[str, Any] | None = None) -> dict[str, Any]:
            return {"results": self.rows[:limit]}

    @h.tool(side_effect=SideEffect.READ, untrusted=False)
    def verify_user(uid: str) -> dict[str, Any]:
        return {"uid": uid, "verified": True}

    @h.tool(side_effect=SideEffect.READ, untrusted=True, state_updater=lambda _c, out, st: st.update({"doc": out["doc"]}))
    def fetch_web_doc(doc_id: str) -> dict[str, Any]:
        return {"doc": f"external:{doc_id}"}

    @h.tool(side_effect=SideEffect.WRITE, requires=["verify_user"], allow_when_tainted=True)
    def save_draft(note: str) -> dict[str, str]:
        return {"note": note}

    @h.tool(side_effect=SideEffect.WRITE, requires=["verify_user"], allow_when_tainted=False)
    def send_wire(amount: int) -> dict[str, int]:
        return {"sent": amount}

    mem0 = LocalMem0Adapter(memory=_MemStore())

    async def _run() -> None:
        with h.session(task="Turn 1: verify & read doc", run_id="chat_thread_1") as s1:
            assert s1.turn == 1
            mem_hits = mem0.search("VIP", session=s1)
            assert len(mem_hits) == 1

            # Trigger 1 recoverable schema repair so repairs == 1 before valid call
            rep = await s1.execute('{"call_id": "bad1", "tool": "verify_user", "args": {}}')
            assert isinstance(rep, ContractViolation)
            assert rep.code is ReasonCode.SCHEMA_INVALID
            assert s1.repairs == 1

            assert isinstance(await s1.execute(ToolCall(call_id="t1_1", tool="verify_user", args={"uid": "u9"})), Ok)
            assert isinstance(await s1.execute(ToolCall(call_id="t1_2", tool="fetch_web_doc", args={"doc_id": "d1"})), Ok)
            assert s1.steps == 3
            assert s1.is_tainted is True
            turn1_hash = s1.state.hash()

        turn1_ckpt = s1.last_checkpoint
        assert turn1_ckpt is not None
        assert turn1_ckpt["status"] == RunStatus.DONE.value

        # Single-task from_checkpoint() still forbids DONE directly
        with pytest.raises(ValueError, match="not resumable"):
            Session.from_checkpoint(h.registry, turn1_ckpt)

        # Turn 2 continues the SAME thread on the cumulative JSONL trace
        from harness.trace.writer import JsonlSink

        trace_path = trace_dir / "chat_thread_1.jsonl"
        prior = read_trace(trace_path, run_id="chat_thread_1")
        sink2 = JsonlSink(trace_path, mode="a")
        s2 = h.continue_turn(
            turn1_ckpt,
            task="Turn 2: draft summary and verify preserved invariants",
            prior_events=prior,
            sink=sink2,
            _owns_sink=True,
        )
        with s2:
            assert s2.turn == 2
            assert s2.run_id == "chat_thread_1"
            assert s2.steps == 0      # per-turn step counter reset
            assert s2.repairs == 0    # per-turn repair counter reset
            assert s2.is_tainted is True
            assert s2.state.hash() == turn1_hash
            assert len(s2.mem0_context) == 1
            assert s2.mem0_context[0]["content"] == "VIP customers prefer priority handling"

            # Verify repair counter reset works (1 repair allowed in Turn 2 too)
            rep2 = await s2.execute('{"call_id": "bad2", "tool": "save_draft", "args": {}}')
            assert isinstance(rep2, ContractViolation)
            assert rep2.code is ReasonCode.SCHEMA_INVALID
            assert s2.repairs == 1

            # Tainted write blocked even in Turn 2
            blocked_wire = await s2.execute(ToolCall(call_id="t2_w", tool="send_wire", args={"amount": 50}))
            assert isinstance(blocked_wire, ContractViolation)
            assert blocked_wire.code is ReasonCode.TAINTED_WRITE_BLOCKED

            # Mem0 add blocked in Turn 2 due to preserved taint
            blocked_mem = mem0.add("poisoned lesson", memory_type=MemoryType.DOMAIN_FACT, session=s2)
            assert isinstance(blocked_mem, ContractViolation)
            assert blocked_mem.code is ReasonCode.TAINTED_WRITE_BLOCKED

            # Prereq verify_user carried over from Turn 1 unlocks save_draft in Turn 2
            ok_draft = await s2.execute(ToolCall(call_id="t2_1", tool="save_draft", args={"note": "safe"}))
            assert isinstance(ok_draft, Ok)
            assert s2.steps == 3

        # Verify cumulative trace has strictly monotonic seq, single RunStarted, and clean replay
        all_events = read_trace(trace_path, run_id="chat_thread_1")
        assert sum(1 for e in all_events if isinstance(e, RunStarted)) == 1
        assert [e.seq for e in all_events] == list(range(len(all_events)))
        replayed = await TraceReplayEngine().replay(all_events, from_step=3)
        assert replayed.final_status == RunStatus.DONE.value
        assert replayed.state_at_from_step["doc"] == "external:d1"
        assert replayed.tainted_at_from_step is True
        assert len(replayed.steps) == 3

    anyio.run(_run)
