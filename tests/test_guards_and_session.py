from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from harness import (
    Budgets,
    ContractViolation,
    Halt,
    Harness,
    JsonlSink,
    MemorySink,
    ModelTurn,
    Ok,
    ReasonCode,
    RunStatus,
    SessionState,
    SideEffect,
    ToolCall,
    Usage,
    read_trace,
)
from harness.trace.events import GuardVerdict, ModelProposed, RunFinished, ToolFinished, ToolStarted


class RefundOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    refunded: float
    status: str


class StrictCountArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    count: int


class FinalSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    answer: str
    confidence: float


def test_malformed_truncated_and_string_args_never_reach_tool() -> None:
    h = Harness()
    called = 0

    @h.tool(side_effect=SideEffect.WRITE)
    def delete_all(target: str) -> str:
        nonlocal called
        called += 1
        return f"deleted:{target}"

    with h.session(task="parse", budgets=Budgets(max_repairs=5)) as session:
        r1 = session.execute_sync('{"tool": "delete_all", "args": {')  # truncated JSON
        r2 = session.execute_sync('{"tool": "delete_all", "tool": "delete_all", "args": {}}')
        r3 = session.execute_sync('{"tool": "delete_all", "args": "not_an_object"}')
        r4 = session.execute_sync({"tool": "delete_all", "args": '{"target": "tmp"}'})

    assert called == 1
    assert isinstance(r1, ContractViolation)
    assert r1.code is ReasonCode.UNPARSEABLE_OUTPUT
    assert isinstance(r2, ContractViolation)
    assert r2.code is ReasonCode.UNPARSEABLE_OUTPUT
    assert isinstance(r3, ContractViolation)
    assert r3.code is ReasonCode.UNPARSEABLE_OUTPUT
    assert isinstance(r4, Ok)
    assert r4.value == "deleted:tmp"


def test_schema_validation_blocks_extra_and_coercion_traps() -> None:
    h = Harness()
    called = False

    @h.tool(schema=StrictCountArgs)
    def process(count: int) -> int:
        nonlocal called
        called = True
        return count

    with h.session(task="schema") as session:
        r_str = session.execute_sync(ToolCall(call_id="c1", tool="process", args={"count": "5"}))
        r_bool = session.execute_sync(ToolCall(call_id="c2", tool="process", args={"count": True}))

    assert not called
    assert isinstance(r_str, ContractViolation)
    assert r_str.code is ReasonCode.SCHEMA_INVALID
    assert isinstance(r_bool, ContractViolation)
    assert r_bool.code is ReasonCode.SCHEMA_INVALID


def test_exit_gate_refund_demo_zero_execution_on_violation() -> None:
    h = Harness()
    sink = MemorySink()
    refund_executions = 0

    def check_refund(call: ToolCall, state: dict[str, Any]) -> ContractViolation | None:
        amt = float(call.args["refund_amount"])
        total = float(state.get("order_total", 0.0))
        if amt > total:
            return ContractViolation(
                code=ReasonCode.PRECONDITION_FAILED,
                tool=call.tool,
                message=f"refund_amount ({amt:g}) > order_total ({total:g})",
                hint="Retry with valid amount.",
            )
        return None

    @h.tool(side_effect=SideEffect.WRITE, pre=[check_refund], output_schema=RefundOut)
    def refund(order_id: str, refund_amount: float) -> dict[str, Any]:
        nonlocal refund_executions
        refund_executions += 1
        return {"refunded": refund_amount, "status": "ok"}

    with h.session(task="refund", state={"order_total": 120}, sink=sink) as session:
        bad = session.execute_sync(
            ToolCall(call_id="c1", tool="refund", args={"order_id": "o1", "refund_amount": 500})
        )
        assert isinstance(bad, ContractViolation)
        assert bad.code is ReasonCode.PRECONDITION_FAILED
        assert bad.render() == (
            "ContractViolation[PRECONDITION_FAILED] refund: "
            "refund_amount (500) > order_total (120). Retry with valid amount."
        )
        assert refund_executions == 0
        assert not any(isinstance(e, ToolStarted) for e in sink.events)


def test_exit_gate_dependency_and_invalidation_gate() -> None:
    h = Harness()
    should_pass = True

    @h.tool(side_effect=SideEffect.READ, untrusted=False, allow_repeat=1)
    def verify_user(user_id: str) -> dict[str, Any]:
        if not should_pass:
            raise ValueError("revoked")
        return {"user_id": user_id, "verified": True}

    @h.tool(side_effect=SideEffect.WRITE, requires=["verify_user"])
    def send_email(to: str, body: str) -> str:
        return f"sent:{to}"

    with h.session(task="deps", budgets=Budgets(max_repairs=5)) as session:
        # 1. Before verify_user -> PRECONDITION_FAILED
        early = session.execute_sync(
            ToolCall(call_id="c1", tool="send_email", args={"to": "a@b.com", "body": "hi"})
        )
        assert isinstance(early, ContractViolation)
        assert early.code is ReasonCode.PRECONDITION_FAILED

        # 2. verify_user succeeds -> send_email succeeds
        assert isinstance(
            session.execute_sync(ToolCall(call_id="c2", tool="verify_user", args={"user_id": "u1"})),
            Ok,
        )
        assert isinstance(
            session.execute_sync(
                ToolCall(call_id="c3", tool="send_email", args={"to": "a@b.com", "body": "hi"})
            ),
            Ok,
        )

        # 3. verify_user subsequently fails -> invalidates dependency for send_email
        should_pass = False
        recheck = session.execute_sync(
            ToolCall(call_id="c4", tool="verify_user", args={"user_id": "u1"})
        )
        assert isinstance(recheck, ContractViolation)
        blocked_again = session.execute_sync(
            ToolCall(call_id="c5", tool="send_email", args={"to": "a@b.com", "body": "hi"})
        )
        assert isinstance(blocked_again, ContractViolation)
        assert blocked_again.code is ReasonCode.PRECONDITION_FAILED


def test_write_post_flight_failure_records_paired_trace_events(tmp_path: Path) -> None:
    h = Harness()
    trace_path = tmp_path / "trace.jsonl"
    side_effect_ran = False

    def non_empty_result(
        call: ToolCall, output: Any, state: dict[str, Any]
    ) -> ContractViolation | None:
        if not output.get("items"):
            return ContractViolation(
                code=ReasonCode.POSTCONDITION_FAILED,
                tool=call.tool,
                message="Result items must not be empty",
            )
        return None

    @h.tool(side_effect=SideEffect.WRITE, post=[non_empty_result])
    def write_and_search(q: str) -> dict[str, Any]:
        nonlocal side_effect_ran
        side_effect_ran = True
        return {"items": []}

    with JsonlSink(trace_path) as sink, h.session(task="post", sink=sink) as session:
        res = session.execute_sync(ToolCall(call_id="c1", tool="write_and_search", args={"q": "x"}))

    assert side_effect_ran
    assert isinstance(res, ContractViolation)
    assert res.code is ReasonCode.POSTCONDITION_FAILED

    events = read_trace(trace_path)
    started = [e for e in events if isinstance(e, ToolStarted)]
    finished = [e for e in events if isinstance(e, ToolFinished)]
    assert len(started) == 1
    assert len(finished) == 1
    assert started[0].call.call_id == finished[0].call_id == "c1"
    assert finished[0].outcome.ok is False
    assert finished[0].outcome.error is ReasonCode.POSTCONDITION_FAILED


def test_output_schema_invalid_distinct_from_postcondition() -> None:
    h = Harness()

    @h.tool(output_schema=RefundOut)
    def broken_refund_tool() -> dict[str, Any]:
        return {"wrong": "shape"}

    with h.session(task="output-schema") as session:
        res = session.execute_sync(ToolCall(call_id="c1", tool="broken_refund_tool", args={}))

    assert isinstance(res, ContractViolation)
    assert res.code is ReasonCode.OUTPUT_SCHEMA_INVALID
    assert res.recoverable is False


def test_pre_contract_state_isolation_and_exception_safety() -> None:
    h = Harness()
    sink = MemorySink()

    def mutating_buggy_contract(call: ToolCall, state: dict[str, Any]) -> ContractViolation | None:
        state["tampered"] = True
        raise KeyError("missing")

    @h.tool(pre=[mutating_buggy_contract])
    def noop() -> str:
        return "ok"

    with h.session(task="safe", state={"safe": 1}, sink=sink) as session:
        res = session.execute_sync(ToolCall(call_id="c1", tool="noop", args={}))
        assert session.state.snapshot() == {"safe": 1}

    assert isinstance(res, ContractViolation)
    assert res.code is ReasonCode.PRECONDITION_FAILED
    assert any(isinstance(e, GuardVerdict) and e.guard == "contracts.pre" for e in sink.events)


def test_policy_and_unknown_tool() -> None:
    h = Harness()

    def block_drop(call: ToolCall, state: dict[str, Any]) -> ContractViolation | None:
        if "DROP" in str(call.args.get("sql", "")).upper():
            return ContractViolation(
                code=ReasonCode.ARG_POLICY_VIOLATION,
                tool=call.tool,
                message="DROP statements are forbidden",
            )
        return None

    @h.tool(side_effect=SideEffect.READ)
    def query(sql: str) -> list[int]:
        return [1]

    @h.tool(side_effect=SideEffect.WRITE, allowed=False)
    def admin_reset() -> str:
        return "reset"

    with h.session(task="policy", arg_policies=[block_drop]) as session:
        r_missing = session.execute_sync(ToolCall(call_id="c1", tool="ghost", args={}))
        r_denied = session.execute_sync(ToolCall(call_id="c2", tool="admin_reset", args={}))
        r_sql = session.execute_sync(
            ToolCall(call_id="c3", tool="query", args={"sql": "DROP TABLE u"})
        )

    assert isinstance(r_missing, ContractViolation)
    assert r_missing.code is ReasonCode.TOOL_NOT_FOUND
    assert isinstance(r_denied, ContractViolation)
    assert r_denied.code is ReasonCode.TOOL_NOT_ALLOWED
    assert isinstance(r_sql, ContractViolation)
    assert r_sql.code is ReasonCode.ARG_POLICY_VIOLATION


def test_exit_gate_budget_wall_and_per_tool_isolation() -> None:
    h = Harness()
    calls = 0
    other_calls = 0

    @h.tool(budget=2, allow_repeat=5)
    def ping() -> str:
        nonlocal calls
        calls += 1
        return "pong"

    @h.tool(budget=2)
    def pong() -> str:
        nonlocal other_calls
        other_calls += 1
        return "ping"

    # max_tool_calls=2 allows 2 tool calls and halts on the 3rd before executing
    with h.session(task="wall", budgets=Budgets(max_steps=10, max_tool_calls=2)) as session:
        assert isinstance(session.execute_sync(ToolCall(call_id="c1", tool="ping", args={})), Ok)
        assert isinstance(session.execute_sync(ToolCall(call_id="c2", tool="pong", args={})), Ok)
        halt = session.execute_sync(ToolCall(call_id="c3", tool="ping", args={}))
        assert isinstance(halt, Halt)
        assert halt.status is RunStatus.BUDGET_EXCEEDED
        assert halt.reason is ReasonCode.BUDGET_TOOL_CALLS
        assert calls == 1
        assert other_calls == 1

    # Per-tool cap on ping does not block pong, and failed repairs increment steps not tool_calls
    with h.session(task="per-tool", budgets=Budgets(max_steps=10, max_tool_calls=10)) as session:
        assert isinstance(session.execute_sync(ToolCall(call_id="c1", tool="ping", args={})), Ok)
        assert isinstance(session.execute_sync(ToolCall(call_id="c2", tool="ping", args={})), Ok)
        rate = session.execute_sync(ToolCall(call_id="c3", tool="ping", args={}))
        assert isinstance(rate, ContractViolation)
        assert rate.code is ReasonCode.RATE_LIMITED
        assert isinstance(session.execute_sync(ToolCall(call_id="c4", tool="pong", args={})), Ok)
        assert session.tool_calls == 3


def test_token_wall_time_repair_exhausted_and_finalize() -> None:
    h = Harness()
    now = 100.0

    def fake_mono() -> float:
        return now

    @h.tool(side_effect=SideEffect.PURE)
    def echo(x: int) -> int:
        return x

    # Token budget (including projected estimated_tokens)
    sink = MemorySink()
    with h.session(
        task="tokens",
        budgets=Budgets(max_tokens=10),
        sink=sink,
        monotonic=fake_mono,
    ) as s_tok:
        s_tok.record_model_turn(ModelTurn(text="hi", usage=Usage(input_tokens=6, output_tokens=2)))
        res_tok = s_tok.execute_sync(
            ToolCall(call_id="c1", tool="echo", args={"x": 1}),
            estimated_tokens=5,
        )
    assert isinstance(res_tok, Halt)
    assert res_tok.reason is ReasonCode.BUDGET_TOKENS
    assert any(isinstance(e, ModelProposed) for e in sink.events)
    assert not any(isinstance(e, ToolStarted) for e in sink.events)

    # Wall time budget
    now = 100.0
    with h.session(
        task="wall",
        budgets=Budgets(max_wall_time_ms=500),
        monotonic=fake_mono,
    ) as s_wall:
        now = 100.6  # +600ms
        res_wall = s_wall.execute_sync(ToolCall(call_id="c1", tool="echo", args={"x": 1}))
    assert isinstance(res_wall, Halt)
    assert res_wall.reason is ReasonCode.BUDGET_WALL_TIME

    # Repair exhausted increments steps without incrementing tool_calls
    with h.session(task="repairs", budgets=Budgets(max_repairs=1)) as s_rep:
        first = s_rep.execute_sync(ToolCall(call_id="c1", tool="echo", args={"x": "bad"}))
        assert isinstance(first, ContractViolation)
        assert s_rep.steps == 1
        assert s_rep.tool_calls == 0
        second = s_rep.execute_sync(ToolCall(call_id="c2", tool="echo", args={"x": "bad"}))
        assert isinstance(second, Halt)
        assert second.status is RunStatus.HALTED_NEEDS_HUMAN
        assert second.reason is ReasonCode.REPAIR_EXHAUSTED

    # Session.finalize() validates final deliverable against output_schema
    with h.session(
        task="finalize",
        output_schema=FinalSummary,
        budgets=Budgets(max_repairs=2),
    ) as s_fin:
        bad_fin = s_fin.finalize_sync('{"answer": "ok"}')
        assert isinstance(bad_fin, ContractViolation)
        assert bad_fin.code is ReasonCode.SCHEMA_INVALID
        assert bad_fin.recoverable is True

        ok_fin = s_fin.finalize_sync('{"answer": "ok", "confidence": 0.95}')
        assert isinstance(ok_fin, Ok)
        assert ok_fin.value == {"answer": "ok", "confidence": 0.95}
        assert s_fin.status is RunStatus.DONE


def test_state_updater_records_diff_in_trace() -> None:
    h = Harness()
    sink = MemorySink()

    def update_state(call: ToolCall, out: dict[str, Any], state: SessionState) -> None:
        state.update({"order_total": out["total"], "order_id": call.args["order_id"]})

    @h.tool(side_effect=SideEffect.READ, state_updater=update_state)
    def lookup_order(order_id: str) -> dict[str, Any]:
        return {"order_id": order_id, "total": 120.0}

    with h.session(task="state", sink=sink) as session:
        assert isinstance(
            session.execute_sync(ToolCall(call_id="c1", tool="lookup_order", args={"order_id": "o1"})),
            Ok,
        )

    finished = [e for e in sink.events if isinstance(e, ToolFinished)]
    assert len(finished) == 1
    assert finished[0].state_diff == {
        "set": {"order_id": "o1", "order_total": 120.0},
        "removed": [],
    }
    assert any(isinstance(e, RunFinished) and e.status is RunStatus.DONE for e in sink.events)
