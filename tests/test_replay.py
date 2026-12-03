from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from harness import (
    ContractViolation,
    Harness,
    JsonlSink,
    MemorySink,
    Ok,
    ReasonCode,
    SessionState,
    SideEffect,
    ToolCall,
    read_trace,
)
from harness.cli.main import app
from harness.trace.events import ToolFinished
from harness.trace.replay import TraceReplayEngine


def test_replay_from_step_rebuilds_state_without_rerunning_prior_tools(tmp_path: Path) -> None:
    trace_path = tmp_path / "run_r1.jsonl"
    exec_counts = {"step0": 0, "step1": 0, "step2": 0}

    def build_harness() -> Harness:
        h = Harness()

        def upd0(call: ToolCall, out: int, state: SessionState) -> None:
            state.update({"a": out})

        def upd1(call: ToolCall, out: int, state: SessionState) -> None:
            state.update({"b": out})

        def upd2(call: ToolCall, out: int, state: SessionState) -> None:
            state.update({"c": state.get("a", 0) + state.get("b", 0) + out})

        @h.tool(side_effect=SideEffect.WRITE, state_updater=upd0)
        def step0(x: int) -> int:
            exec_counts["step0"] += 1
            return x * 10

        @h.tool(side_effect=SideEffect.WRITE, requires=["step0"], state_updater=upd1)
        def step1(y: int) -> int:
            exec_counts["step1"] += 1
            return y + 5

        @h.tool(side_effect=SideEffect.WRITE, requires=["step1"], state_updater=upd2)
        def step2(z: int) -> int:
            exec_counts["step2"] += 1
            return z

        return h

    h1 = build_harness()
    with JsonlSink(trace_path) as sink, h1.session(
        run_id="run_r1", initial_state={"seed": 1}, sink=sink
    ) as s1:
        assert isinstance(s1.execute_sync(ToolCall(call_id="c0", tool="step0", args={"x": 2})), Ok)
        assert isinstance(s1.execute_sync(ToolCall(call_id="c1", tool="step1", args={"y": 3})), Ok)
        assert isinstance(s1.execute_sync(ToolCall(call_id="c2", tool="step2", args={"z": 4})), Ok)
        expected_final_state = s1.state.snapshot()

    assert expected_final_state == {"seed": 1, "a": 20, "b": 8, "c": 32}
    assert exec_counts == {"step0": 1, "step1": 1, "step2": 1}

    # Replay from step 2: steps 0 & 1 come from trace (0 executions); step 2 executes live!
    exec_counts.update({"step0": 0, "step1": 0, "step2": 0})
    events = read_trace(trace_path)
    h2 = build_harness()
    engine = TraceReplayEngine(clock=lambda: 123.0)
    res = engine.replay_sync(events, from_step=2, registry=h2.registry)

    assert exec_counts == {"step0": 0, "step1": 0, "step2": 1}
    assert res.state_at_from_step == {"seed": 1, "a": 20, "b": 8}
    assert res.completed_tools_at_from_step == ("step0", "step1")
    assert res.final_state == {"seed": 1, "a": 20, "b": 8, "c": 32}
    assert [s.mode for s in res.steps] == [
        "REPLAYED_FROM_TRACE",
        "REPLAYED_FROM_TRACE",
        "LIVE_EXECUTION",
    ]


def test_replay_is_deterministic_and_preserves_taint_and_detects_tamper() -> None:
    h = Harness()
    sink = MemorySink()

    @h.tool(side_effect=SideEffect.READ)
    def fetch(url: str) -> str:
        return "untrusted"

    @h.tool(side_effect=SideEffect.WRITE)
    def send(msg: str) -> str:
        return msg

    with h.session(run_id="run_det", sink=sink) as session:
        assert isinstance(session.execute_sync(ToolCall(call_id="c0", tool="fetch", args={"url": "u"})), Ok)
        res_blocked = session.execute_sync(ToolCall(call_id="c1", tool="send", args={"msg": "hi"}))
        assert isinstance(res_blocked, ContractViolation)
        assert res_blocked.code is ReasonCode.TAINTED_WRITE_BLOCKED

    engine = TraceReplayEngine()
    r1 = engine.replay_sync(sink.events, from_step=1)
    r2 = engine.replay_sync(sink.events, from_step=1)

    assert r1.tainted_at_from_step is True
    assert [e.stable_dict() for e in r1.replayed_events] == [
        e.stable_dict() for e in r2.replayed_events
    ]

    # Tampered state_hash_after is caught
    tampered = list(sink.events)
    for idx, ev in enumerate(tampered):
        if isinstance(ev, ToolFinished):
            tampered[idx] = ev.model_copy(update={"state_hash_after": "0" * 64})
            break
    with pytest.raises(ValueError, match="State hash mismatch"):
        engine.replay_sync(tampered, from_step=1)


def test_cli_replay_command(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    h = Harness(trace_dir=trace_dir)

    def set_step(call: ToolCall, out: int, state: SessionState) -> None:
        state.update({call.args["k"]: out})

    @h.tool(side_effect=SideEffect.WRITE, state_updater=set_step)
    def record(k: str, v: int) -> int:
        return v

    with h.session(run_id="run_cli_replay", initial_state={"init": True}) as session:
        session.execute_sync(ToolCall(call_id="c0", tool="record", args={"k": "x", "v": 10}))
        session.execute_sync(ToolCall(call_id="c1", tool="record", args={"k": "y", "v": 20}))

    runner = CliRunner()
    res_json = runner.invoke(
        app,
        [
            "replay",
            "run_cli_replay",
            "--from-step",
            "1",
            "--trace-dir",
            str(trace_dir),
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert payload["state_at_from_step"] == {"init": True, "x": 10}
    assert payload["final_state"] == {"init": True, "x": 10, "y": 20}
    assert payload["steps"][0]["mode"] == "REPLAYED_FROM_TRACE"

    res_table = runner.invoke(
        app,
        ["replay", "run_cli_replay", "--from-step", "1", "--trace-dir", str(trace_dir)],
    )
    assert res_table.exit_code == 0
    assert "[REPLAYED FROM TRACE]" in res_table.output

    res_missing = runner.invoke(
        app,
        ["replay", "missing_run", "--trace-dir", str(trace_dir)],
    )
    assert res_missing.exit_code == 1
