from pathlib import Path

import pytest
from pydantic import ValidationError

from harness.core.models import (
    Budgets,
    ReasonCode,
    RunStatus,
    ToolCall,
    ToolOutcome,
    Usage,
    Verdict,
)
from harness.trace.events import (
    Event,
    GuardVerdict,
    ModelProposed,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolStarted,
    event_adapter,
)
from harness.trace.writer import JsonlSink, MemorySink, Tracer, read_trace


def _run(tracer: Tracer, *, call_id: str = "c1", latency_ms: float = 1.0) -> None:
    tracer.emit(
        RunStarted,
        task="demo",
        budgets=Budgets(),
        initial_state={"order_total": 120},
    )
    tracer.emit(
        ModelProposed,
        step=0,
        text='{"tool":"echo"}',
        usage=Usage(input_tokens=5),
        latency_ms=latency_ms,
    )
    tracer.emit(GuardVerdict, step=0, guard="schema", call_id=call_id, verdict=Verdict.allow())
    call = ToolCall(call_id=call_id, tool="echo", args={"x": 1})
    tracer.emit(ToolStarted, step=0, call=call)
    tracer.emit(
        ToolFinished,
        step=0,
        call_id=call_id,
        outcome=ToolOutcome(ok=True, output={"x": 1}),
        latency_ms=latency_ms,
    )
    tracer.emit(
        GuardVerdict,
        step=1,
        guard="budget",
        call_id=None,
        verdict=Verdict.reject(ReasonCode.BUDGET_STEPS, "too many"),
    )
    tracer.emit(
        RunFinished,
        status=RunStatus.ABORTED,
        reason=ReasonCode.BUDGET_STEPS,
        steps=1,
        total_tokens=5,
    )


def test_jsonl_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    with Tracer("r1", JsonlSink(path), clock=lambda: 0.0) as tracer:
        _run(tracer)

    events = read_trace(path)
    assert [e.seq for e in events] == list(range(7))
    assert isinstance(events[0], RunStarted)
    assert events[0].initial_state == {"order_total": 120}
    assert isinstance(events[-1], RunFinished)
    assert events[-1].status == RunStatus.ABORTED
    assert isinstance(events[-2], GuardVerdict)
    assert events[-2].verdict.reason == ReasonCode.BUDGET_STEPS


def test_read_trace_filters_by_run_id(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    with Tracer("r1", JsonlSink(path), clock=lambda: 0.0) as t1:
        _run(t1)
    with Tracer("r2", JsonlSink(path), clock=lambda: 0.0) as t2:
        _run(t2)

    assert len(read_trace(path)) == 14
    r2_events = read_trace(path, run_id="r2")
    assert len(r2_events) == 7
    assert all(e.run_id == "r2" for e in r2_events)


def test_traces_are_reproducible_across_runs_latency_and_ids() -> None:
    a, b = MemorySink(), MemorySink()
    _run(Tracer("run-alpha", a, clock=lambda: 1.0), call_id="call-111", latency_ms=2.5)
    _run(Tracer("run-beta", b, clock=lambda: 999.0), call_id="call-999", latency_ms=42.0)
    assert [e.stable_dict() for e in a.events] == [e.stable_dict() for e in b.events]


def test_unknown_event_type_rejected() -> None:
    with pytest.raises(ValidationError):
        event_adapter.validate_python({"type": "nope", "run_id": "r", "seq": 0, "ts": 0})


def test_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        ToolCall(call_id="c", tool="t", args={}, surprise=1)  # type: ignore[call-arg]


def test_trace_rejects_nan_and_invalid_run_finished() -> None:
    tracer = Tracer("r", MemorySink(), clock=lambda: 0.0)
    with pytest.raises(ValidationError):
        tracer.emit(RunStarted, task="t", budgets=Budgets(), initial_state={"x": float("nan")})
    with pytest.raises(ValidationError):
        tracer.emit(
            ToolFinished,
            step=0,
            call_id="c1",
            outcome=ToolOutcome(ok=True),
            state_diff={"set": {"x": float("nan")}, "removed": []},
        )
    with pytest.raises(ValidationError):
        tracer.emit(RunFinished, status=RunStatus.RUNNING, steps=0, total_tokens=0)
    with pytest.raises(ValidationError):
        tracer.emit(
            RunFinished,
            status=RunStatus.DONE,
            reason=ReasonCode.BUDGET_STEPS,
            steps=0,
            total_tokens=0,
        )


def test_tracer_resume_and_sink_failure_seq(tmp_path: Path) -> None:
    path = tmp_path / "resume.jsonl"
    with Tracer("r1", JsonlSink(path), clock=lambda: 0.0) as t1:
        t1.emit(RunStarted, task="demo", budgets=Budgets())
        t1.emit(GuardVerdict, step=0, guard="schema", call_id=None, verdict=Verdict.allow())

    prior = read_trace(path, run_id="r1")
    with Tracer.resume("r1", JsonlSink(path), prior, clock=lambda: 1.0) as t2:
        t2.emit(RunFinished, status=RunStatus.DONE, steps=1, total_tokens=0)

    all_events = read_trace(path, run_id="r1")
    assert [e.seq for e in all_events] == [0, 1, 2]


def test_sink_failure_does_not_burn_seq() -> None:
    class FlakySink:
        def __init__(self) -> None:
            self.fail = True
            self.events: list[Event] = []

        def write(self, event: Event) -> None:
            if self.fail:
                raise OSError("disk full")
            self.events.append(event)

        def close(self) -> None:
            pass

    sink = FlakySink()
    tracer = Tracer("r1", sink, clock=lambda: 0.0)
    with pytest.raises(OSError):
        tracer.emit(RunStarted, task="demo", budgets=Budgets())
    sink.fail = False
    ev = tracer.emit(RunStarted, task="demo", budgets=Budgets())
    assert ev.seq == 0


def test_torn_tail_tolerated_but_mid_corruption_fails(tmp_path: Path) -> None:
    path = tmp_path / "torn.jsonl"
    with Tracer("r1", JsonlSink(path), clock=lambda: 0.0) as tracer:
        tracer.emit(RunStarted, task="demo", budgets=Budgets())
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"type":"run_finished","run_id":"r1"')  # crash mid-write

    events = read_trace(path)
    assert len(events) == 1
    assert isinstance(events[0], RunStarted)

    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n" + events[0].model_dump_json() + "\n")
    with pytest.raises(ValidationError):
        read_trace(path)


def test_jsonl_handles_bytes_and_surrogate_outputs(tmp_path: Path) -> None:
    path = tmp_path / "weird.jsonl"
    with Tracer("r1", JsonlSink(path), clock=lambda: 0.0) as tracer:
        tracer.emit(
            ToolFinished,
            step=0,
            call_id="c1",
            outcome=ToolOutcome(ok=True, output={"raw": b"\xff\xfe", "txt": "ok\ud800"}),
        )
        tracer.emit(
            RunFinished,
            status=RunStatus.DONE,
            steps=1,
            total_tokens=0,
            final_output=b"\x80abc",
        )

    events = read_trace(path)
    assert len(events) == 2
    assert isinstance(events[0], ToolFinished)
    assert isinstance(events[1], RunFinished)


def test_memory_sink_isolates_and_for_run_prevents_traversal(tmp_path: Path) -> None:
    sink = MemorySink()
    tracer = Tracer("r1", sink, clock=lambda: 0.0)
    args = {"nested": [1]}
    ev = tracer.emit(ToolStarted, step=0, call=ToolCall(call_id="c1", tool="echo", args=args))
    ev.call.args["nested"].append(99)
    stored = sink.events[0]
    assert isinstance(stored, ToolStarted)
    assert stored.call.args["nested"] == [1]

    with pytest.raises(ValueError, match="Unsafe run_id"):
        JsonlSink.for_run(tmp_path, "../escape")
