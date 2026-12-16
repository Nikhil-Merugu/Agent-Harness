"""Deterministic time-travel trace replay using `apply_diff` and recorded snapshots."""
from __future__ import annotations

import copy
import functools
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import anyio

from harness.core.models import RunStatus
from harness.core.state import apply_diff, state_hash
from harness.guards.cycle import CycleDetector
from harness.trace.events import (
    Event,
    GuardVerdict,
    ModelProposed,
    RunFinished,
    RunStarted,
    TaintDeclassified,
    ToolFinished,
    ToolStarted,
)
from harness.trace.writer import MemorySink, Tracer, TraceSink

if TYPE_CHECKING:
    from harness.tools.registry import ToolRegistry


@dataclass(frozen=True)
class ReplayStep:
    step: int
    tool: str | None
    call_id: str | None
    args: dict[str, Any] | None
    outcome_ok: bool | None
    state_diff: dict[str, Any]
    mode: Literal["REPLAYED_FROM_TRACE", "LIVE_EXECUTION"]
    cache_hit: bool = False
    is_tainted: bool = False


@dataclass(frozen=True)
class ReplayResult:
    run_id: str
    from_step: int
    state_at_from_step: dict[str, Any]
    state_hash_at_from_step: str
    tainted_at_from_step: bool
    completed_tools_at_from_step: tuple[str, ...]
    steps: list[ReplayStep]
    replayed_events: list[Event]
    final_state: dict[str, Any]
    final_status: str


def _clone_event_with_seq(
    tracer: Tracer, mem_sink: MemorySink, extra_sink: TraceSink | None, ev: Event
) -> Event:
    data = ev.model_dump(mode="python")
    data.pop("run_id", None)
    data.pop("seq", None)
    data.pop("ts", None)
    data.pop("type", None)
    emitted = tracer.emit(type(ev), **data)
    if extra_sink is not None:
        extra_sink.write(emitted)
    return emitted


def _apply_declassification_state(
    ev: TaintDeclassified,
    *,
    is_tainted: bool,
    declassified_tools: set[str],
    declassified_call_ids: set[str],
) -> bool:
    if ev.scope == "session":
        declassified_tools.clear()
        declassified_call_ids.clear()
        return False
    if ev.scope == "tool":
        declassified_tools.update(ev.allowed_tools)
    elif ev.scope == "call":
        declassified_call_ids.update(ev.allowed_call_ids)
    return is_tainted


class TraceReplayEngine:
    """Rebuilds state at `--from-step N` via `apply_diff` without re-running prior tools."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock

    async def replay(
        self,
        events: Sequence[Event],
        *,
        from_step: int = 0,
        registry: ToolRegistry | None = None,
        sink: TraceSink | None = None,
    ) -> ReplayResult:
        if from_step < 0:
            raise ValueError(f"from_step must be >= 0, got {from_step}")
        if not events:
            raise ValueError("Cannot replay an empty trace")

        first = events[0]
        if not isinstance(first, RunStarted):
            raise TypeError(f"Trace must start with RunStarted, got {type(first).__name__}")

        mem_sink = MemorySink()
        tracer = Tracer(first.run_id, mem_sink, clock=self._clock)

        _clone_event_with_seq(tracer, mem_sink, sink, first)
        state: dict[str, Any] = copy.deepcopy(first.initial_state)
        completed_tools: set[str] = set()
        per_tool_calls: dict[str, int] = {}
        cycle_counts: dict[str, int] = {}
        is_tainted = False
        declassified_tools: set[str] = set()
        declassified_call_ids: set[str] = set()
        total_tokens = 0
        tool_calls = 0

        # Group step-scoped events in chronological order (flattening multi-turn resets)
        started_by_step: dict[int, ToolStarted] = {}
        finished_by_step: dict[int, ToolFinished] = {}
        step_events: dict[int, list[Event]] = {}
        run_finished_ev: RunFinished | None = None
        max_step = -1
        turn_offset = 0

        for ev in events[1:]:
            if isinstance(ev, RunStarted):
                raise TypeError("Unexpected duplicate RunStarted event in trace")
            if isinstance(ev, RunFinished):
                run_finished_ev = ev
                continue
            if isinstance(ev, GuardVerdict) and ev.guard == "turn.continue":
                turn_offset = max_step + 1
            step_num = turn_offset + ev.step
            max_step = max(max_step, step_num)
            step_events.setdefault(step_num, []).append(ev)
            if isinstance(ev, ToolStarted):
                started_by_step[step_num] = ev
            elif isinstance(ev, ToolFinished):
                finished_by_step[step_num] = ev
            if isinstance(ev, ModelProposed):
                total_tokens += ev.usage.total

        replay_steps: list[ReplayStep] = []
        state_at_from_step = copy.deepcopy(state)
        tainted_at_from_step = is_tainted
        completed_at_from_step: set[str] = set()

        # Phase A: Deterministically replay steps < from_step from recorded snapshots
        for step_num in range(min(from_step, max_step + 1)):
            for ev in step_events.get(step_num, ()):
                _clone_event_with_seq(tracer, mem_sink, sink, ev)
                if isinstance(ev, TaintDeclassified):
                    is_tainted = _apply_declassification_state(
                        ev,
                        is_tainted=is_tainted,
                        declassified_tools=declassified_tools,
                        declassified_call_ids=declassified_call_ids,
                    )

            started = started_by_step.get(step_num)
            finished = finished_by_step.get(step_num)
            if started is not None and finished is not None:
                tool_name = started.call.tool
                tool_calls += 1
                per_tool_calls[tool_name] = per_tool_calls.get(tool_name, 0) + 1
                version = "1"
                if registry is not None and (spec := registry.get(tool_name)) is not None:
                    version = spec.version
                loop_key = CycleDetector.key(tool_name, started.call.args, state, version)
                cycle_counts[loop_key] = cycle_counts.get(loop_key, 0) + 1

                if finished.state_diff:
                    state = apply_diff(state, finished.state_diff)
                if (
                    finished.state_hash_after is not None
                    and state_hash(state) != finished.state_hash_after
                ):
                    raise ValueError(
                        f"State hash mismatch at step {step_num} during replay"
                    )
                if finished.outcome.ok:
                    completed_tools.add(tool_name)
                else:
                    completed_tools.discard(tool_name)
                if finished.is_tainted:
                    is_tainted = True

                replay_steps.append(
                    ReplayStep(
                        step=step_num,
                        tool=tool_name,
                        call_id=started.call.call_id,
                        args=copy.deepcopy(started.call.args),
                        outcome_ok=finished.outcome.ok,
                        state_diff=copy.deepcopy(finished.state_diff),
                        mode="REPLAYED_FROM_TRACE",
                        cache_hit=finished.cache_hit,
                        is_tainted=is_tainted,
                    )
                )

        state_at_from_step = copy.deepcopy(state)
        state_hash_at_from_step = state_hash(state_at_from_step)
        tainted_at_from_step = is_tainted
        completed_at_from_step = set(completed_tools)

        # Phase B: Steps >= from_step (live re-execution if registry provided, else trace replay)
        final_status = run_finished_ev.status.value if run_finished_ev else RunStatus.DONE.value
        if registry is not None and from_step <= max_step:
            breaker_state: dict[str, dict[str, Any]] = {}
            checkpoint: dict[str, Any] = {
                "checkpoint_version": 1,
                "run_id": first.run_id,
                "status": RunStatus.HALTED_NEEDS_HUMAN.value,
                "reason": "LOOP_DETECTED",
                "step": from_step,
                "tool_calls": tool_calls,
                "total_tokens": total_tokens,
                "repairs": 0,
                "per_tool_calls": per_tool_calls,
                "completed_tools": sorted(completed_tools),
                "budgets": first.budgets.model_dump(mode="json"),
                "is_tainted": is_tainted,
                "taint_sources": ["trace_replay"] if is_tainted else [],
                "declassified_tools": sorted(declassified_tools),
                "declassified_call_ids": sorted(declassified_call_ids),
                "cycle_counts": cycle_counts,
                "breaker": breaker_state,
                "next_seq": tracer.seq,
                "elapsed_ms": 0.0,
                "state": state_at_from_step,
            }
            live_sink = MemorySink()
            from harness.core.session import Session

            session = Session.from_checkpoint(
                registry,
                checkpoint,
                task=first.task,
                sink=live_sink,
                clock=self._clock,
            )
            # Clear the synthetic "resume" verdict from live_sink or forward new events
            live_sink.events.clear()

            for step_num in range(from_step, max_step + 1):
                for ev in step_events.get(step_num, ()):
                    if isinstance(ev, TaintDeclassified):
                        if ev.scope == "session":
                            session._is_tainted = False
                            session._taint_sources = []
                            session._declassified_tools.clear()
                            session._declassified_call_ids.clear()
                        elif ev.scope == "tool":
                            session._declassified_tools.update(ev.allowed_tools)
                        elif ev.scope == "call":
                            session._declassified_call_ids.update(ev.allowed_call_ids)
                        _clone_event_with_seq(tracer, mem_sink, sink, ev)
                started = started_by_step.get(step_num)
                if started is None:
                    continue
                await session.execute(started.call)
                fin = next(
                    (e for e in reversed(live_sink.events) if isinstance(e, ToolFinished)),
                    None,
                )
                replay_steps.append(
                    ReplayStep(
                        step=step_num,
                        tool=started.call.tool,
                        call_id=started.call.call_id,
                        args=copy.deepcopy(started.call.args),
                        outcome_ok=fin.outcome.ok if fin is not None else None,
                        state_diff=fin.state_diff if fin is not None else {},
                        mode="LIVE_EXECUTION",
                        cache_hit=fin.cache_hit if fin is not None else False,
                        is_tainted=session.is_tainted,
                    )
                )
                for lev in live_sink.events:
                    _clone_event_with_seq(tracer, mem_sink, sink, lev)
                live_sink.events.clear()

            if session.status is RunStatus.RUNNING:
                fin_ev = session.finish()
                _clone_event_with_seq(tracer, mem_sink, sink, fin_ev)
            state = session.state.snapshot()
            final_status = session.status.value
        else:
            for step_num in range(from_step, max_step + 1):
                for ev in step_events.get(step_num, ()):
                    _clone_event_with_seq(tracer, mem_sink, sink, ev)
                    if isinstance(ev, TaintDeclassified):
                        is_tainted = _apply_declassification_state(
                            ev,
                            is_tainted=is_tainted,
                            declassified_tools=declassified_tools,
                            declassified_call_ids=declassified_call_ids,
                        )
                started = started_by_step.get(step_num)
                finished = finished_by_step.get(step_num)
                if started is not None and finished is not None:
                    if finished.state_diff:
                        state = apply_diff(state, finished.state_diff)
                    if finished.is_tainted:
                        is_tainted = True
                    replay_steps.append(
                        ReplayStep(
                            step=step_num,
                            tool=started.call.tool,
                            call_id=started.call.call_id,
                            args=copy.deepcopy(started.call.args),
                            outcome_ok=finished.outcome.ok,
                            state_diff=copy.deepcopy(finished.state_diff),
                            mode="REPLAYED_FROM_TRACE",
                            cache_hit=finished.cache_hit,
                            is_tainted=is_tainted,
                        )
                    )
            if run_finished_ev is not None:
                _clone_event_with_seq(tracer, mem_sink, sink, run_finished_ev)

        return ReplayResult(
            run_id=first.run_id,
            from_step=from_step,
            state_at_from_step=state_at_from_step,
            state_hash_at_from_step=state_hash_at_from_step,
            tainted_at_from_step=tainted_at_from_step,
            completed_tools_at_from_step=tuple(sorted(completed_at_from_step)),
            steps=replay_steps,
            replayed_events=list(mem_sink.events),
            final_state=state,
            final_status=final_status,
        )

    def replay_sync(
        self,
        events: Sequence[Event],
        *,
        from_step: int = 0,
        registry: ToolRegistry | None = None,
        sink: TraceSink | None = None,
    ) -> ReplayResult:
        return anyio.run(
            functools.partial(
                self.replay,
                events,
                from_step=from_step,
                registry=registry,
                sink=sink,
            )
        )
