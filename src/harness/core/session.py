"""Session runtime: the deterministic CPU around the caller's agent loop."""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import functools
import json
import threading
import time
import uuid
from collections.abc import Callable, Coroutine, Sequence
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, Self, TypeVar, cast, overload

import anyio
import anyio.from_thread
from pydantic import BaseModel, ValidationError

from harness.core.hashing import args_hash, strict_json_loads
from harness.core.models import (
    Budgets,
    Checkpoint,
    ContractViolation,
    ExecuteResult,
    ExecutionMode,
    Halt,
    ModelTurn,
    Ok,
    ReasonCode,
    RunStatus,
    SideEffect,
    ToolCall,
    ToolOutcome,
    Verdict,
    VerdictKind,
    _validate_identifier,
)
from harness.core.state import SessionState, state_diff
from harness.guards.base import GuardContext
from harness.guards.breaker import BreakerState, CircuitBreaker
from harness.guards.budget import BudgetGuard
from harness.guards.contracts import PostContractGuard, PreContractGuard
from harness.guards.cycle import CycleDetector
from harness.guards.policy import ArgPolicyFn, PolicyGuard
from harness.guards.schema import (
    SchemaGuard,
    _format_validation_error,
    parse_tool_call,
    validate_tool_args,
)
from harness.guards.taint import (
    SecurityIncidentLogger,
    TaintGuard,
    TaintIncident,
    detect_injection_signals,
    detect_json_structure_drift,
    detect_shell_metacharacters,
)
from harness.telemetry import HarnessSpan, baggage_scope, start_span
from harness.tools.decorator import (
    get_active_session,
    reset_active_session,
    set_active_session,
    tool,
)
from harness.tools.executor import ToolExecutor
from harness.tools.registry import (
    PostContractFn,
    PreContractFn,
    StateUpdaterFn,
    ToolRegistry,
)
from harness.trace.events import (
    Event,
    GuardVerdict,
    MemoryRetrieved,
    ModelProposed,
    RunFinished,
    RunStarted,
    TaintDeclassified,
    ToolFinished,
    ToolStarted,
    TraceSpanCompleted,
)
from harness.trace.writer import (
    AsyncJsonlSink,
    JsonlSink,
    MemorySink,
    TraceDeadLetterQueue,
    Tracer,
    TraceSink,
)

_HALT_BUDGET_REASONS = frozenset({
    ReasonCode.BUDGET_STEPS,
    ReasonCode.BUDGET_TOKENS,
    ReasonCode.BUDGET_WALL_TIME,
    ReasonCode.BUDGET_TOOL_CALLS,
})

_RESUMABLE_STATUSES = frozenset({
    RunStatus.HALTED_NEEDS_HUMAN.value,
    RunStatus.BUDGET_EXCEEDED.value,
})

_T = TypeVar("_T")
if TYPE_CHECKING:
    from harness.approvals.manager import ApprovalWorkflowManager
    from harness.approvals.models import ApprovalCheckpoint, ApprovalDecision
    from harness.cache import CacheBackend
    from harness.config import Settings
    from harness.plugins.base import PluginRegistry
    from harness.plugins.config import PluginManager
    from harness.plugins.executors import ToolExecutorPlugin
    from harness.plugins.guards import GuardPlugin
    from harness.plugins.memory import MemoryPlugin
    from harness.skills.loader import SkillDefinition
    from harness.studio.observability import HarnessMetrics
    from harness.tools.registry import ToolSpec


GoalCheckFn = Callable[[Any, dict[str, Any]], ContractViolation | str | None]


_F = TypeVar("_F", bound=Callable[..., Any])


def _run_coro_sync(fn: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
    """Run an async Session method from synchronous code or an anyio worker thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        try:
            return anyio.from_thread.run(fn)
        except RuntimeError:
            return anyio.run(fn)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(anyio.run, fn).result()


class TraceSpanContext:
    """Async context manager recording latency, outcome, & attributes as a trace span."""

    def __init__(
        self,
        span_name: str,
        *,
        attributes: dict[str, Any] | None = None,
        session: Session | None = None,
        harness: Harness | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.span_name = span_name
        self.attributes: dict[str, Any] = dict(attributes or {})
        self._session = session
        self._harness = harness
        self._monotonic = monotonic
        self._start = 0.0
        self.latency_ms: float = 0.0
        self.outcome: Literal["ok", "error"] = "ok"
        self.error: str | None = None
        self.event: TraceSpanCompleted | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    async def __aenter__(self) -> Self:
        self._start = self._monotonic()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.latency_ms = max(0.0, (self._monotonic() - self._start) * 1000.0)
        if exc_type is not None:
            self.outcome = "error"
            self.error = f"{exc_type.__name__}: {exc_val}"
        else:
            self.outcome = "ok"
            self.error = None

        sess = self._session or get_active_session()
        if sess is not None:
            self.event = sess._tracer.emit(
                TraceSpanCompleted,
                step=sess._steps,
                span_name=self.span_name,
                outcome=self.outcome,
                latency_ms=self.latency_ms,
                attributes=dict(self.attributes),
                error=self.error,
            )
            return

        if self._harness is not None:
            run_id = "harness_spans"
            seq = len(self._harness.recorded_spans)
            ev = TraceSpanCompleted(
                run_id=run_id,
                seq=seq,
                ts=time.time(),
                step=0,
                span_name=self.span_name,
                outcome=self.outcome,
                latency_ms=self.latency_ms,
                attributes=dict(self.attributes),
                error=self.error,
            )
            self._harness.recorded_spans.append(ev)
            self.event = ev
            if (
                self._harness.plugin_manager is not None
                and self._harness.plugin_manager.trace_multiplexer is not None
            ):
                await self._harness.plugin_manager.trace_multiplexer.emit(ev)


class Session:
    """Executes tool proposals through ordered deterministic guards and writes a trace."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        task: str = "",
        run_id: str | None = None,
        budgets: Budgets | None = None,
        state: SessionState | dict[str, Any] | None = None,
        initial_state: SessionState | dict[str, Any] | None = None,
        output_schema: type[BaseModel] | None = None,
        sink: TraceSink | None = None,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        allowed_tools: Sequence[str] | None = None,
        denied_tools: Sequence[str] = (),
        arg_policies: Sequence[ArgPolicyFn] = (),
        executor: ToolExecutor | None = None,
        cache: CacheBackend | None = None,
        default_read_ttl_seconds: int | None = None,
        cache_clock_ms: Callable[[], int] | None = None,
        breaker_threshold: int = 3,
        breaker_cooldown_ms: int = 30_000,
        halt_on_circuit_open: bool = True,
        halt_on_tainted_write: bool = False,
        taint_all_reads: bool = False,
        heuristic_taint: bool = True,
        block_heuristic_shell_writes: bool = False,
        security_log_path: str | Path | None = None,
        on_tainted_write_blocked: Callable[[TaintIncident], Any] | None = None,
        metrics: HarnessMetrics | None = None,
        user_id: str | None = None,
        tainted: bool = False,
        taint_sources: Sequence[str] = (),
        declassified_tools: Sequence[str] = (),
        declassified_call_ids: Sequence[str] = (),
        mode: ExecutionMode | str = ExecutionMode.AUTONOMOUS,
        approved_call_id: str | None = None,
        parent_run_id: str | None = None,
        spawn_depth: int = 0,
        skill: SkillDefinition | None = None,
        goal_check: GoalCheckFn | None = None,
        dlq: TraceDeadLetterQueue | Path | str | None = None,
        plugin_registry: PluginRegistry | None = None,
        executor_plugin: ToolExecutorPlugin | None = None,
        tool_executors: dict[str, ToolExecutorPlugin] | None = None,
        guard_plugins: Sequence[GuardPlugin] | None = None,
        memory_plugin: MemoryPlugin | None = None,
        _start_seq: int = 0,
        _emit_run_started: bool = True,
        _prior_elapsed_ms: float = 0.0,
        _owns_sink: bool | None = None,
    ) -> None:
        if state is not None and initial_state is not None:
            raise ValueError("Pass either 'state' or 'initial_state', not both")
        resolved_state = initial_state if initial_state is not None else state

        resolved_run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        _validate_identifier(resolved_run_id)

        self.run_id = resolved_run_id
        if parent_run_id is not None:
            _validate_identifier(parent_run_id)
        self.parent_run_id = parent_run_id
        self.spawn_depth = max(0, spawn_depth)
        self.user_id = user_id
        self.registry = registry
        self.task = task
        self.budgets = budgets or Budgets()
        self.state = (
            resolved_state if isinstance(resolved_state, SessionState) else SessionState(resolved_state)
        )
        self.output_schema = output_schema
        self.sink: TraceSink = sink if sink is not None else MemorySink()
        self._owns_sink = (sink is None) if _owns_sink is None else _owns_sink
        self._monotonic = monotonic
        self._start_monotonic = monotonic()
        self._prior_elapsed_ms = max(0.0, _prior_elapsed_ms)
        self._tracer = Tracer(resolved_run_id, self.sink, clock=clock, start_seq=_start_seq, dlq=dlq)

        self._status = RunStatus.RUNNING
        self._turn = 1
        self._steps = 0
        self._tool_calls = 0
        self._total_tokens = 0
        self._cost_usd = 0.0
        self._repairs = 0
        self._per_tool_calls: dict[str, int] = {}
        self._completed_tools: set[str] = set()
        self._last_halt: Halt | None = None
        self._last_checkpoint: dict[str, Any] | None = None
        self._mem0_context: list[dict[str, Any]] = []

        self._is_tainted = bool(tainted)
        self._taint_sources: list[str] = list(dict.fromkeys(taint_sources))
        self._declassified_tools: set[str] = {
            _validate_identifier(t) for t in declassified_tools
        }
        self._declassified_call_ids: set[str] = {
            _validate_identifier(cid) for cid in declassified_call_ids
        }
        self._taint_all_reads = taint_all_reads
        self._halt_on_circuit_open = halt_on_circuit_open
        self._halt_on_tainted_write = halt_on_tainted_write
        self._heuristic_taint = bool(heuristic_taint)
        self._block_heuristic_shell_writes = bool(block_heuristic_shell_writes)
        self._on_tainted_write_blocked = on_tainted_write_blocked
        self._observed_read_schemas: dict[str, set[tuple[str, ...]]] = {}
        self._heuristic_signals: list[str] = []
        self._incident_logger = SecurityIncidentLogger(
            security_log_path, optional_disk=security_log_path is None
        )
        self._metrics = metrics
        self._budget_lock = threading.Lock()
        self._reserved_steps = 0
        self._reserved_tool_calls = 0
        self._reserved_tokens = 0
        self._reserved_cost_usd = 0.0
        self._executing_depth = 0
        self._pending_budget_halt: tuple[ReasonCode, str] | None = None

        self._allowed_tools = frozenset(allowed_tools) if allowed_tools is not None else None
        self._denied_tools = frozenset(denied_tools)
        self._schema_guard = SchemaGuard()
        self._pre_guard = PreContractGuard()
        self._post_guard = PostContractGuard()
        self._policy_guard = PolicyGuard(arg_policies)
        self._taint_guard = TaintGuard()
        self._budget_guard = BudgetGuard()
        self._cycle_detector = CycleDetector()
        self._breaker = CircuitBreaker(
            failure_threshold=breaker_threshold,
            cooldown_ms=breaker_cooldown_ms,
            monotonic=monotonic,
        )
        self._executor = executor or ToolExecutor(monotonic=monotonic)
        self._plugin_registry = plugin_registry
        self._tool_executors: dict[str, ToolExecutorPlugin] = dict(tool_executors or {})
        self._executor_plugin = executor_plugin
        self._guard_plugins: list[GuardPlugin] | None = (
            list(guard_plugins) if guard_plugins is not None else None
        )
        self._memory_plugin = memory_plugin
        if self._plugin_registry is not None:
            from harness.plugins.base import PluginType
            from harness.plugins.executors import ToolExecutorPlugin as _TEP
            from harness.plugins.memory import MemoryPlugin as _MP

            if self._executor_plugin is None:
                for p in self._plugin_registry.list(PluginType.EXECUTOR, enabled_only=True):
                    if isinstance(p, _TEP):
                        self._executor_plugin = p
                        break
            if self._memory_plugin is None:
                for p in self._plugin_registry.list(PluginType.MEMORY, enabled_only=True):
                    if isinstance(p, _MP):
                        self._memory_plugin = p
                        break
        self._cache = cache
        self._default_read_ttl_seconds = default_read_ttl_seconds
        backend_clock_ms = getattr(cache, "_clock_ms", None) if cache is not None else None
        resolved_clock_ms: Callable[[], int]
        if cache_clock_ms is not None:
            resolved_clock_ms = cache_clock_ms
        elif callable(backend_clock_ms):
            resolved_clock_ms = backend_clock_ms
        else:
            def _default_clock_ms() -> int:
                return int(clock() * 1000)

            resolved_clock_ms = _default_clock_ms
        self._cache_clock_ms = resolved_clock_ms
        self._session_token: Any = None
        self._close_hooks: list[Callable[[], Any]] = []
        self._active_skill: SkillDefinition | None = None
        self._goal_check: GoalCheckFn | None = goal_check
        self._mode = ExecutionMode(mode)
        self._pending_call: dict[str, Any] | None = None
        self._approved_call_ids: set[str] = {approved_call_id} if approved_call_id else set()
        self._baggage_ctx: contextlib.AbstractContextManager[Any] | None = baggage_scope(
            session_id=resolved_run_id, user_id=user_id
        )
        self._baggage_ctx.__enter__()
        span_attrs: dict[str, Any] = {
            "run_id": resolved_run_id,
            "task": self.task,
            "mode": self._mode.value,
        }
        if user_id is not None:
            span_attrs["user_id"] = user_id
        if parent_run_id is not None:
            span_attrs["parent_run_id"] = parent_run_id
        self._otel_span: HarnessSpan | None = start_span(
            "session.run",
            component="session",
            attributes=span_attrs,
        ).begin()

        if _emit_run_started:
            self._tracer.emit(
                RunStarted,
                task=self.task,
                budgets=self.budgets,
                initial_state=self.state.snapshot(),
                parent_run_id=self.parent_run_id,
            )

        if skill is not None:
            self.activate_skill(skill)

    @classmethod
    def _parse_checkpoint(cls, checkpoint: dict[str, Any] | str | Checkpoint) -> Checkpoint:
        if isinstance(checkpoint, Checkpoint):
            return checkpoint
        if isinstance(checkpoint, str):
            return Checkpoint.model_validate_json(checkpoint)
        return Checkpoint.model_validate(checkpoint)

    @classmethod
    def _restore_from_checkpoint(
        cls,
        registry: ToolRegistry,
        cp: Checkpoint,
        *,
        task: str = "",
        budgets: Budgets | None = None,
        budget_override: Budgets | None = None,
        output_schema: type[BaseModel] | None = None,
        sink: TraceSink | None = None,
        prior_events: Sequence[Event] | None = None,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        allowed_tools: Sequence[str] | None = None,
        denied_tools: Sequence[str] = (),
        arg_policies: Sequence[ArgPolicyFn] = (),
        executor: ToolExecutor | None = None,
        cache: CacheBackend | None = None,
        default_read_ttl_seconds: int | None = None,
        cache_clock_ms: Callable[[], int] | None = None,
        breaker_threshold: int = 3,
        breaker_cooldown_ms: int = 30_000,
        halt_on_circuit_open: bool = True,
        halt_on_tainted_write: bool = False,
        taint_all_reads: bool = False,
        heuristic_taint: bool = True,
        block_heuristic_shell_writes: bool = False,
        security_log_path: str | Path | None = None,
        on_tainted_write_blocked: Callable[[TaintIncident], Any] | None = None,
        metrics: HarnessMetrics | None = None,
        clear_taint: bool = False,
        reset_steps: bool = False,
        reset_repairs: bool = False,
        reset_cycles: bool = False,
        reset_tool_calls: bool = False,
        reset_elapsed_ms: bool = False,
        state_update: dict[str, Any] | None = None,
        state_patch: dict[str, Any] | None = None,
        mode: ExecutionMode | str | None = None,
        approved_call_id: str | None = None,
        turn_override: int | None = None,
        mem0_context: Sequence[dict[str, Any]] | None = None,
        _owns_sink: bool | None = None,
    ) -> Session:
        if budgets is not None and budget_override is not None:
            raise ValueError("Pass either 'budgets' or 'budget_override', not both")
        if state_update is not None and state_patch is not None:
            raise ValueError("Pass either 'state' or 'state_patch', not both")

        effective_budgets = budget_override if budget_override is not None else budgets
        restored_budgets = effective_budgets or cp.budgets
        effective_state_update = state_patch if state_patch is not None else state_update
        if prior_events is not None:
            start_seq = max((e.seq for e in prior_events if e.run_id == cp.run_id), default=-1) + 1
        else:
            start_seq = cp.next_seq

        tainted = False if clear_taint else cp.is_tainted
        taint_sources = [] if clear_taint else list(cp.taint_sources)
        declassified_tools = () if clear_taint else tuple(cp.declassified_tools)
        declassified_call_ids = () if clear_taint else tuple(cp.declassified_call_ids)

        session = cls(
            registry,
            task=task,
            run_id=cp.run_id,
            budgets=restored_budgets,
            state=dict(cp.state),
            output_schema=output_schema,
            sink=sink,
            clock=clock,
            monotonic=monotonic,
            allowed_tools=allowed_tools,
            denied_tools=denied_tools,
            arg_policies=arg_policies,
            executor=executor,
            cache=cache,
            default_read_ttl_seconds=default_read_ttl_seconds,
            cache_clock_ms=cache_clock_ms,
            breaker_threshold=breaker_threshold,
            breaker_cooldown_ms=breaker_cooldown_ms,
            halt_on_circuit_open=halt_on_circuit_open,
            halt_on_tainted_write=halt_on_tainted_write,
            taint_all_reads=taint_all_reads,
            heuristic_taint=heuristic_taint,
            block_heuristic_shell_writes=block_heuristic_shell_writes,
            security_log_path=security_log_path,
            on_tainted_write_blocked=on_tainted_write_blocked,
            metrics=metrics,
            tainted=tainted,
            taint_sources=taint_sources,
            declassified_tools=declassified_tools,
            declassified_call_ids=declassified_call_ids,
            mode=ExecutionMode(mode) if mode is not None else cp.mode,
            approved_call_id=approved_call_id,
            _start_seq=start_seq,
            _emit_run_started=False,
            _prior_elapsed_ms=0.0 if reset_elapsed_ms else cp.elapsed_ms,
            _owns_sink=_owns_sink,
        )
        session._turn = turn_override if turn_override is not None else cp.turn
        session._steps = 0 if reset_steps else cp.step
        session._tool_calls = 0 if reset_tool_calls else cp.tool_calls
        session._total_tokens = cp.total_tokens
        session._repairs = 0 if reset_repairs else cp.repairs
        session._per_tool_calls = dict(cp.per_tool_calls)
        session._completed_tools = set(cp.completed_tools)

        # Merge persistent Mem0 snapshots from checkpoint, prior trace events, and explicit overrides.
        merged_mem: list[dict[str, Any]] = []
        if cp.mem0_context:
            merged_mem.extend(dict(item) for item in cp.mem0_context)
        if prior_events:
            for ev in prior_events:
                if isinstance(ev, MemoryRetrieved):
                    merged_mem.extend(dict(item) for item in ev.items)
        if mem0_context:
            merged_mem.extend(dict(item) for item in mem0_context)
        if merged_mem:
            session.attach_mem0_context(merged_mem)

        if not reset_cycles:
            session._cycle_detector = CycleDetector(dict(cp.cycle_counts))
        if cp.breaker:
            session._breaker = CircuitBreaker(
                failure_threshold=breaker_threshold,
                cooldown_ms=breaker_cooldown_ms,
                monotonic=monotonic,
                initial_state=cp.breaker,
            )
        if effective_state_update:
            session.state.update(effective_state_update)
        return session

    @classmethod
    def from_checkpoint(
        cls,
        registry: ToolRegistry,
        checkpoint: dict[str, Any] | str | Checkpoint,
        *,
        task: str = "",
        budgets: Budgets | None = None,
        budget_override: Budgets | None = None,
        output_schema: type[BaseModel] | None = None,
        sink: TraceSink | None = None,
        prior_events: Sequence[Event] | None = None,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        allowed_tools: Sequence[str] | None = None,
        denied_tools: Sequence[str] = (),
        arg_policies: Sequence[ArgPolicyFn] = (),
        executor: ToolExecutor | None = None,
        cache: CacheBackend | None = None,
        default_read_ttl_seconds: int | None = None,
        cache_clock_ms: Callable[[], int] | None = None,
        breaker_threshold: int = 3,
        breaker_cooldown_ms: int = 30_000,
        halt_on_circuit_open: bool = True,
        halt_on_tainted_write: bool = False,
        taint_all_reads: bool = False,
        heuristic_taint: bool = True,
        block_heuristic_shell_writes: bool = False,
        security_log_path: str | Path | None = None,
        on_tainted_write_blocked: Callable[[TaintIncident], Any] | None = None,
        metrics: HarnessMetrics | None = None,
        clear_taint: bool = False,
        reset_repairs: bool = False,
        reset_cycles: bool = False,
        state_update: dict[str, Any] | None = None,
        state_patch: dict[str, Any] | None = None,
        mode: ExecutionMode | str | None = None,
        approved_call_id: str | None = None,
        approval_decision: ApprovalDecision | None = None,
        declassify_scope: Literal["tool", "call", "session"] | None = None,
        _owns_sink: bool | None = None,
    ) -> Session:
        """Restore a HALTED_NEEDS_HUMAN or BUDGET_EXCEEDED run from a validated Checkpoint."""
        cp = cls._parse_checkpoint(checkpoint)
        if cp.status.value not in _RESUMABLE_STATUSES:
            raise ValueError(f"Checkpoint status {cp.status.value!r} is not resumable")

        session = cls._restore_from_checkpoint(
            registry,
            cp,
            task=task,
            budgets=budgets,
            budget_override=budget_override,
            output_schema=output_schema,
            sink=sink,
            prior_events=prior_events,
            clock=clock,
            monotonic=monotonic,
            allowed_tools=allowed_tools,
            denied_tools=denied_tools,
            arg_policies=arg_policies,
            executor=executor,
            cache=cache,
            default_read_ttl_seconds=default_read_ttl_seconds,
            cache_clock_ms=cache_clock_ms,
            breaker_threshold=breaker_threshold,
            breaker_cooldown_ms=breaker_cooldown_ms,
            halt_on_circuit_open=halt_on_circuit_open,
            halt_on_tainted_write=halt_on_tainted_write,
            taint_all_reads=taint_all_reads,
            heuristic_taint=heuristic_taint,
            block_heuristic_shell_writes=block_heuristic_shell_writes,
            security_log_path=security_log_path,
            on_tainted_write_blocked=on_tainted_write_blocked,
            metrics=metrics,
            clear_taint=clear_taint,
            reset_repairs=reset_repairs,
            reset_cycles=reset_cycles,
            state_update=state_update,
            state_patch=state_patch,
            mode=mode,
            approved_call_id=approved_call_id,
            _owns_sink=_owns_sink,
        )
        if approval_decision is not None:
            pending = cp.pending_call or {}
            pending_tool = pending.get("tool")
            pending_call_id = pending.get("call_id") or approved_call_id
            resolved_scope = declassify_scope
            if resolved_scope is None:
                if pending_call_id and not pending_tool:
                    resolved_scope = "call"
                elif pending_tool:
                    resolved_scope = "tool"
                else:
                    resolved_scope = "session"
            session.declassify_taint(
                approval_decision,
                scope=resolved_scope,
                allowed_tools=[str(pending_tool)] if pending_tool and resolved_scope == "tool" else (),
                call_id=str(pending_call_id) if pending_call_id and resolved_scope == "call" else None,
            )
        session._tracer.emit(
            GuardVerdict,
            step=session._steps,
            guard="resume",
            call_id=None,
            verdict=Verdict.allow(),
        )
        return session

    @classmethod
    def continue_turn(
        cls,
        registry: ToolRegistry,
        checkpoint: dict[str, Any] | str | Checkpoint,
        *,
        task: str,
        budgets: Budgets | None = None,
        budget_override: Budgets | None = None,
        output_schema: type[BaseModel] | None = None,
        sink: TraceSink | None = None,
        prior_events: Sequence[Event] | None = None,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        allowed_tools: Sequence[str] | None = None,
        denied_tools: Sequence[str] = (),
        arg_policies: Sequence[ArgPolicyFn] = (),
        executor: ToolExecutor | None = None,
        cache: CacheBackend | None = None,
        default_read_ttl_seconds: int | None = None,
        cache_clock_ms: Callable[[], int] | None = None,
        breaker_threshold: int = 3,
        breaker_cooldown_ms: int = 30_000,
        halt_on_circuit_open: bool = True,
        halt_on_tainted_write: bool = False,
        taint_all_reads: bool = False,
        heuristic_taint: bool = True,
        block_heuristic_shell_writes: bool = False,
        security_log_path: str | Path | None = None,
        on_tainted_write_blocked: Callable[[TaintIncident], Any] | None = None,
        metrics: HarnessMetrics | None = None,
        clear_taint: bool = False,
        reset_tool_calls: bool = False,
        reset_cycles: bool = False,
        state_update: dict[str, Any] | None = None,
        state_patch: dict[str, Any] | None = None,
        mode: ExecutionMode | str | None = None,
        mem0_context: Sequence[dict[str, Any]] | None = None,
        _owns_sink: bool | None = None,
    ) -> Session:
        """Continue a DONE conversational checkpoint into the next turn in the same thread."""
        clean_task = task.strip()
        if not clean_task:
            raise ValueError("Follow-up turn task must be non-empty")
        cp = cls._parse_checkpoint(checkpoint)
        if cp.status is not RunStatus.DONE:
            raise ValueError(
                f"Only completed (DONE) checkpoints can continue into a new turn, got {cp.status.value!r}"
            )

        next_turn = cp.turn + 1
        session = cls._restore_from_checkpoint(
            registry,
            cp,
            task=clean_task,
            budgets=budgets,
            budget_override=budget_override,
            output_schema=output_schema,
            sink=sink,
            prior_events=prior_events,
            clock=clock,
            monotonic=monotonic,
            allowed_tools=allowed_tools,
            denied_tools=denied_tools,
            arg_policies=arg_policies,
            executor=executor,
            cache=cache,
            default_read_ttl_seconds=default_read_ttl_seconds,
            cache_clock_ms=cache_clock_ms,
            breaker_threshold=breaker_threshold,
            breaker_cooldown_ms=breaker_cooldown_ms,
            halt_on_circuit_open=halt_on_circuit_open,
            halt_on_tainted_write=halt_on_tainted_write,
            taint_all_reads=taint_all_reads,
            heuristic_taint=heuristic_taint,
            block_heuristic_shell_writes=block_heuristic_shell_writes,
            security_log_path=security_log_path,
            on_tainted_write_blocked=on_tainted_write_blocked,
            metrics=metrics,
            clear_taint=clear_taint,
            reset_steps=True,
            reset_repairs=True,
            reset_cycles=reset_cycles,
            reset_tool_calls=reset_tool_calls,
            reset_elapsed_ms=True,
            state_update=state_update,
            state_patch=state_patch,
            mode=mode,
            turn_override=next_turn,
            mem0_context=mem0_context,
            _owns_sink=_owns_sink,
        )
        session._tracer.emit(
            GuardVerdict,
            step=0,
            guard="turn.continue",
            call_id=None,
            verdict=Verdict(
                kind=VerdictKind.ALLOW,
                message=json.dumps({"turn": next_turn, "task": clean_task}),
            ),
        )
        return session

    @classmethod
    def resume(
        cls,
        registry: ToolRegistry,
        checkpoint: dict[str, Any] | str | Checkpoint,
        **kwargs: Any,
    ) -> Session:
        """Alias for `Session.from_checkpoint(...)`."""
        return cls.from_checkpoint(registry, checkpoint, **kwargs)

    @property
    def turn(self) -> int:
        return self._turn

    @property
    def status(self) -> RunStatus:
        return self._status

    @property
    def mem0_context(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._mem0_context)

    @property
    def last_checkpoint(self) -> dict[str, Any] | None:
        return dict(self._last_checkpoint) if self._last_checkpoint is not None else None

    @property
    def last_halt(self) -> Halt | None:
        return self._last_halt

    def attach_mem0_context(self, items: Sequence[dict[str, Any]]) -> None:
        """Persist retrieved Mem0 snapshots on the session so follow-up turns retain them."""
        seen = {
            (str(m.get("memory_type", "")), str(m.get("content", "")))
            for m in self._mem0_context
        }
        for item in items:
            key = (str(item.get("memory_type", "")), str(item.get("content", "")))
            if key[1] and key not in seen:
                seen.add(key)
                self._mem0_context.append(dict(item))

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def tool_calls(self) -> int:
        return self._tool_calls

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def cost_incurred(self) -> float:
        return round(self._cost_usd, 6)

    def record_cost(self, cost_usd: float) -> None:
        """Accumulate USD spend against the session's `cost_budget_usd`."""
        with self._budget_lock:
            self._cost_usd += max(0.0, float(cost_usd))

    @property
    def repairs(self) -> int:
        return self._repairs

    @property
    def completed_tools(self) -> frozenset[str]:
        return frozenset(self._completed_tools)

    @property
    def is_tainted(self) -> bool:
        return self._is_tainted

    @property
    def taint_sources(self) -> tuple[str, ...]:
        return tuple(self._taint_sources)

    @property
    def declassified_tools(self) -> frozenset[str]:
        return frozenset(self._declassified_tools)

    @property
    def declassified_call_ids(self) -> frozenset[str]:
        return frozenset(self._declassified_call_ids)

    @property
    def breaker(self) -> CircuitBreaker:
        return self._breaker

    @property
    def active_skill(self) -> SkillDefinition | None:
        return self._active_skill

    @property
    def mode(self) -> ExecutionMode:
        return self._mode

    @property
    def pending_call(self) -> dict[str, Any] | None:
        return dict(self._pending_call) if self._pending_call is not None else None

    @property
    def tracer(self) -> Tracer:
        return self._tracer

    @property
    def monotonic(self) -> Callable[[], float]:
        return self._monotonic

    @property
    def heuristic_signals(self) -> tuple[str, ...]:
        return tuple(self._heuristic_signals)

    @property
    def security_incidents(self) -> list[dict[str, Any]]:
        return self._incident_logger.recent()

    def set_goal_check(self, goal_check: GoalCheckFn | None) -> None:
        """Bind or clear the session's post-execution Goal-Check hook."""
        self._goal_check = goal_check

    @property
    def remaining_steps(self) -> int:
        with self._budget_lock:
            return max(0, self.budgets.max_steps - self._steps - self._reserved_steps)

    @property
    def remaining_tool_calls(self) -> int:
        with self._budget_lock:
            return max(0, self.budgets.max_tool_calls - self._tool_calls - self._reserved_tool_calls)

    @property
    def remaining_tokens(self) -> int:
        with self._budget_lock:
            return max(0, self.budgets.max_tokens - self._total_tokens - self._reserved_tokens)

    @property
    def remaining_wall_time_ms(self) -> int:
        return max(0, int(self.budgets.max_wall_time_ms - self._elapsed_ms()))

    @property
    def remaining_cost_usd(self) -> float | None:
        if self.budgets.cost_budget_usd is None:
            return None
        with self._budget_lock:
            return max(0.0, float(self.budgets.cost_budget_usd) - self._cost_usd - self._reserved_cost_usd)

    def activate_skill(self, skill: SkillDefinition) -> list[str]:
        """Bind a `SKILL.md` bundle, dynamically masking visible & callable tools."""
        self._active_skill = skill
        skill_set = frozenset(skill.allowed_tools)
        if self._allowed_tools is not None:
            self._allowed_tools = self._allowed_tools & skill_set
        else:
            self._allowed_tools = skill_set

        self._tracer.emit(
            GuardVerdict,
            step=self._steps,
            guard="skill.activate",
            call_id=None,
            verdict=Verdict(
                kind=VerdictKind.ALLOW,
                message=f"skill={skill.name} allowed_tools={sorted(self._allowed_tools)}",
            ),
        )
        return [s.name for s in self.visible_tools()]

    def visible_tools(self) -> list[ToolSpec]:
        """Return only tools permitted by `allowed`, active skill, and allow/deny policy."""
        out: list[ToolSpec] = []
        for spec in self.registry.list():
            if not spec.allowed:
                continue
            if self._allowed_tools is not None and spec.name not in self._allowed_tools:
                continue
            if spec.name in self._denied_tools:
                continue
            out.append(spec)
        return out

    def reserve_child_budgets(self, child_budgets: Budgets) -> None:
        """Atomically reserve carved sub-agent budget so concurrent spawns stay within parent limits."""
        with self._budget_lock:
            self._reserved_steps += max(0, child_budgets.max_steps)
            self._reserved_tool_calls += max(0, child_budgets.max_tool_calls)
            self._reserved_tokens += max(0, child_budgets.max_tokens)
            if child_budgets.cost_budget_usd is not None:
                self._reserved_cost_usd += max(0.0, float(child_budgets.cost_budget_usd))

    def consume_child_usage(
        self,
        *,
        steps: int = 0,
        tool_calls: int = 0,
        tokens: int = 0,
        cost_usd: float = 0.0,
        reserved: Budgets | None = None,
        child_tainted: bool = False,
        child_label: str = "subagent",
    ) -> ReasonCode | None:
        """Release any child budget reservation, bill actual child usage, & check carved/parent caps."""
        with self._budget_lock:
            overrun_reason: ReasonCode | None = None
            if reserved is not None:
                if steps > reserved.max_steps:
                    overrun_reason = ReasonCode.BUDGET_STEPS
                elif tool_calls > reserved.max_tool_calls:
                    overrun_reason = ReasonCode.BUDGET_TOOL_CALLS
                elif tokens > reserved.max_tokens or (
                    reserved.cost_budget_usd is not None
                    and cost_usd > float(reserved.cost_budget_usd) + 1e-9
                ):
                    overrun_reason = ReasonCode.BUDGET_TOKENS

                self._reserved_steps = max(0, self._reserved_steps - reserved.max_steps)
                self._reserved_tool_calls = max(
                    0, self._reserved_tool_calls - reserved.max_tool_calls
                )
                self._reserved_tokens = max(0, self._reserved_tokens - reserved.max_tokens)
                if reserved.cost_budget_usd is not None:
                    self._reserved_cost_usd = max(
                        0.0, self._reserved_cost_usd - float(reserved.cost_budget_usd)
                    )
            self._steps += max(0, steps)
            self._tool_calls += max(0, tool_calls)
            self._total_tokens += max(0, tokens)
            self._cost_usd += max(0.0, float(cost_usd))
            breach: ReasonCode | None = overrun_reason
            if breach is None:
                if self._steps > self.budgets.max_steps:
                    breach = ReasonCode.BUDGET_STEPS
                elif self._tool_calls > self.budgets.max_tool_calls:
                    breach = ReasonCode.BUDGET_TOOL_CALLS
                elif self._total_tokens > self.budgets.max_tokens or (
                    self.budgets.cost_budget_usd is not None
                    and self._cost_usd > float(self.budgets.cost_budget_usd) + 1e-9
                ):
                    breach = ReasonCode.BUDGET_TOKENS
        if child_tainted:
            self.mark_tainted(child_label)
        return breach

    def escalate_budget_halt(self, reason: ReasonCode, message: str) -> Halt | None:
        """Propagate `BUDGET_EXCEEDED` up from a sub-agent subtree cleanly."""
        if self._executing_depth > 0:
            self._pending_budget_halt = (reason, message)
            return None
        if self._status is RunStatus.RUNNING:
            return self._halt(
                status=RunStatus.BUDGET_EXCEEDED,
                reason=reason,
                message=message,
            )
        return self._last_halt

    def mark_tainted(self, source: str) -> None:
        """Mark the session as tainted by untrusted content from `source`."""
        self._is_tainted = True
        if source not in self._taint_sources:
            self._taint_sources.append(source)
        with start_span(
            "taint.marked",
            component="guards",
            attributes={"run_id": self.run_id, "source": source},
        ):
            pass
        if self._metrics is not None:
            self._metrics.record_taint_event()

    def declassify_taint(
        self,
        decision: ApprovalDecision,
        *,
        checkpoint: ApprovalCheckpoint | None = None,
        scope: Literal["tool", "call", "session"] | None = None,
        allowed_tools: Sequence[str] = (),
        call_id: str | None = None,
        clear_all: bool = False,
    ) -> TaintDeclassified:
        """Apply a human `ApprovalDecision` to clear taint or grant scoped write clearance."""
        if decision.decision not in ("approve", "edit"):
            raise ValueError(
                f"Cannot declassify taint with decision {decision.decision!r}; "
                "expected 'approve' or 'edit'"
            )
        if decision.run_id and decision.run_id != self.run_id:
            raise ValueError(
                f"ApprovalDecision run_id {decision.run_id!r} does not match session {self.run_id!r}"
            )
        if checkpoint is not None:
            if checkpoint.checkpoint_id != decision.checkpoint_id:
                raise ValueError(
                    f"ApprovalDecision checkpoint_id {decision.checkpoint_id!r} does not match "
                    f"ApprovalCheckpoint {checkpoint.checkpoint_id!r}"
                )
            if checkpoint.run_id and checkpoint.run_id != self.run_id:
                raise ValueError(
                    f"ApprovalCheckpoint run_id {checkpoint.run_id!r} does not match "
                    f"session {self.run_id!r}"
                )
        if clear_all and scope is not None and scope != "session":
            raise ValueError(f"clear_all=True conflicts with scope={scope!r}")

        resolved_scope: Literal["tool", "call", "session"]
        if clear_all:
            resolved_scope = "session"
        elif scope is not None:
            resolved_scope = scope
        elif call_id is not None and not allowed_tools:
            resolved_scope = "call"
        elif allowed_tools:
            resolved_scope = "tool"
        elif checkpoint is not None and checkpoint.pending_action.call_id is not None:
            resolved_scope = "call"
        elif checkpoint is not None or (
            self._pending_call is not None and "tool" in self._pending_call
        ):
            resolved_scope = "tool"
        else:
            resolved_scope = "session"

        granted_tools: list[str] = []
        granted_call_ids: list[str] = []
        cleared_sources: list[str] = []

        if resolved_scope == "tool":
            raw_tools = list(dict.fromkeys(allowed_tools))
            if not raw_tools:
                if checkpoint is not None:
                    raw_tools = [checkpoint.pending_action.tool]
                elif self._pending_call is not None and self._pending_call.get("tool"):
                    raw_tools = [str(self._pending_call["tool"])]
                else:
                    raise ValueError(
                        "scope='tool' requires allowed_tools or a checkpoint/pending_call tool"
                    )
            granted_tools = [_validate_identifier(t) for t in raw_tools]
            self._declassified_tools.update(granted_tools)
        elif resolved_scope == "call":
            resolved_call_id = call_id
            if resolved_call_id is None and checkpoint is not None:
                resolved_call_id = checkpoint.pending_action.call_id
            if resolved_call_id is None and self._pending_call is not None:
                resolved_call_id = self._pending_call.get("call_id")
            if not resolved_call_id:
                raise ValueError(
                    "scope='call' requires call_id or a checkpoint/pending_call with call_id"
                )
            _validate_identifier(resolved_call_id)
            granted_call_ids = [resolved_call_id]
            self._declassified_call_ids.add(resolved_call_id)
        else:
            cleared_sources = list(self._taint_sources)
            self._is_tainted = False
            self._taint_sources = []
            self._declassified_tools.clear()
            self._declassified_call_ids.clear()

        self._pending_call = None
        declass_decision: Literal["approve", "edit"] = (
            "approve" if decision.decision == "approve" else "edit"
        )
        event = self._tracer.emit(
            TaintDeclassified,
            step=self._steps,
            checkpoint_id=decision.checkpoint_id,
            decided_by=decision.decided_by,
            decision=declass_decision,
            scope=resolved_scope,
            allowed_tools=granted_tools,
            allowed_call_ids=granted_call_ids,
            cleared_sources=cleared_sources,
            comment=decision.comment,
        )
        with start_span(
            "taint.declassified",
            component="guards",
            attributes={
                "run_id": self.run_id,
                "checkpoint_id": decision.checkpoint_id,
                "scope": resolved_scope,
                "decided_by": decision.decided_by,
            },
        ):
            pass
        return event

    async def request_taint_declassification(
        self,
        approval_manager: ApprovalWorkflowManager,
        *,
        tool: str,
        args: dict[str, Any] | None = None,
        reason: str = "",
        agent_id: str = "agent",
        call_id: str | None = None,
        scope: Literal["tool", "call", "session"] = "tool",
        allowed_tools: Sequence[str] = (),
        clear_all: bool = False,
        deadline_ms: int | None = None,
        escalation_target: str | None = None,
        timeout_action: Literal["fail", "escalate"] = "escalate",
    ) -> ApprovalDecision:
        """Create an HITL approval checkpoint for a tainted write and apply declassification if approved."""
        sources_desc = ", ".join(self._taint_sources) if self._taint_sources else "untrusted output"
        effective_reason = reason or (
            f"Approve tainted write '{tool}' (taint sources: {sources_desc})"
        )
        cp = await approval_manager.create_checkpoint(
            agent_id=agent_id,
            tool=tool,
            args=dict(args or {}),
            reason=effective_reason,
            run_id=self.run_id,
            call_id=call_id,
            deadline_ms=deadline_ms,
            escalation_target=escalation_target,
            timeout_action=timeout_action,
            metadata={
                "taint_sources": list(self._taint_sources),
                "declassify_scope": "session" if clear_all else scope,
            },
        )
        decision = await approval_manager.wait_for_decision(cp)
        if decision.decision in ("approve", "edit"):
            self.declassify_taint(
                decision,
                checkpoint=cp,
                scope="session" if clear_all else scope,
                allowed_tools=allowed_tools,
                call_id=call_id,
                clear_all=clear_all,
            )
        return decision

    def _elapsed_ms(self) -> float:
        return self._prior_elapsed_ms + max(0.0, (self._monotonic() - self._start_monotonic) * 1000.0)

    def record_model_turn(self, turn: ModelTurn) -> None:
        """Record an optional LLM proposal turn for token accounting and trace replay."""
        self._total_tokens += turn.usage.total
        if self._metrics is not None and turn.usage.total > 0:
            self._metrics.record_model_usage(
                provider="session",
                model="model_turn",
                input_tokens=turn.usage.input_tokens,
                output_tokens=turn.usage.output_tokens,
                run_id=self.run_id,
                outcome="ok",
            )
        self._tracer.emit(
            ModelProposed,
            step=self._steps,
            text=turn.text,
            usage=turn.usage,
            latency_ms=turn.latency_ms,
        )

    def _emit_guard_verdict(
        self,
        *,
        step: int,
        guard: str,
        call_id: str | None,
        verdict: Verdict,
        duration_ms: float = 0.0,
        tool: str | None = None,
    ) -> None:
        self._tracer.emit(
            GuardVerdict,
            step=step,
            guard=guard,
            call_id=call_id,
            verdict=verdict,
        )
        if self._metrics is not None:
            self._metrics.record_guard_verdict(
                guard=guard,
                verdict_kind=verdict.kind.value,
                reason_code=verdict.reason.value if verdict.reason is not None else None,
                duration_ms=duration_ms,
            )
        attrs: dict[str, Any] = {
            "guard": guard,
            "verdict": verdict.kind.value,
            "step": step,
        }
        if tool is not None:
            attrs["tool"] = tool
        if call_id is not None:
            attrs["call_id"] = call_id
        if verdict.reason is not None:
            attrs["reason_code"] = verdict.reason.value
        with start_span(f"guard.{guard}", component="guards", attributes=attrs) as span:
            span.set_attribute("duration_ms", round(duration_ms, 3))
            if verdict.kind is not VerdictKind.ALLOW:
                span.set_status("ERROR", verdict.message)

    def execute_sync(
        self,
        raw_call: ToolCall | str | dict[str, Any],
        *,
        call_id: str | None = None,
        estimated_tokens: int = 0,
    ) -> ExecuteResult:
        """Synchronous wrapper over `await session.execute(...)`."""
        return _run_coro_sync(
            functools.partial(
                self.execute,
                raw_call,
                call_id=call_id,
                estimated_tokens=estimated_tokens,
            )
        )

    async def execute(
        self,
        raw_call: ToolCall | str | dict[str, Any],
        *,
        call_id: str | None = None,
        estimated_tokens: int = 0,
    ) -> ExecuteResult:
        """Validate, guard, execute, and trace one proposed tool call.

        Never raises tool or contract exceptions back to the caller's loop;
        always returns `Ok | ContractViolation | Halt`.
        """
        if self._status is not RunStatus.RUNNING:
            if self._last_halt is not None:
                return self._last_halt
            return Halt(
                status=RunStatus.ABORTED,
                reason=ReasonCode.TOOL_NOT_ALLOWED,
                message=f"Session is already {self._status.value}",
                checkpoint=self.checkpoint(RunStatus.ABORTED, ReasonCode.TOOL_NOT_ALLOWED),
            )

        step = self._steps

        # 0. Pre-parse run-level budgets so malformed calls cannot bypass limits.
        t_guard = self._monotonic()
        pre_budget = self._check_run_budgets(estimated_tokens=estimated_tokens)
        if pre_budget is not None:
            self._emit_guard_verdict(
                step=step,
                guard=self._budget_guard.name,
                call_id=call_id,
                verdict=pre_budget,
                duration_ms=(self._monotonic() - t_guard) * 1000.0,
            )
            assert pre_budget.reason is not None
            return self._halt(
                status=RunStatus.BUDGET_EXCEEDED,
                reason=pre_budget.reason,
                message=pre_budget.message,
            )

        # 1. Parse raw call proposal (handles truncated/malformed JSON safely).
        t_guard = self._monotonic()
        parsed = parse_tool_call(raw_call, default_call_id=call_id)
        if isinstance(parsed, ContractViolation):
            self._steps += 1
            verdict = Verdict.repair(parsed.code, parsed.message)
            self._emit_guard_verdict(
                step=step,
                guard="parse",
                call_id=call_id,
                verdict=verdict,
                duration_ms=(self._monotonic() - t_guard) * 1000.0,
                tool=parsed.tool,
            )
            if self._metrics is not None:
                self._metrics.record_tool_call(
                    tool=parsed.tool,
                    outcome="repair",
                    error_type=parsed.code.value,
                )
            return self._handle_repair(parsed, step=step)

        call = parsed

        # 2. Tool lookup.
        t_guard = self._monotonic()
        spec = self.registry.get(call.tool)
        if spec is None:
            self._steps += 1
            violation = ContractViolation(
                code=ReasonCode.TOOL_NOT_FOUND,
                tool=call.tool,
                message=f"Tool '{call.tool}' is not registered",
                hint="Use an available registered tool.",
                recoverable=False,
            )
            self._emit_guard_verdict(
                step=step,
                guard="registry",
                call_id=call.call_id,
                verdict=Verdict.reject(violation.code, violation.message),
                duration_ms=(self._monotonic() - t_guard) * 1000.0,
                tool=call.tool,
            )
            if self._metrics is not None:
                self._metrics.record_tool_call(
                    tool=call.tool,
                    outcome="reject",
                    error_type=violation.code.value,
                )
            return violation

        ctx = GuardContext(
            call=call,
            spec=spec,
            state=self.state.snapshot(),
            completed_tools=self.completed_tools,
            budgets=self.budgets,
            steps=step,
            tool_calls=self._tool_calls,
            total_tokens=self._total_tokens + max(0, estimated_tokens),
            elapsed_ms=self._elapsed_ms(),
            cost_usd=self._cost_usd,
            per_tool_calls=dict(self._per_tool_calls),
            allowed_tools=self._allowed_tools,
            denied_tools=self._denied_tools,
        )

        # 3. Schema guard.
        t_guard = self._monotonic()
        schema_verdict = self._schema_guard.check(ctx)
        self._emit_guard_verdict(
            step=step,
            guard=self._schema_guard.name,
            call_id=call.call_id,
            verdict=schema_verdict,
            duration_ms=(self._monotonic() - t_guard) * 1000.0,
            tool=call.tool,
        )
        if schema_verdict.kind is not VerdictKind.ALLOW:
            self._steps += 1
            assert schema_verdict.reason is not None
            if self._metrics is not None:
                self._metrics.record_tool_call(
                    tool=call.tool,
                    outcome="repair",
                    error_type=schema_verdict.reason.value,
                )
            return self._handle_repair(
                ContractViolation(
                    code=schema_verdict.reason,
                    tool=call.tool,
                    message=schema_verdict.message,
                    hint="Fix the arguments to match the tool schema.",
                    recoverable=True,
                ),
                step=step,
                call_id=call.call_id,
            )

        # 4. Pre-flight contracts (`requires=[...]` + custom predicates).
        t_guard = self._monotonic()
        pre_verdict, pre_violation = self._pre_guard.evaluate(ctx)
        self._emit_guard_verdict(
            step=step,
            guard=self._pre_guard.name,
            call_id=call.call_id,
            verdict=pre_verdict,
            duration_ms=(self._monotonic() - t_guard) * 1000.0,
            tool=call.tool,
        )
        if pre_verdict.kind is VerdictKind.REPAIR:
            self._steps += 1
            assert pre_violation is not None
            if self._metrics is not None:
                self._metrics.record_tool_call(
                    tool=call.tool,
                    outcome="repair",
                    error_type=pre_violation.code.value,
                )
            repair_violation = pre_violation.model_copy(update={"recoverable": True})
            return self._handle_repair(repair_violation, step=step, call_id=call.call_id)
        if pre_verdict.kind is VerdictKind.REJECT:
            self._steps += 1
            assert pre_violation is not None
            if self._metrics is not None:
                self._metrics.record_tool_call(
                    tool=call.tool,
                    outcome="reject",
                    error_type=pre_violation.code.value,
                )
            return pre_violation.model_copy(update={"recoverable": False})

        # 5. Policy, execution-mode & taint guards.
        t_guard = self._monotonic()
        policy_verdict, policy_violation = self._policy_guard.evaluate(ctx)
        self._emit_guard_verdict(
            step=step,
            guard=self._policy_guard.name,
            call_id=call.call_id,
            verdict=policy_verdict,
            duration_ms=(self._monotonic() - t_guard) * 1000.0,
            tool=call.tool,
        )
        if policy_verdict.kind is not VerdictKind.ALLOW:
            self._steps += 1
            assert policy_violation is not None
            if self._metrics is not None:
                self._metrics.record_tool_call(
                    tool=call.tool,
                    outcome="reject",
                    error_type=policy_violation.code.value,
                )
            await self._notify_guard_triggered(
                self._policy_guard.name, call, policy_violation.code, policy_violation.message
            )
            return policy_violation.model_copy(update={"recoverable": False})

        active_guard_plugins = self._active_guard_plugins()
        if active_guard_plugins:
            from harness.plugins.guards import SemanticSimilarityGuard, run_guard_plugins

            t_guard = self._monotonic()
            trig_guard, plugin_violation = await run_guard_plugins(
                active_guard_plugins, call, self
            )
            if plugin_violation is not None and trig_guard is not None:
                verdict = (
                    Verdict.repair(plugin_violation.code, plugin_violation.message)
                    if plugin_violation.recoverable
                    else Verdict.reject(plugin_violation.code, plugin_violation.message)
                )
                self._emit_guard_verdict(
                    step=step,
                    guard=f"plugin:{trig_guard.name}",
                    call_id=call.call_id,
                    verdict=verdict,
                    duration_ms=(self._monotonic() - t_guard) * 1000.0,
                    tool=call.tool,
                )
                self._steps += 1
                if self._metrics is not None:
                    self._metrics.record_tool_call(
                        tool=call.tool,
                        outcome="repair" if plugin_violation.recoverable else "reject",
                        error_type=plugin_violation.code.value,
                    )
                for gp in active_guard_plugins:
                    if isinstance(gp, SemanticSimilarityGuard) and gp is not trig_guard:
                        gp.record_rejected(self.run_id, call)
                await self._notify_guard_triggered(
                    trig_guard.name, call, plugin_violation.code, plugin_violation.message
                )
                if plugin_violation.recoverable:
                    return self._handle_repair(
                        plugin_violation, step=step, call_id=call.call_id
                    )
                return plugin_violation

        if self._mode is ExecutionMode.PLAN and spec.side_effect is SideEffect.WRITE:
            msg = f"PLAN mode forbids SideEffect.WRITE tool '{call.tool}'"
            self._emit_guard_verdict(
                step=step,
                guard="mode.plan",
                call_id=call.call_id,
                verdict=Verdict.reject(ReasonCode.TOOL_NOT_ALLOWED, msg),
                tool=call.tool,
            )
            self._steps += 1
            if self._metrics is not None:
                self._metrics.record_tool_call(
                    tool=call.tool,
                    outcome="reject",
                    error_type=ReasonCode.TOOL_NOT_ALLOWED.value,
                )
            return ContractViolation(
                code=ReasonCode.TOOL_NOT_ALLOWED,
                tool=call.tool,
                message=msg,
                hint="Switch to SUPERVISED or AUTONOMOUS mode to execute writes.",
                recoverable=False,
            )

        if self._mode is ExecutionMode.SUPERVISED and (
            spec.side_effect is SideEffect.WRITE or self._is_tainted
        ):
            if call.call_id in self._approved_call_ids:
                self._approved_call_ids.discard(call.call_id)
                self._emit_guard_verdict(
                    step=step,
                    guard="mode.supervised",
                    call_id=call.call_id,
                    verdict=Verdict.allow(),
                    tool=call.tool,
                )
            else:
                msg = f"SUPERVISED mode requires human approval for '{call.tool}'"
                self._pending_call = {
                    "call_id": call.call_id,
                    "tool": call.tool,
                    "args": dict(call.args),
                }
                self._emit_guard_verdict(
                    step=step,
                    guard="mode.supervised",
                    call_id=call.call_id,
                    verdict=Verdict.reject(ReasonCode.TOOL_NOT_ALLOWED, msg),
                    tool=call.tool,
                )
                return self._halt(
                    status=RunStatus.HALTED_NEEDS_HUMAN,
                    reason=ReasonCode.TOOL_NOT_ALLOWED,
                    message=msg,
                )

        if spec.side_effect is SideEffect.WRITE:
            t_guard = self._monotonic()
            shell_hits = detect_shell_metacharacters(call.args)
            if shell_hits:
                self._heuristic_signals.extend(shell_hits)
                self._emit_guard_verdict(
                    step=step,
                    guard="taint.scanner",
                    call_id=call.call_id,
                    verdict=Verdict(
                        kind=(
                            VerdictKind.REJECT
                            if self._block_heuristic_shell_writes
                            else VerdictKind.ALLOW
                        ),
                        reason=(
                            ReasonCode.ARG_POLICY_VIOLATION
                            if self._block_heuristic_shell_writes
                            else None
                        ),
                        message=f"heuristic_signals={','.join(shell_hits)}",
                    ),
                    duration_ms=(self._monotonic() - t_guard) * 1000.0,
                    tool=call.tool,
                )
                if self._block_heuristic_shell_writes:
                    self._steps += 1
                    if self._metrics is not None:
                        self._metrics.record_tool_call(
                            tool=call.tool,
                            outcome="reject",
                            error_type=ReasonCode.ARG_POLICY_VIOLATION.value,
                        )
                    return ContractViolation(
                        code=ReasonCode.ARG_POLICY_VIOLATION,
                        tool=call.tool,
                        message=f"Shell metacharacters flagged in filesystem WRITE args ({', '.join(shell_hits)})",
                        hint="Pass safe file path arguments without shell control operators.",
                        recoverable=False,
                    )

        t_guard = self._monotonic()
        taint_verdict, taint_violation = self._taint_guard.evaluate(
            ctx,
            is_tainted=self._is_tainted,
            taint_sources=self.taint_sources,
            declassified_tools=frozenset(self._declassified_tools),
            declassified_call_ids=frozenset(self._declassified_call_ids),
        )
        self._emit_guard_verdict(
            step=step,
            guard=self._taint_guard.name,
            call_id=call.call_id,
            verdict=taint_verdict,
            duration_ms=(self._monotonic() - t_guard) * 1000.0,
            tool=call.tool,
        )
        if taint_verdict.kind is not VerdictKind.ALLOW:
            assert taint_violation is not None
            with start_span(
                "taint.blocked",
                component="guards",
                attributes={
                    "run_id": self.run_id,
                    "tool": call.tool,
                    "call_id": call.call_id,
                    "taint_sources": ",".join(self.taint_sources),
                },
            ) as taint_span:
                taint_span.set_status("ERROR", taint_violation.message)
            incident = TaintIncident(
                ts_ms=self._cache_clock_ms(),
                run_id=self.run_id,
                step=step,
                call_id=call.call_id,
                tool=call.tool,
                args_hash=args_hash(call.tool, call.args, spec.version),
                taint_sources=self.taint_sources,
                heuristic_signals=tuple(dict.fromkeys(self._heuristic_signals)),
                mode=self._mode.value,
                message=taint_violation.message,
            )
            self._incident_logger.log(incident)
            if self._on_tainted_write_blocked is not None:
                self._on_tainted_write_blocked(incident)
            if self._metrics is not None:
                self._metrics.record_taint_block()
                self._metrics.record_tool_call(
                    tool=call.tool,
                    outcome="tainted_write_blocked",
                    error_type=taint_violation.code.value,
                )
            if self._halt_on_tainted_write:
                self._pending_call = {
                    "call_id": call.call_id,
                    "tool": call.tool,
                    "args": dict(call.args),
                }
                return self._halt(
                    status=RunStatus.HALTED_NEEDS_HUMAN,
                    reason=taint_violation.code,
                    message=taint_violation.message,
                )
            self._steps += 1
            return taint_violation

        if (
            self._is_tainted
            and spec.side_effect is SideEffect.WRITE
            and not spec.allow_when_tainted
            and call.tool not in self._declassified_tools
            and call.call_id is not None
            and call.call_id in self._declassified_call_ids
        ):
            # Call-scoped taint waivers are single-use per call_id.
            self._declassified_call_ids.discard(call.call_id)

        # 6. Budget & per-tool rate-limit guard.
        t_guard = self._monotonic()
        budget_verdict = self._budget_guard.check(ctx)
        self._emit_guard_verdict(
            step=step,
            guard=self._budget_guard.name,
            call_id=call.call_id,
            verdict=budget_verdict,
            duration_ms=(self._monotonic() - t_guard) * 1000.0,
            tool=call.tool,
        )
        if budget_verdict.kind is not VerdictKind.ALLOW:
            assert budget_verdict.reason is not None
            if self._metrics is not None:
                self._metrics.record_tool_call(
                    tool=call.tool,
                    outcome="reject",
                    error_type=budget_verdict.reason.value,
                )
            if budget_verdict.reason in _HALT_BUDGET_REASONS:
                return self._halt(
                    status=RunStatus.BUDGET_EXCEEDED,
                    reason=budget_verdict.reason,
                    message=budget_verdict.message,
                )
            self._steps += 1
            return ContractViolation(
                code=budget_verdict.reason,
                tool=call.tool,
                message=budget_verdict.message,
                hint="Avoid excessive calls to this tool.",
                recoverable=False,
            )

        # 7. Cycle detection & circuit breaker.
        t_guard = self._monotonic()
        cycle_verdict = self._cycle_detector.check(ctx)
        self._emit_guard_verdict(
            step=step,
            guard=self._cycle_detector.name,
            call_id=call.call_id,
            verdict=cycle_verdict,
            duration_ms=(self._monotonic() - t_guard) * 1000.0,
            tool=call.tool,
        )
        if cycle_verdict.kind is not VerdictKind.ALLOW:
            assert cycle_verdict.reason is not None
            return self._halt(
                status=RunStatus.HALTED_NEEDS_HUMAN,
                reason=cycle_verdict.reason,
                message=cycle_verdict.message,
            )

        t_guard = self._monotonic()
        breaker_verdict = self._breaker.check(ctx)
        self._emit_guard_verdict(
            step=step,
            guard=self._breaker.name,
            call_id=call.call_id,
            verdict=breaker_verdict,
            duration_ms=(self._monotonic() - t_guard) * 1000.0,
            tool=call.tool,
        )
        if breaker_verdict.kind is not VerdictKind.ALLOW:
            assert breaker_verdict.reason is not None
            if self._metrics is not None:
                self._metrics.record_tool_call(
                    tool=call.tool,
                    outcome="reject",
                    error_type=breaker_verdict.reason.value,
                )
            if self._halt_on_circuit_open:
                return self._halt(
                    status=RunStatus.HALTED_NEEDS_HUMAN,
                    reason=breaker_verdict.reason,
                    message=breaker_verdict.message,
                )
            self._steps += 1
            return ContractViolation(
                code=breaker_verdict.reason,
                tool=call.tool,
                message=breaker_verdict.message,
                hint="Wait for circuit cooldown or choose a different tool.",
                recoverable=False,
            )

        # 8. Execute tool + post-flight contracts + state diff + trace.
        self._steps += 1
        self._tool_calls += 1
        self._per_tool_calls[call.tool] = self._per_tool_calls.get(call.tool, 0) + 1

        try:
            validated_args = validate_tool_args(spec, call.args)
        except ValidationError as exc:
            return ContractViolation(
                code=ReasonCode.SCHEMA_INVALID,
                tool=call.tool,
                message=f"Argument materialization failed: {exc}",
                recoverable=True,
            )

        before_state = self.state.snapshot()
        before_hash = self.state.hash()
        call_hash = args_hash(call.tool, call.args, spec.version)
        self._cycle_detector.record(call.tool, call.args, before_state, spec.version)

        self._tracer.emit(
            ToolStarted,
            step=step,
            call=call,
            args_hash=call_hash,
            state_hash_before=before_hash,
        )

        cache_hit = False
        cache_key: str | None = None
        cacheable = False
        cache_ttl_seconds: int | None = None
        outcome: ToolOutcome | None = None
        latency_ms = 0.0

        async with start_span(
            f"tool.{call.tool}",
            component="executor",
            attributes={"tool": call.tool, "call_id": call.call_id, "step": step},
        ) as tool_span:
            if self._cache is not None:
                from harness.cache import compute_cache_key, resolve_cache_policy

                cache_backend = type(self._cache).__name__.lower()
                cacheable, cache_ttl_seconds = resolve_cache_policy(
                    spec, default_read_ttl_seconds=self._default_read_ttl_seconds
                )
                if cacheable:
                    cache_key = compute_cache_key(spec, validated_args, before_state)
                    async with start_span(
                        "cache.lookup",
                        component="cache",
                        attributes={"tool": call.tool, "backend": cache_backend},
                    ) as cache_span:
                        t_cache = time.perf_counter()
                        cached_entry = await self._cache.get(cache_key)
                        cache_lookup_ms = max(0.0, (time.perf_counter() - t_cache) * 1000.0)
                        cache_span.set_attributes(hit=cached_entry is not None)
                    if self._metrics is not None:
                        self._metrics.record_cache_lookup(
                            hit=cached_entry is not None,
                            backend=cache_backend,
                            latency_ms=cache_lookup_ms,
                        )
                    if cached_entry is not None:
                        cache_hit = True
                        latency_ms = cache_lookup_ms
                        outcome = ToolOutcome(ok=True, output=cached_entry.output)
                        self._emit_guard_verdict(
                            step=step,
                            guard="cache",
                            call_id=call.call_id,
                            verdict=Verdict(kind=VerdictKind.ALLOW, message="cache_hit"),
                            duration_ms=cache_lookup_ms,
                            tool=call.tool,
                        )

            if outcome is None:
                self._executing_depth += 1
                try:
                    active_exec = self._tool_executors.get(call.tool) or self._executor_plugin
                    if active_exec is not None:
                        exec_res = await active_exec.execute(
                            spec, validated_args, spec.timeout_ms, before_state
                        )
                        outcome = exec_res.to_tool_outcome()
                        latency_ms = exec_res.latency_ms
                    else:
                        outcome, latency_ms = await self._executor.run(spec, validated_args)
                finally:
                    self._executing_depth -= 1

            post_violation: ContractViolation | None = None
            if outcome.ok:
                t_post = self._monotonic()
                post_verdict, post_violation = self._post_guard.evaluate(
                    call, spec, outcome.output, before_state
                )
                self._emit_guard_verdict(
                    step=step,
                    guard=self._post_guard.name,
                    call_id=call.call_id,
                    verdict=post_verdict,
                    duration_ms=(self._monotonic() - t_post) * 1000.0,
                    tool=call.tool,
                )
                if post_violation is not None:
                    outcome = ToolOutcome(
                        ok=False,
                        error=post_violation.code,
                        error_detail=post_violation.message,
                    )

            should_taint = spec.is_untrusted or (
                self._taint_all_reads and spec.side_effect is SideEffect.READ
            )
            if should_taint:
                self.mark_tainted(call.tool)

            scanned_payload = outcome.output if outcome.ok else outcome.error_detail
            is_read = spec.side_effect is SideEffect.READ
            signals = detect_injection_signals(scanned_payload, include_sql=is_read)
            if is_read and outcome.ok:
                signals.extend(
                    detect_json_structure_drift(
                        call.tool, outcome.output, self._observed_read_schemas
                    )
                )
            if signals:
                self._heuristic_signals.extend(signals)
                if is_read and self._heuristic_taint:
                    self.mark_tainted(f"{call.tool}:heuristic")
                self._emit_guard_verdict(
                    step=step,
                    guard="taint.scanner",
                    call_id=call.call_id,
                    verdict=Verdict(
                        kind=VerdictKind.ALLOW,
                        message=f"heuristic_signals={','.join(signals)}",
                    ),
                    tool=call.tool,
                )

            if outcome.ok:
                self._breaker.record_success(call.tool)
                self._completed_tools.add(call.tool)
                if (
                    not cache_hit
                    and self._cache is not None
                    and cacheable
                    and cache_key is not None
                ):
                    from harness.cache import CacheEntry

                    now_ms = self._cache_clock_ms()
                    expires_at_ms = (
                        now_ms + cache_ttl_seconds * 1000
                        if cache_ttl_seconds is not None
                        else None
                    )
                    await self._cache.set(
                        CacheEntry(
                            cache_key=cache_key,
                            tool_name=spec.name,
                            tool_version=spec.version,
                            side_effect=spec.side_effect,
                            output=outcome.output,
                            created_at_ms=now_ms,
                            expires_at_ms=expires_at_ms,
                        )
                    )
                if spec.state_updater is not None:
                    try:
                        spec.state_updater(call, outcome.output, self.state)
                    except Exception as exc:  # noqa: BLE001 - user hook boundary
                        self._completed_tools.discard(call.tool)
                        outcome = ToolOutcome(
                            ok=False,
                            error=ReasonCode.TOOL_ERROR,
                            error_detail=f"State updater raised {type(exc).__name__}: {exc}",
                        )
            else:
                prev_brk = self._breaker.state_of(call.tool)
                new_brk = self._breaker.record_failure(
                    call.tool, failure_threshold=spec.breaker_threshold
                )
                if (
                    self._metrics is not None
                    and new_brk is BreakerState.OPEN
                    and prev_brk is not BreakerState.OPEN
                ):
                    self._metrics.record_breaker_trip(call.tool)
                # A subsequent failed call invalidates prior dependency completion.
                self._completed_tools.discard(call.tool)

            tool_span.set_attributes(cache_hit=cache_hit, ok=outcome.ok)
            if not outcome.ok:
                tool_span.set_status("ERROR", outcome.error_detail or "tool_error")

            if self._metrics is not None:
                self._metrics.record_tool_call(
                    tool=call.tool,
                    outcome=("cached" if cache_hit else "ok") if outcome.ok else "error",
                    duration_ms=latency_ms,
                    error_type=(
                        outcome.error.value
                        if not outcome.ok and outcome.error is not None
                        else None
                    ),
                )

        after_state = self.state.snapshot()
        diff = state_diff(before_state, after_state)
        after_hash = self.state.hash()

        self._tracer.emit(
            ToolFinished,
            step=step,
            call_id=call.call_id,
            outcome=outcome,
            cache_hit=cache_hit,
            latency_ms=latency_ms,
            token_cost=0,
            state_diff=diff,
            state_hash_after=after_hash,
            is_tainted=self._is_tainted,
        )
        if self._plugin_registry is not None:
            from harness.plugins.base import LifecycleHook

            await self._plugin_registry.emit_hook(
                LifecycleHook.TOOL_EXECUTED,
                {
                    "run_id": self.run_id,
                    "tool": call.tool,
                    "ok": outcome.ok,
                    "cached": cache_hit,
                    "latency_ms": latency_ms,
                },
            )

        if self._pending_budget_halt is not None and self._status is RunStatus.RUNNING:
            bh_reason, bh_msg = self._pending_budget_halt
            self._pending_budget_halt = None
            self._tracer.emit(
                GuardVerdict,
                step=self._steps,
                guard=self._budget_guard.name,
                call_id=call.call_id,
                verdict=Verdict.reject(bh_reason, bh_msg),
            )
            return self._halt(
                status=RunStatus.BUDGET_EXCEEDED,
                reason=bh_reason,
                message=bh_msg,
            )

        if outcome.ok:
            return Ok(
                value=outcome.output,
                call_id=call.call_id,
                tool=call.tool,
                cached=cache_hit,
                latency_ms=latency_ms,
            )

        if post_violation is not None:
            return post_violation.model_copy(update={"recoverable": False})
        assert outcome.error is not None
        return ContractViolation(
            code=outcome.error,
            tool=call.tool,
            message=outcome.error_detail or "Tool execution failed",
            recoverable=False,
        )

    def finalize_sync(
        self,
        raw_output: Any,
        *,
        goal_check: GoalCheckFn | None = None,
    ) -> ExecuteResult:
        """Synchronous wrapper over `await session.finalize(raw_output)`."""
        return _run_coro_sync(functools.partial(self.finalize, raw_output, goal_check=goal_check))

    async def finalize(
        self,
        raw_output: Any,
        *,
        goal_check: GoalCheckFn | None = None,
    ) -> ExecuteResult:
        """Validate final output (`output_schema` + `goal_check`) before transitioning to DONE."""
        if self._status is not RunStatus.RUNNING:
            if self._last_halt is not None:
                return self._last_halt
            return Halt(
                status=RunStatus.ABORTED,
                reason=ReasonCode.TOOL_NOT_ALLOWED,
                message=f"Session is already {self._status.value}",
                checkpoint=self.checkpoint(RunStatus.ABORTED, ReasonCode.TOOL_NOT_ALLOWED),
            )

        step = self._steps
        active_goal_check = goal_check or self._goal_check
        serialized: Any = raw_output

        if self.output_schema is not None:
            candidate: Any = raw_output
            if isinstance(raw_output, str):
                try:
                    candidate = strict_json_loads(raw_output)
                except (ValueError, TypeError) as exc:
                    self._steps += 1
                    violation = ContractViolation(
                        code=ReasonCode.UNPARSEABLE_OUTPUT,
                        tool="finalize",
                        message=f"Malformed final output JSON: {exc}",
                        hint="Return valid JSON matching the final output schema.",
                        recoverable=True,
                    )
                    self._tracer.emit(
                        GuardVerdict,
                        step=step,
                        guard="finalize",
                        call_id=None,
                        verdict=Verdict.repair(violation.code, violation.message),
                    )
                    return self._handle_repair(violation, step=step)

            try:
                validated = self.output_schema.model_validate(candidate)
            except ValidationError as exc:
                self._steps += 1
                violation = ContractViolation(
                    code=ReasonCode.SCHEMA_INVALID,
                    tool="finalize",
                    message=_format_validation_error(exc),
                    hint="Fix the final output to match output_schema.",
                    recoverable=True,
                )
                self._tracer.emit(
                    GuardVerdict,
                    step=step,
                    guard="finalize",
                    call_id=None,
                    verdict=Verdict.repair(violation.code, violation.message),
                )
                return self._handle_repair(violation, step=step)
            serialized = validated.model_dump(mode="json")

        if active_goal_check is not None:
            try:
                check_res = active_goal_check(serialized, self.state.snapshot())
            except Exception as exc:  # noqa: BLE001 - shield loop from user goal-check exception
                check_res = ContractViolation(
                    code=ReasonCode.POSTCONDITION_FAILED,
                    tool="goal_check",
                    message=f"Goal-check verifier raised {type(exc).__name__}: {exc}",
                    hint="Ensure the session state and final output satisfy goal requirements.",
                    recoverable=True,
                )
            if check_res is not None:
                self._steps += 1
                if isinstance(check_res, str):
                    gc_violation = ContractViolation(
                        code=ReasonCode.POSTCONDITION_FAILED,
                        tool="goal_check",
                        message=check_res,
                        hint="Complete remaining work before finalizing.",
                        recoverable=True,
                    )
                else:
                    gc_violation = check_res.model_copy(update={"recoverable": True})
                self._tracer.emit(
                    GuardVerdict,
                    step=step,
                    guard="goal_check",
                    call_id=None,
                    verdict=Verdict.repair(gc_violation.code, gc_violation.message),
                )
                return self._handle_repair(gc_violation, step=step)

        self._tracer.emit(
            GuardVerdict,
            step=step,
            guard="finalize",
            call_id=None,
            verdict=Verdict.allow(),
        )
        self.finish(final_output=serialized)
        return Ok(value=serialized, call_id="finalize", tool="finalize")

    def _check_run_budgets(self, *, estimated_tokens: int = 0) -> Verdict | None:
        if self._steps >= self.budgets.max_steps:
            return Verdict.reject(
                ReasonCode.BUDGET_STEPS,
                f"Step budget exhausted ({self._steps}/{self.budgets.max_steps})",
            )
        projected_tokens = self._total_tokens + max(0, estimated_tokens)
        if self._total_tokens >= self.budgets.max_tokens or (
            estimated_tokens > 0 and projected_tokens > self.budgets.max_tokens
        ):
            return Verdict.reject(
                ReasonCode.BUDGET_TOKENS,
                f"Token budget exhausted ({projected_tokens}/{self.budgets.max_tokens})",
            )
        elapsed = self._elapsed_ms()
        if elapsed >= self.budgets.max_wall_time_ms:
            return Verdict.reject(
                ReasonCode.BUDGET_WALL_TIME,
                f"Wall-time budget exhausted ({int(elapsed)}ms/{self.budgets.max_wall_time_ms}ms)",
            )
        if (
            self.budgets.cost_budget_usd is not None
            and self._cost_usd >= float(self.budgets.cost_budget_usd)
        ):
            return Verdict.reject(
                ReasonCode.BUDGET_TOKENS,
                f"Cost budget exhausted (${self._cost_usd:.4f}/${self.budgets.cost_budget_usd:.4f})",
            )
        return None

    def _handle_repair(
        self,
        violation: ContractViolation,
        *,
        step: int,
        call_id: str | None = None,
    ) -> ContractViolation | Halt:
        if self._repairs >= self.budgets.max_repairs:
            msg = (
                f"Repair budget exhausted ({self._repairs}/{self.budgets.max_repairs}); "
                f"last error: {violation.message}"
            )
            self._tracer.emit(
                GuardVerdict,
                step=step,
                guard="repairs",
                call_id=call_id,
                verdict=Verdict.reject(ReasonCode.REPAIR_EXHAUSTED, msg),
            )
            return self._halt(
                status=RunStatus.HALTED_NEEDS_HUMAN,
                reason=ReasonCode.REPAIR_EXHAUSTED,
                message=msg,
            )
        self._repairs += 1
        return violation

    def trace_span(
        self,
        span_name: str,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> TraceSpanContext:
        """Async context manager capturing span latency, outcome, and structured attributes."""
        return TraceSpanContext(
            span_name,
            attributes=attributes,
            session=self,
            monotonic=self._monotonic,
        )

    def checkpoint(
        self, status: RunStatus, reason: ReasonCode | None = None
    ) -> dict[str, Any]:
        """Serialize the current session counters, guards, Mem0 context, and state."""
        cp = Checkpoint(
            run_id=self.run_id,
            status=status,
            reason=reason,
            turn=self._turn,
            step=self._steps,
            tool_calls=self._tool_calls,
            total_tokens=self._total_tokens,
            repairs=self._repairs,
            per_tool_calls=dict(self._per_tool_calls),
            completed_tools=sorted(self._completed_tools),
            budgets=self.budgets,
            is_tainted=self._is_tainted,
            taint_sources=list(self._taint_sources),
            declassified_tools=sorted(self._declassified_tools),
            declassified_call_ids=sorted(self._declassified_call_ids),
            cycle_counts=self._cycle_detector.snapshot(),
            breaker=self._breaker.snapshot(),
            next_seq=self._tracer.seq,
            elapsed_ms=self._elapsed_ms(),
            mode=self._mode,
            pending_call=self._pending_call,
            mem0_context=list(self._mem0_context),
            state=self.state.snapshot(),
        )
        return cp.model_dump(mode="json")

    def _halt(self, *, status: RunStatus, reason: ReasonCode, message: str) -> Halt:
        cp = self.checkpoint(status, reason)
        self._last_checkpoint = cp
        self._status = status
        halt = Halt(status=status, reason=reason, message=message, checkpoint=cp)
        self._last_halt = halt
        self._tracer.emit(
            RunFinished,
            status=status,
            reason=reason,
            steps=self._steps,
            total_tokens=self._total_tokens,
            checkpoint=cp,
        )
        if self._metrics is not None:
            self._metrics.record_session_duration(self._elapsed_ms())
        if self._otel_span is not None:
            self._otel_span.set_attributes(
                status=status.value,
                reason=reason.value,
                steps=self._steps,
                total_tokens=self._total_tokens,
            )
            self._otel_span.set_status(
                "ERROR" if status in {RunStatus.BUDGET_EXCEEDED, RunStatus.ABORTED} else "OK",
                message,
            )
            self._otel_span.end()
        self._run_close_hooks()
        return halt

    def register_close_hook(self, hook: Callable[[], Any]) -> None:
        """Register a cleanup callback invoked when the session exits or finishes."""
        if hook not in self._close_hooks:
            self._close_hooks.append(hook)

    def _run_close_hooks(self) -> None:
        hooks = list(self._close_hooks)
        self._close_hooks.clear()
        for hook in hooks:
            hook()
        self._incident_logger.close()
        if getattr(self, "_otel_span", None) is not None:
            assert self._otel_span is not None
            self._otel_span.end()
        if getattr(self, "_baggage_ctx", None) is not None:
            assert self._baggage_ctx is not None
            with contextlib.suppress(Exception):
                self._baggage_ctx.__exit__(None, None, None)
            self._baggage_ctx = None

    def _active_guard_plugins(self) -> list[GuardPlugin]:
        if self._guard_plugins is not None:
            return list(self._guard_plugins)
        if self._plugin_registry is not None:
            from harness.plugins.base import PluginType
            from harness.plugins.guards import GuardPlugin as _GP

            return [
                p
                for p in self._plugin_registry.list(PluginType.GUARD, enabled_only=True)
                if isinstance(p, _GP)
            ]
        return []

    async def _notify_guard_triggered(
        self,
        guard_name: str,
        call: ToolCall,
        reason: ReasonCode,
        message: str,
    ) -> None:
        if self._plugin_registry is not None:
            from harness.plugins.base import LifecycleHook

            await self._plugin_registry.emit_hook(
                LifecycleHook.GUARD_TRIGGERED,
                {
                    "run_id": self.run_id,
                    "guard": guard_name,
                    "tool": call.tool,
                    "reason": reason.value,
                    "message": message,
                },
            )

    def _emit_finish_event(self, final_output: Any = None) -> RunFinished:
        if self._status is not RunStatus.RUNNING:
            raise RuntimeError(f"Cannot finish session in status {self._status.value}")
        cp = self.checkpoint(RunStatus.DONE, None)
        self._last_checkpoint = cp
        self._status = RunStatus.DONE
        if self._metrics is not None:
            self._metrics.record_session_duration(self._elapsed_ms())
        if self._otel_span is not None:
            self._otel_span.set_attributes(
                status=RunStatus.DONE.value,
                steps=self._steps,
                total_tokens=self._total_tokens,
            )
            self._otel_span.end()
        return self._tracer.emit(
            RunFinished,
            status=RunStatus.DONE,
            steps=self._steps,
            total_tokens=self._total_tokens,
            final_output=final_output,
            checkpoint=cp,
        )

    def finish(self, final_output: Any = None) -> RunFinished:
        """Complete a running session normally and emit RunFinished with conversational checkpoint."""
        try:
            ev = self._emit_finish_event(final_output)
            if self._plugin_registry is not None:
                from harness.plugins.base import LifecycleHook

                self._plugin_registry.emit_hook_sync(
                    LifecycleHook.RUN_COMPLETED,
                    {"run_id": self.run_id, "status": RunStatus.DONE.value, "steps": self._steps},
                )
            return ev
        finally:
            self._run_close_hooks()
            if self._owns_sink:
                self._tracer.close()

    async def afinish(self, final_output: Any = None) -> RunFinished:
        """Async variant of `finish()` draining background trace sinks off the event loop."""
        try:
            ev = self._emit_finish_event(final_output)
            if self._plugin_registry is not None:
                from harness.plugins.base import LifecycleHook

                await self._plugin_registry.emit_hook(
                    LifecycleHook.RUN_COMPLETED,
                    {"run_id": self.run_id, "status": RunStatus.DONE.value, "steps": self._steps},
                )
            return ev
        finally:
            self._run_close_hooks()
            if self._owns_sink:
                aclose_fn = getattr(self._tracer._sink, "aclose", None)
                if callable(aclose_fn):
                    await aclose_fn()
                else:
                    await anyio.to_thread.run_sync(self._tracer.close)

    def __enter__(self) -> Self:
        self._session_token = set_active_session(self)
        if self._plugin_registry is not None:
            from harness.plugins.base import LifecycleHook

            self._plugin_registry.emit_hook_sync(
                LifecycleHook.SESSION_STARTED,
                {"run_id": self.run_id, "task": self.task},
            )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._session_token is not None:
            reset_active_session(self._session_token)
            self._session_token = None
        if self._status is RunStatus.RUNNING:
            self.finish()
        else:
            self._run_close_hooks()
            if self._owns_sink:
                self._tracer.close()

    async def __aenter__(self) -> Self:
        self._session_token = set_active_session(self)
        if self._plugin_registry is not None:
            from harness.plugins.base import LifecycleHook

            await self._plugin_registry.emit_hook(
                LifecycleHook.SESSION_STARTED,
                {"run_id": self.run_id, "task": self.task},
            )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._session_token is not None:
            reset_active_session(self._session_token)
            self._session_token = None
        if self._status is RunStatus.RUNNING:
            await self.afinish()
        else:
            self._run_close_hooks()
            if self._owns_sink:
                aclose_fn = getattr(self._tracer._sink, "aclose", None)
                if callable(aclose_fn):
                    await aclose_fn()
                else:
                    await anyio.to_thread.run_sync(self._tracer.close)


class Harness:
    """Ergonomic facade providing `@harness.tool(...)` and `harness.session(...)`."""

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        *,
        budgets: Budgets | None = None,
        trace_dir: str | Path | None = None,
        cache_url: str | None = None,
        cache: CacheBackend | None = None,
        default_read_ttl_seconds: int | None = None,
        metrics: HarnessMetrics | None = None,
        settings: Settings | None = None,
        trace_dlq: TraceDeadLetterQueue | Path | str | None = None,
        plugin_registry: PluginRegistry | None = None,
        plugin_manager: PluginManager | None = None,
        executor_plugin: ToolExecutorPlugin | None = None,
        tool_executors: dict[str, ToolExecutorPlugin] | None = None,
        guard_plugins: Sequence[GuardPlugin] | None = None,
        memory_plugin: MemoryPlugin | None = None,
        trace_flush_interval_ms: float | None = None,
    ) -> None:
        if cache is not None and cache_url is not None:
            raise ValueError("Pass either 'cache' or 'cache_url', not both")
        self.settings = settings
        self.plugin_registry = plugin_registry or (
            plugin_manager.registry if plugin_manager is not None else None
        )
        self.plugin_manager = plugin_manager
        self.trace_flush_interval_ms = trace_flush_interval_ms
        if (
            plugin_manager is not None
            and plugin_manager.trace_multiplexer is not None
        ):
            if metrics is not None:
                plugin_manager.trace_multiplexer._metrics = metrics
            if trace_flush_interval_ms is not None:
                plugin_manager.trace_multiplexer.set_flush_interval(trace_flush_interval_ms)
        self.recorded_spans: list[TraceSpanCompleted] = []
        self.executor_plugin = executor_plugin or (
            plugin_manager.tool_executor if plugin_manager is not None else None
        )
        self.tool_executors: dict[str, ToolExecutorPlugin] = dict(tool_executors or {})
        self.guard_plugins: list[GuardPlugin] | None = (
            list(guard_plugins) if guard_plugins is not None else None
        )
        self.memory_plugin = memory_plugin or (
            plugin_manager.memory_plugin if plugin_manager is not None else None
        )
        self.registry = registry or ToolRegistry()
        self.default_budgets = budgets
        resolved_trace_dir = trace_dir if trace_dir is not None else (settings.trace_dir if settings is not None else None)
        self.trace_dir = Path(resolved_trace_dir) if resolved_trace_dir is not None else None
        if isinstance(trace_dlq, TraceDeadLetterQueue):
            self.trace_dlq: TraceDeadLetterQueue | None = trace_dlq
        elif trace_dlq is not None:
            self.trace_dlq = TraceDeadLetterQueue(trace_dlq)
        elif self.trace_dir is not None:
            self.trace_dlq = TraceDeadLetterQueue(self.trace_dir / "dlq" / "failed_traces.jsonl")
        else:
            self.trace_dlq = None
        resolved_cache: CacheBackend | None = cache
        effective_cache_url = cache_url
        if resolved_cache is None and effective_cache_url is None and settings is not None and settings.cache_url:
            effective_cache_url = settings.cache_url
        if resolved_cache is None and effective_cache_url:
            from harness.cache import cache_from_url

            resolved_cache = cache_from_url(effective_cache_url)
        self.cache: CacheBackend | None = resolved_cache
        self.default_read_ttl_seconds = default_read_ttl_seconds
        self.metrics = metrics

    @overload
    def tool(self, fn: _F) -> _F: ...

    @overload
    def tool(
        self,
        fn: None = None,
        *,
        name: str | None = None,
        schema: type[BaseModel] | None = None,
        output_schema: type[BaseModel] | None = None,
        version: str = "1",
        side_effect: SideEffect = SideEffect.WRITE,
        idempotent: bool | None = None,
        timeout_ms: int = 5_000,
        retries: int = 0,
        max_output_bytes: int = 65_536,
        requires: Sequence[str] = (),
        pre: Sequence[PreContractFn] = (),
        pre_flight: Sequence[PreContractFn] = (),
        post: Sequence[PostContractFn] = (),
        post_flight: Sequence[PostContractFn] = (),
        max_calls: int | None = None,
        budget: int | None = None,
        allowed: bool = True,
        state_updater: StateUpdaterFn | None = None,
        allow_repeat: int = 0,
        untrusted: bool | None = None,
        allow_when_tainted: bool = False,
        breaker_threshold: int | None = None,
        breaker_cooldown_ms: int | None = None,
        ttl_seconds: int | None = None,
        depends_on_state: Sequence[str] = (),
        require_session: bool = False,
        raise_on_repair: bool = False,
    ) -> Callable[[_F], _F]: ...

    def tool(
        self,
        fn: _F | None = None,
        *,
        name: str | None = None,
        schema: type[BaseModel] | None = None,
        output_schema: type[BaseModel] | None = None,
        version: str = "1",
        side_effect: SideEffect = SideEffect.WRITE,
        idempotent: bool | None = None,
        timeout_ms: int = 5_000,
        retries: int = 0,
        max_output_bytes: int = 65_536,
        requires: Sequence[str] = (),
        pre: Sequence[PreContractFn] = (),
        pre_flight: Sequence[PreContractFn] = (),
        post: Sequence[PostContractFn] = (),
        post_flight: Sequence[PostContractFn] = (),
        max_calls: int | None = None,
        budget: int | None = None,
        allowed: bool = True,
        state_updater: StateUpdaterFn | None = None,
        allow_repeat: int = 0,
        untrusted: bool | None = None,
        allow_when_tainted: bool = False,
        breaker_threshold: int | None = None,
        breaker_cooldown_ms: int | None = None,
        ttl_seconds: int | None = None,
        depends_on_state: Sequence[str] = (),
        require_session: bool = False,
        raise_on_repair: bool = False,
    ) -> Any:
        return tool(
            cast(Any, fn),
            name=name,
            schema=schema,
            output_schema=output_schema,
            version=version,
            side_effect=side_effect,
            idempotent=idempotent,
            timeout_ms=timeout_ms,
            retries=retries,
            max_output_bytes=max_output_bytes,
            requires=requires,
            pre=pre,
            pre_flight=pre_flight,
            post=post,
            post_flight=post_flight,
            max_calls=max_calls,
            budget=budget,
            allowed=allowed,
            state_updater=state_updater,
            allow_repeat=allow_repeat,
            untrusted=untrusted,
            allow_when_tainted=allow_when_tainted,
            breaker_threshold=breaker_threshold,
            breaker_cooldown_ms=breaker_cooldown_ms,
            ttl_seconds=ttl_seconds,
            depends_on_state=depends_on_state,
            registry=self.registry,
            require_session=require_session,
            raise_on_repair=raise_on_repair,
        )

    def trace_span(
        self,
        span_name: str,
        *,
        attributes: dict[str, Any] | None = None,
        session: Session | None = None,
    ) -> TraceSpanContext:
        """Async context manager bracketing async operations with latency & outcome capture."""
        return TraceSpanContext(
            span_name,
            attributes=attributes,
            session=session,
            harness=self,
        )

    def session(self, **kwargs: Any) -> Session:
        opts = dict(kwargs)
        async_trace = bool(opts.pop("async_trace", False))
        flush_override = opts.pop("trace_flush_interval_ms", self.trace_flush_interval_ms)
        if (
            flush_override is not None
            and self.plugin_manager is not None
            and self.plugin_manager.trace_multiplexer is not None
        ):
            self.plugin_manager.trace_multiplexer.set_flush_interval(float(flush_override))
        if opts.get("budgets") is None and self.default_budgets is not None:
            opts["budgets"] = self.default_budgets
        if opts.get("cache") is None and self.cache is not None:
            opts["cache"] = self.cache
        if opts.get("default_read_ttl_seconds") is None and self.default_read_ttl_seconds is not None:
            opts["default_read_ttl_seconds"] = self.default_read_ttl_seconds
        if opts.get("metrics") is None and self.metrics is not None:
            opts["metrics"] = self.metrics
        if opts.get("plugin_registry") is None and self.plugin_registry is not None:
            opts["plugin_registry"] = self.plugin_registry
        if opts.get("executor_plugin") is None and self.executor_plugin is not None:
            opts["executor_plugin"] = self.executor_plugin
        if opts.get("tool_executors") is None and self.tool_executors:
            opts["tool_executors"] = dict(self.tool_executors)
        if opts.get("guard_plugins") is None and self.guard_plugins is not None:
            opts["guard_plugins"] = list(self.guard_plugins)
        if opts.get("memory_plugin") is None and self.memory_plugin is not None:
            opts["memory_plugin"] = self.memory_plugin
        if (
            opts.get("sink") is None
            and self.trace_dir is None
            and self.plugin_manager is not None
            and self.plugin_manager.trace_multiplexer is not None
        ):
            opts["sink"] = self.plugin_manager.trace_multiplexer.as_trace_sink()
            opts["_owns_sink"] = True
        if opts.get("sink") is None and self.trace_dir is not None:
            run_id = opts.get("run_id") or f"run_{uuid.uuid4().hex[:12]}"
            opts["run_id"] = run_id
            sink_cls: type[AsyncJsonlSink | JsonlSink] = (
                AsyncJsonlSink if async_trace else JsonlSink
            )
            dlq_obj = opts.get("dlq") if "dlq" in opts else self.trace_dlq
            opts["sink"] = sink_cls.for_run(self.trace_dir, run_id, dlq=dlq_obj)
            opts["_owns_sink"] = True
            if dlq_obj is not None:
                opts.setdefault("dlq", dlq_obj)
            opts.setdefault("security_log_path", self.trace_dir.parent / "security_incidents.jsonl")
        return Session(self.registry, **opts)

    def resume(self, checkpoint: dict[str, Any] | str | Checkpoint, **kwargs: Any) -> Session:
        opts = dict(kwargs)
        if opts.get("cache") is None and self.cache is not None:
            opts["cache"] = self.cache
        if opts.get("metrics") is None and self.metrics is not None:
            opts["metrics"] = self.metrics
        return Session.from_checkpoint(self.registry, checkpoint, **opts)

    def from_checkpoint(self, checkpoint: dict[str, Any] | str | Checkpoint, **kwargs: Any) -> Session:
        return self.resume(checkpoint, **kwargs)

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        *,
        registry: ToolRegistry | None = None,
        budgets: Budgets | None = None,
        trace_dir: str | Path | None = None,
        strict_env: bool = False,
    ) -> Harness:
        """Build and initialize a `Harness` cleanly from a declarative plugin YAML file."""
        from harness.plugins.config import PluginManager

        manager = PluginManager.from_yaml(path, strict_env=strict_env)
        _run_coro_sync(manager.start)
        return cls(
            registry=registry,
            budgets=budgets,
            trace_dir=trace_dir,
            cache=manager.cache_primary,
            plugin_manager=manager,
        )

    @classmethod
    async def afrom_config(
        cls,
        path: str | Path,
        *,
        registry: ToolRegistry | None = None,
        budgets: Budgets | None = None,
        trace_dir: str | Path | None = None,
        strict_env: bool = False,
    ) -> Harness:
        """Async variant of `Harness.from_config(...)` for use inside an active event loop."""
        from harness.plugins.config import PluginManager

        manager = PluginManager.from_yaml(path, strict_env=strict_env)
        await manager.start()
        return cls(
            registry=registry,
            budgets=budgets,
            trace_dir=trace_dir,
            cache=manager.cache_primary,
            plugin_manager=manager,
        )

    def continue_turn(
        self, checkpoint: dict[str, Any] | str | Checkpoint, *, task: str, **kwargs: Any
    ) -> Session:
        opts = dict(kwargs)
        if opts.get("cache") is None and self.cache is not None:
            opts["cache"] = self.cache
        if opts.get("metrics") is None and self.metrics is not None:
            opts["metrics"] = self.metrics
        return Session.continue_turn(self.registry, checkpoint, task=task, **opts)
