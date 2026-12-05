"""Session runtime: the deterministic CPU around the caller's agent loop."""
from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import time
import uuid
from collections.abc import Callable, Coroutine, Sequence
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self, TypeVar, cast, overload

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
from harness.guards.breaker import CircuitBreaker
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
from harness.guards.taint import TaintGuard, detect_injection_signals
from harness.tools.decorator import reset_active_session, set_active_session, tool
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
    ModelProposed,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolStarted,
)
from harness.trace.writer import JsonlSink, MemorySink, Tracer, TraceSink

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
    from harness.cache import CacheBackend
    from harness.skills.loader import SkillDefinition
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
        tainted: bool = False,
        taint_sources: Sequence[str] = (),
        mode: ExecutionMode | str = ExecutionMode.AUTONOMOUS,
        approved_call_id: str | None = None,
        parent_run_id: str | None = None,
        spawn_depth: int = 0,
        skill: SkillDefinition | None = None,
        goal_check: GoalCheckFn | None = None,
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
        self._tracer = Tracer(resolved_run_id, self.sink, clock=clock, start_seq=_start_seq)

        self._status = RunStatus.RUNNING
        self._steps = 0
        self._tool_calls = 0
        self._total_tokens = 0
        self._repairs = 0
        self._per_tool_calls: dict[str, int] = {}
        self._completed_tools: set[str] = set()
        self._last_halt: Halt | None = None

        self._is_tainted = bool(tainted)
        self._taint_sources: list[str] = list(dict.fromkeys(taint_sources))
        self._taint_all_reads = taint_all_reads
        self._halt_on_circuit_open = halt_on_circuit_open
        self._halt_on_tainted_write = halt_on_tainted_write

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
        clear_taint: bool = False,
        reset_repairs: bool = False,
        reset_cycles: bool = False,
        state_update: dict[str, Any] | None = None,
        state_patch: dict[str, Any] | None = None,
        mode: ExecutionMode | str | None = None,
        approved_call_id: str | None = None,
    ) -> Session:
        """Restore a HALTED_NEEDS_HUMAN or BUDGET_EXCEEDED run from a validated Checkpoint."""
        if budgets is not None and budget_override is not None:
            raise ValueError("Pass either 'budgets' or 'budget_override', not both")
        if state_update is not None and state_patch is not None:
            raise ValueError("Pass either 'state_update' or 'state_patch', not both")

        if isinstance(checkpoint, Checkpoint):
            cp = checkpoint
        elif isinstance(checkpoint, str):
            cp = Checkpoint.model_validate_json(checkpoint)
        else:
            cp = Checkpoint.model_validate(checkpoint)

        if cp.status.value not in _RESUMABLE_STATUSES:
            raise ValueError(f"Checkpoint status {cp.status.value!r} is not resumable")

        effective_budgets = budget_override if budget_override is not None else budgets
        restored_budgets = effective_budgets or cp.budgets
        effective_state_update = state_patch if state_patch is not None else state_update
        if prior_events is not None:
            start_seq = max((e.seq for e in prior_events if e.run_id == cp.run_id), default=-1) + 1
        else:
            start_seq = cp.next_seq

        tainted = False if clear_taint else cp.is_tainted
        taint_sources = [] if clear_taint else list(cp.taint_sources)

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
            tainted=tainted,
            taint_sources=taint_sources,
            mode=ExecutionMode(mode) if mode is not None else cp.mode,
            approved_call_id=approved_call_id,
            _start_seq=start_seq,
            _emit_run_started=False,
            _prior_elapsed_ms=cp.elapsed_ms,
        )
        session._steps = cp.step
        session._tool_calls = cp.tool_calls
        session._total_tokens = cp.total_tokens
        session._repairs = 0 if reset_repairs else cp.repairs
        session._per_tool_calls = dict(cp.per_tool_calls)
        session._completed_tools = set(cp.completed_tools)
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
        session._tracer.emit(
            GuardVerdict,
            step=session._steps,
            guard="resume",
            call_id=None,
            verdict=Verdict.allow(),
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
    def status(self) -> RunStatus:
        return self._status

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

    def set_goal_check(self, goal_check: GoalCheckFn | None) -> None:
        """Bind or clear the session's post-execution Goal-Check hook."""
        self._goal_check = goal_check

    @property
    def remaining_steps(self) -> int:
        return max(0, self.budgets.max_steps - self._steps)

    @property
    def remaining_tool_calls(self) -> int:
        return max(0, self.budgets.max_tool_calls - self._tool_calls)

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.budgets.max_tokens - self._total_tokens)

    @property
    def remaining_wall_time_ms(self) -> int:
        return max(0, int(self.budgets.max_wall_time_ms - self._elapsed_ms()))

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

    def consume_child_usage(
        self,
        *,
        steps: int = 0,
        tool_calls: int = 0,
        tokens: int = 0,
        child_tainted: bool = False,
        child_label: str = "subagent",
    ) -> None:
        """Deduct actual sub-agent usage from parent counters and propagate child taint."""
        self._steps += max(0, steps)
        self._tool_calls += max(0, tool_calls)
        self._total_tokens += max(0, tokens)
        if child_tainted:
            self.mark_tainted(child_label)

    def mark_tainted(self, source: str) -> None:
        """Mark the session as tainted by untrusted content from `source`."""
        self._is_tainted = True
        if source not in self._taint_sources:
            self._taint_sources.append(source)

    def _elapsed_ms(self) -> float:
        return self._prior_elapsed_ms + max(0.0, (self._monotonic() - self._start_monotonic) * 1000.0)

    def record_model_turn(self, turn: ModelTurn) -> None:
        """Record an optional LLM proposal turn for token accounting and trace replay."""
        self._total_tokens += turn.usage.total
        self._tracer.emit(
            ModelProposed,
            step=self._steps,
            text=turn.text,
            usage=turn.usage,
            latency_ms=turn.latency_ms,
        )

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
        pre_budget = self._check_run_budgets(estimated_tokens=estimated_tokens)
        if pre_budget is not None:
            self._tracer.emit(
                GuardVerdict,
                step=step,
                guard=self._budget_guard.name,
                call_id=call_id,
                verdict=pre_budget,
            )
            assert pre_budget.reason is not None
            return self._halt(
                status=RunStatus.BUDGET_EXCEEDED,
                reason=pre_budget.reason,
                message=pre_budget.message,
            )

        # 1. Parse raw call proposal (handles truncated/malformed JSON safely).
        parsed = parse_tool_call(raw_call, default_call_id=call_id)
        if isinstance(parsed, ContractViolation):
            self._steps += 1
            verdict = Verdict.repair(parsed.code, parsed.message)
            self._tracer.emit(
                GuardVerdict,
                step=step,
                guard="parse",
                call_id=call_id,
                verdict=verdict,
            )
            return self._handle_repair(parsed, step=step)

        call = parsed

        # 2. Tool lookup.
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
            self._tracer.emit(
                GuardVerdict,
                step=step,
                guard="registry",
                call_id=call.call_id,
                verdict=Verdict.reject(violation.code, violation.message),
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
            per_tool_calls=dict(self._per_tool_calls),
            allowed_tools=self._allowed_tools,
            denied_tools=self._denied_tools,
        )

        # 3. Schema guard.
        schema_verdict = self._schema_guard.check(ctx)
        self._tracer.emit(
            GuardVerdict,
            step=step,
            guard=self._schema_guard.name,
            call_id=call.call_id,
            verdict=schema_verdict,
        )
        if schema_verdict.kind is not VerdictKind.ALLOW:
            self._steps += 1
            assert schema_verdict.reason is not None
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
        pre_verdict, pre_violation = self._pre_guard.evaluate(ctx)
        self._tracer.emit(
            GuardVerdict,
            step=step,
            guard=self._pre_guard.name,
            call_id=call.call_id,
            verdict=pre_verdict,
        )
        if pre_verdict.kind is VerdictKind.REPAIR:
            self._steps += 1
            assert pre_violation is not None
            repair_violation = pre_violation.model_copy(update={"recoverable": True})
            return self._handle_repair(repair_violation, step=step, call_id=call.call_id)
        if pre_verdict.kind is VerdictKind.REJECT:
            self._steps += 1
            assert pre_violation is not None
            return pre_violation.model_copy(update={"recoverable": False})

        # 5. Policy, execution-mode & taint guards.
        policy_verdict, policy_violation = self._policy_guard.evaluate(ctx)
        self._tracer.emit(
            GuardVerdict,
            step=step,
            guard=self._policy_guard.name,
            call_id=call.call_id,
            verdict=policy_verdict,
        )
        if policy_verdict.kind is not VerdictKind.ALLOW:
            self._steps += 1
            assert policy_violation is not None
            return policy_violation.model_copy(update={"recoverable": False})

        if self._mode is ExecutionMode.PLAN and spec.side_effect is SideEffect.WRITE:
            msg = f"PLAN mode forbids SideEffect.WRITE tool '{call.tool}'"
            self._tracer.emit(
                GuardVerdict,
                step=step,
                guard="mode.plan",
                call_id=call.call_id,
                verdict=Verdict.reject(ReasonCode.TOOL_NOT_ALLOWED, msg),
            )
            self._steps += 1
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
                self._tracer.emit(
                    GuardVerdict,
                    step=step,
                    guard="mode.supervised",
                    call_id=call.call_id,
                    verdict=Verdict.allow(),
                )
            else:
                msg = f"SUPERVISED mode requires human approval for '{call.tool}'"
                self._pending_call = {
                    "call_id": call.call_id,
                    "tool": call.tool,
                    "args": dict(call.args),
                }
                self._tracer.emit(
                    GuardVerdict,
                    step=step,
                    guard="mode.supervised",
                    call_id=call.call_id,
                    verdict=Verdict.reject(ReasonCode.TOOL_NOT_ALLOWED, msg),
                )
                return self._halt(
                    status=RunStatus.HALTED_NEEDS_HUMAN,
                    reason=ReasonCode.TOOL_NOT_ALLOWED,
                    message=msg,
                )

        taint_verdict, taint_violation = self._taint_guard.evaluate(
            ctx,
            is_tainted=self._is_tainted,
            taint_sources=self.taint_sources,
        )
        self._tracer.emit(
            GuardVerdict,
            step=step,
            guard=self._taint_guard.name,
            call_id=call.call_id,
            verdict=taint_verdict,
        )
        if taint_verdict.kind is not VerdictKind.ALLOW:
            assert taint_violation is not None
            if self._halt_on_tainted_write:
                return self._halt(
                    status=RunStatus.HALTED_NEEDS_HUMAN,
                    reason=taint_violation.code,
                    message=taint_violation.message,
                )
            self._steps += 1
            return taint_violation

        # 6. Budget & per-tool rate-limit guard.
        budget_verdict = self._budget_guard.check(ctx)
        self._tracer.emit(
            GuardVerdict,
            step=step,
            guard=self._budget_guard.name,
            call_id=call.call_id,
            verdict=budget_verdict,
        )
        if budget_verdict.kind is not VerdictKind.ALLOW:
            assert budget_verdict.reason is not None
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
        cycle_verdict = self._cycle_detector.check(ctx)
        self._tracer.emit(
            GuardVerdict,
            step=step,
            guard=self._cycle_detector.name,
            call_id=call.call_id,
            verdict=cycle_verdict,
        )
        if cycle_verdict.kind is not VerdictKind.ALLOW:
            assert cycle_verdict.reason is not None
            return self._halt(
                status=RunStatus.HALTED_NEEDS_HUMAN,
                reason=cycle_verdict.reason,
                message=cycle_verdict.message,
            )

        breaker_verdict = self._breaker.check(ctx)
        self._tracer.emit(
            GuardVerdict,
            step=step,
            guard=self._breaker.name,
            call_id=call.call_id,
            verdict=breaker_verdict,
        )
        if breaker_verdict.kind is not VerdictKind.ALLOW:
            assert breaker_verdict.reason is not None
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

        if self._cache is not None:
            from harness.cache import compute_cache_key, resolve_cache_policy

            cacheable, cache_ttl_seconds = resolve_cache_policy(
                spec, default_read_ttl_seconds=self._default_read_ttl_seconds
            )
            if cacheable:
                cache_key = compute_cache_key(spec, validated_args, before_state)
                t_cache = time.perf_counter()
                cached_entry = await self._cache.get(cache_key)
                if cached_entry is not None:
                    cache_hit = True
                    latency_ms = max(0.0, (time.perf_counter() - t_cache) * 1000.0)
                    outcome = ToolOutcome(ok=True, output=cached_entry.output)
                    self._tracer.emit(
                        GuardVerdict,
                        step=step,
                        guard="cache",
                        call_id=call.call_id,
                        verdict=Verdict(kind=VerdictKind.ALLOW, message="cache_hit"),
                    )

        if outcome is None:
            outcome, latency_ms = await self._executor.run(spec, validated_args)

        post_violation: ContractViolation | None = None
        if outcome.ok:
            post_verdict, post_violation = self._post_guard.evaluate(
                call, spec, outcome.output, before_state
            )
            self._tracer.emit(
                GuardVerdict,
                step=step,
                guard=self._post_guard.name,
                call_id=call.call_id,
                verdict=post_verdict,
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
        signals = detect_injection_signals(scanned_payload)
        if signals:
            self._tracer.emit(
                GuardVerdict,
                step=step,
                guard="taint.scanner",
                call_id=call.call_id,
                verdict=Verdict(
                    kind=VerdictKind.ALLOW,
                    message=f"heuristic_signals={','.join(signals)}",
                ),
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
            self._breaker.record_failure(call.tool, failure_threshold=spec.breaker_threshold)
            # A subsequent failed call invalidates prior dependency completion.
            self._completed_tools.discard(call.tool)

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

    def checkpoint(self, status: RunStatus, reason: ReasonCode) -> dict[str, Any]:
        """Serialize the current session counters, guards, and state into a checkpoint."""
        cp = Checkpoint(
            run_id=self.run_id,
            status=status,
            reason=reason,
            step=self._steps,
            tool_calls=self._tool_calls,
            total_tokens=self._total_tokens,
            repairs=self._repairs,
            per_tool_calls=dict(self._per_tool_calls),
            completed_tools=sorted(self._completed_tools),
            budgets=self.budgets,
            is_tainted=self._is_tainted,
            taint_sources=list(self._taint_sources),
            cycle_counts=self._cycle_detector.snapshot(),
            breaker=self._breaker.snapshot(),
            next_seq=self._tracer.seq,
            elapsed_ms=self._elapsed_ms(),
            mode=self._mode,
            pending_call=self._pending_call,
            state=self.state.snapshot(),
        )
        return cp.model_dump(mode="json")

    def _halt(self, *, status: RunStatus, reason: ReasonCode, message: str) -> Halt:
        cp = self.checkpoint(status, reason)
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

    def finish(self, final_output: Any = None) -> RunFinished:
        """Complete a running session normally and emit RunFinished."""
        if self._status is not RunStatus.RUNNING:
            raise RuntimeError(f"Cannot finish session in status {self._status.value}")
        self._status = RunStatus.DONE
        try:
            ev = self._tracer.emit(
                RunFinished,
                status=RunStatus.DONE,
                steps=self._steps,
                total_tokens=self._total_tokens,
                final_output=final_output,
            )
        finally:
            self._run_close_hooks()
            if self._owns_sink:
                self._tracer.close()
        return ev

    def __enter__(self) -> Self:
        self._session_token = set_active_session(self)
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
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)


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
    ) -> None:
        if cache is not None and cache_url is not None:
            raise ValueError("Pass either 'cache' or 'cache_url', not both")
        self.registry = registry or ToolRegistry()
        self.default_budgets = budgets
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        resolved_cache: CacheBackend | None = cache
        if resolved_cache is None and cache_url:
            from harness.cache import cache_from_url

            resolved_cache = cache_from_url(cache_url)
        self.cache: CacheBackend | None = resolved_cache
        self.default_read_ttl_seconds = default_read_ttl_seconds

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

    def session(self, **kwargs: Any) -> Session:
        opts = dict(kwargs)
        if opts.get("budgets") is None and self.default_budgets is not None:
            opts["budgets"] = self.default_budgets
        if opts.get("cache") is None and self.cache is not None:
            opts["cache"] = self.cache
        if opts.get("default_read_ttl_seconds") is None and self.default_read_ttl_seconds is not None:
            opts["default_read_ttl_seconds"] = self.default_read_ttl_seconds
        if opts.get("sink") is None and self.trace_dir is not None:
            run_id = opts.get("run_id") or f"run_{uuid.uuid4().hex[:12]}"
            opts["run_id"] = run_id
            opts["sink"] = JsonlSink.for_run(self.trace_dir, run_id)
            opts["_owns_sink"] = True
        return Session(self.registry, **opts)

    def resume(self, checkpoint: dict[str, Any] | str | Checkpoint, **kwargs: Any) -> Session:
        opts = dict(kwargs)
        if opts.get("cache") is None and self.cache is not None:
            opts["cache"] = self.cache
        return Session.from_checkpoint(self.registry, checkpoint, **opts)

    def from_checkpoint(self, checkpoint: dict[str, Any] | str | Checkpoint, **kwargs: Any) -> Session:
        return self.resume(checkpoint, **kwargs)
