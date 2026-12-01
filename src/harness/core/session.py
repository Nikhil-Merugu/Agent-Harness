"""Session runtime: the deterministic CPU around the caller's agent loop."""
from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import time
import uuid
from collections.abc import Callable, Coroutine, Sequence
from types import TracebackType
from typing import Any, Self, TypeVar, cast, overload

import anyio
import anyio.from_thread
from pydantic import BaseModel, ValidationError

from harness.core.hashing import args_hash, strict_json_loads
from harness.core.models import (
    Budgets,
    ContractViolation,
    ExecuteResult,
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
from harness.guards.budget import BudgetGuard
from harness.guards.contracts import PostContractGuard, PreContractGuard
from harness.guards.policy import ArgPolicyFn, PolicyGuard
from harness.guards.schema import (
    SchemaGuard,
    _format_validation_error,
    parse_tool_call,
    validate_tool_args,
)
from harness.tools.decorator import reset_active_session, set_active_session, tool
from harness.tools.executor import ToolExecutor
from harness.tools.registry import (
    PostContractFn,
    PreContractFn,
    StateUpdaterFn,
    ToolRegistry,
)
from harness.trace.events import (
    GuardVerdict,
    ModelProposed,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolStarted,
)
from harness.trace.writer import MemorySink, Tracer, TraceSink

_HALT_BUDGET_REASONS = frozenset({
    ReasonCode.BUDGET_STEPS,
    ReasonCode.BUDGET_TOKENS,
    ReasonCode.BUDGET_WALL_TIME,
    ReasonCode.BUDGET_TOOL_CALLS,
})

_T = TypeVar("_T")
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
        output_schema: type[BaseModel] | None = None,
        sink: TraceSink | None = None,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        allowed_tools: Sequence[str] | None = None,
        denied_tools: Sequence[str] = (),
        arg_policies: Sequence[ArgPolicyFn] = (),
        executor: ToolExecutor | None = None,
    ) -> None:
        resolved_run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        _validate_identifier(resolved_run_id)

        self.run_id = resolved_run_id
        self.registry = registry
        self.task = task
        self.budgets = budgets or Budgets()
        self.state = state if isinstance(state, SessionState) else SessionState(state)
        self.output_schema = output_schema
        self.sink: TraceSink = sink if sink is not None else MemorySink()
        self._owns_sink = sink is None
        self._monotonic = monotonic
        self._start_monotonic = monotonic()
        self._tracer = Tracer(resolved_run_id, self.sink, clock=clock)

        self._status = RunStatus.RUNNING
        self._steps = 0
        self._tool_calls = 0
        self._total_tokens = 0
        self._repairs = 0
        self._per_tool_calls: dict[str, int] = {}
        self._completed_tools: set[str] = set()
        self._last_halt: Halt | None = None

        self._allowed_tools = frozenset(allowed_tools) if allowed_tools is not None else None
        self._denied_tools = frozenset(denied_tools)
        self._schema_guard = SchemaGuard()
        self._pre_guard = PreContractGuard()
        self._post_guard = PostContractGuard()
        self._policy_guard = PolicyGuard(arg_policies)
        self._budget_guard = BudgetGuard()
        self._executor = executor or ToolExecutor(monotonic=monotonic)
        self._session_token: Any = None

        self._tracer.emit(
            RunStarted,
            task=self.task,
            budgets=self.budgets,
            initial_state=self.state.snapshot(),
        )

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

    def _elapsed_ms(self) -> float:
        return max(0.0, (self._monotonic() - self._start_monotonic) * 1000.0)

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

        # 5. Policy guard.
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

        # 7. Execute tool + post-flight contracts + state diff + trace.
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

        self._tracer.emit(
            ToolStarted,
            step=step,
            call=call,
            args_hash=call_hash,
            state_hash_before=before_hash,
        )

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

        if outcome.ok:
            self._completed_tools.add(call.tool)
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
            cache_hit=False,
            latency_ms=latency_ms,
            token_cost=0,
            state_diff=diff,
            state_hash_after=after_hash,
        )

        if outcome.ok:
            return Ok(
                value=outcome.output,
                call_id=call.call_id,
                tool=call.tool,
                cached=False,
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

    def finalize_sync(self, raw_output: Any) -> ExecuteResult:
        """Synchronous wrapper over `await session.finalize(raw_output)`."""
        return _run_coro_sync(functools.partial(self.finalize, raw_output))

    async def finalize(self, raw_output: Any) -> ExecuteResult:
        """Validate the agent's final response against `output_schema` and close the run."""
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
        if self.output_schema is None:
            self.finish(final_output=raw_output)
            return Ok(value=raw_output, call_id="finalize", tool="finalize")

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
        """Serialize the current session counters and state into a resumable checkpoint."""
        return {
            "run_id": self.run_id,
            "status": status.value,
            "reason": reason.value,
            "step": self._steps,
            "tool_calls": self._tool_calls,
            "total_tokens": self._total_tokens,
            "repairs": self._repairs,
            "per_tool_calls": dict(self._per_tool_calls),
            "completed_tools": sorted(self._completed_tools),
            "state": self.state.snapshot(),
        }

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
        return halt

    def finish(self, final_output: Any = None) -> RunFinished:
        """Complete a running session normally and emit RunFinished."""
        if self._status is not RunStatus.RUNNING:
            raise RuntimeError(f"Cannot finish session in status {self._status.value}")
        self._status = RunStatus.DONE
        ev = self._tracer.emit(
            RunFinished,
            status=RunStatus.DONE,
            steps=self._steps,
            total_tokens=self._total_tokens,
            final_output=final_output,
        )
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
        elif self._owns_sink:
            self._tracer.close()


class Harness:
    """Ergonomic facade providing `@harness.tool(...)` and `harness.session(...)`."""

    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self.registry = registry or ToolRegistry()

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
        side_effect: SideEffect = SideEffect.READ,
        idempotent: bool | None = None,
        timeout_ms: int = 5_000,
        retries: int = 0,
        max_output_bytes: int = 65_536,
        requires: Sequence[str] = (),
        pre: Sequence[PreContractFn] = (),
        post: Sequence[PostContractFn] = (),
        max_calls: int | None = None,
        budget: int | None = None,
        allowed: bool = True,
        state_updater: StateUpdaterFn | None = None,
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
        side_effect: SideEffect = SideEffect.READ,
        idempotent: bool | None = None,
        timeout_ms: int = 5_000,
        retries: int = 0,
        max_output_bytes: int = 65_536,
        requires: Sequence[str] = (),
        pre: Sequence[PreContractFn] = (),
        post: Sequence[PostContractFn] = (),
        max_calls: int | None = None,
        budget: int | None = None,
        allowed: bool = True,
        state_updater: StateUpdaterFn | None = None,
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
            post=post,
            max_calls=max_calls,
            budget=budget,
            allowed=allowed,
            state_updater=state_updater,
            registry=self.registry,
            require_session=require_session,
            raise_on_repair=raise_on_repair,
        )

    def session(self, **kwargs: Any) -> Session:
        return Session(self.registry, **kwargs)
