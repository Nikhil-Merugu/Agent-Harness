"""Zero-rewrite @tool decorator over ToolRegistry and Session.execute()."""
from __future__ import annotations

import functools
import inspect
import uuid
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, TypeVar, overload

from pydantic import BaseModel

from harness.core.errors import HarnessHaltError, HarnessViolationError
from harness.core.models import (
    ContractViolation,
    ExecuteResult,
    Halt,
    Ok,
    RunStatus,
    SideEffect,
    ToolCall,
)
from harness.tools.registry import (
    PostContractFn,
    PreContractFn,
    StateUpdaterFn,
    ToolRegistry,
    ToolSpec,
    derive_input_model,
)

if TYPE_CHECKING:
    from harness.core.session import Session

_active_session: ContextVar[Session | None] = ContextVar("harness_active_session", default=None)
F = TypeVar("F", bound=Callable[..., Any])


def get_active_session() -> Session | None:
    return _active_session.get()


def set_active_session(session: Session | None) -> Any:
    return _active_session.set(session)


def reset_active_session(token: Any) -> None:
    _active_session.reset(token)


def _handle_result(
    result: ExecuteResult,
    session: Session,
    *,
    raise_on_repair: bool,
) -> Any:
    if isinstance(result, Ok):
        return result.value
    if isinstance(result, ContractViolation):
        if result.recoverable:
            if raise_on_repair:
                raise HarnessViolationError(result)
            return result.render()
        halt = Halt(
            status=RunStatus.ABORTED,
            reason=result.code,
            message=result.message,
            checkpoint=session.checkpoint(RunStatus.ABORTED, result.code),
        )
        raise HarnessHaltError(halt)
    if isinstance(result, Halt):
        raise HarnessHaltError(result)
    raise AssertionError(f"Unexpected result type: {type(result)!r}")


@overload
def tool(fn: F) -> F: ...


@overload
def tool(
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
    registry: ToolRegistry | None = None,
    require_session: bool = False,
    raise_on_repair: bool = False,
) -> Callable[[F], F]: ...


def tool(
    fn: Callable[..., Any] | None = None,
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
    registry: ToolRegistry | None = None,
    require_session: bool = False,
    raise_on_repair: bool = False,
) -> Any:
    """Wrap a sync or async function with harness contracts and optional registry binding.

    When called directly as a Python function:
    - Routes through the active Session (or an isolated single-call Session unless
      `require_session=True`, in which case calling outside a Session raises `RuntimeError`).
    - Returns the unwrapped tool output on `Ok`.
    - Returns `ContractViolation.render()` on `REPAIR` verdicts (unless `raise_on_repair=True`).
    - Raises `HarnessHaltError` (with `.checkpoint`) on `REJECT` or `Halt`.
    """
    if pre and pre_flight:
        raise ValueError("Pass either 'pre' or 'pre_flight', not both")
    if post and post_flight:
        raise ValueError("Pass either 'post' or 'post_flight', not both")
    resolved_pre = pre_flight if pre_flight else pre
    resolved_post = post_flight if post_flight else post
    effective_max_calls = max_calls if max_calls is not None else budget

    def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or target.__name__
        input_model = schema or derive_input_model(target, name=tool_name)
        spec = ToolSpec(
            name=tool_name,
            fn=target,
            input_model=input_model,
            output_model=output_schema,
            version=version,
            side_effect=side_effect,
            idempotent=idempotent,
            timeout_ms=timeout_ms,
            retries=retries,
            max_output_bytes=max_output_bytes,
            requires=tuple(requires),
            pre=tuple(resolved_pre),
            post=tuple(resolved_post),
            max_calls=effective_max_calls,
            allowed=allowed,
            state_updater=state_updater,
            allow_repeat=allow_repeat,
            untrusted=untrusted,
            allow_when_tainted=allow_when_tainted,
            breaker_threshold=breaker_threshold,
            breaker_cooldown_ms=breaker_cooldown_ms,
            ttl_seconds=ttl_seconds,
            depends_on_state=tuple(depends_on_state),
        )
        if registry is not None:
            registry.register(spec)

        sig = inspect.signature(target)

        def _build_call(args: tuple[Any, ...], kwargs: dict[str, Any]) -> ToolCall | ContractViolation:
            try:
                bound = sig.bind(*args, **kwargs)
                call_args = dict(bound.arguments)
            except TypeError as exc:
                return ContractViolation(
                    code=ReasonCode.SCHEMA_INVALID,
                    tool=tool_name,
                    message=str(exc),
                    hint="Fix the function arguments.",
                    recoverable=True,
                )
            return ToolCall(
                call_id=f"call_{uuid.uuid4().hex[:12]}",
                tool=tool_name,
                args=call_args,
            )

        from harness.core.models import ReasonCode

        if inspect.iscoroutinefunction(target):

            @functools.wraps(target)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                from harness.core.session import Session

                built = _build_call(args, kwargs)
                active = get_active_session()
                if active is None and require_session:
                    raise RuntimeError(
                        f"Tool '{tool_name}' requires an active Session context"
                    )
                if isinstance(built, ContractViolation):
                    if raise_on_repair:
                        raise HarnessViolationError(built)
                    return built.render()

                if active is not None:
                    result = await active.execute(built)
                    return _handle_result(result, active, raise_on_repair=raise_on_repair)

                local_registry = ToolRegistry()
                local_registry.register(spec)
                with Session(registry=local_registry, task=f"direct:{tool_name}") as temp:
                    result = await temp.execute(built)
                    return _handle_result(result, temp, raise_on_repair=raise_on_repair)

            async_wrapper.tool_spec = spec  # type: ignore[attr-defined]
            return async_wrapper

        @functools.wraps(target)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            from harness.core.session import Session

            built = _build_call(args, kwargs)
            active = get_active_session()
            if active is None and require_session:
                raise RuntimeError(
                    f"Tool '{tool_name}' requires an active Session context"
                )
            if isinstance(built, ContractViolation):
                if raise_on_repair:
                    raise HarnessViolationError(built)
                return built.render()

            if active is not None:
                result = active.execute_sync(built)
                return _handle_result(result, active, raise_on_repair=raise_on_repair)

            local_registry = ToolRegistry()
            local_registry.register(spec)
            with Session(registry=local_registry, task=f"direct:{tool_name}") as temp:
                result = temp.execute_sync(built)
                return _handle_result(result, temp, raise_on_repair=raise_on_repair)

        sync_wrapper.tool_spec = spec  # type: ignore[attr-defined]
        return sync_wrapper

    if fn is not None:
        return decorator(fn)
    return decorator
