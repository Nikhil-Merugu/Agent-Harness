"""Tool registry and declarative tool specification."""
from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, get_type_hints

from pydantic import BaseModel, ConfigDict, create_model

from harness.core.models import (
    ContractViolation,
    SideEffect,
    ToolCall,
    _validate_identifier,
)
from harness.core.state import SessionState

PreContractFn = Callable[[ToolCall, dict[str, Any]], ContractViolation | None]
PostContractFn = Callable[[ToolCall, Any, dict[str, Any]], ContractViolation | None]
StateUpdaterFn = Callable[[ToolCall, Any, SessionState], None]


def derive_input_model(fn: Callable[..., Any], *, name: str) -> type[BaseModel]:
    """Build a strict Pydantic v2 input schema from a function's signature and type hints.

    Raises:
        TypeError: If any parameter lacks a type annotation.
    """
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:  # noqa: BLE001 - fall back to raw annotations on unresolved refs
        hints = {}

    fields: dict[str, Any] = {}
    has_var_keyword = False
    for param_name, param in sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            has_var_keyword = True
            continue
        if param_name in hints:
            annotation = hints[param_name]
        elif param.annotation is not inspect.Parameter.empty:
            annotation = param.annotation
        else:
            raise TypeError(
                f"Tool '{name}' parameter '{param_name}' requires a type annotation "
                "or explicit schema="
            )
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[param_name] = (annotation, default)

    extra_mode: Literal["allow", "forbid"] = "allow" if has_var_keyword else "forbid"
    model_name = "".join(part.capitalize() for part in name.replace("-", "_").split("_")) + "Input"
    return create_model(
        model_name,
        __config__=ConfigDict(extra=extra_mode, strict=True),
        **fields,
    )


@dataclass(frozen=True)
class ToolSpec:
    """Declarative metadata, schema, contracts, and limits for one tool."""

    name: str
    fn: Callable[..., Any]
    input_model: type[BaseModel]
    output_model: type[BaseModel] | None = None
    version: str = "1"
    side_effect: SideEffect = SideEffect.READ
    idempotent: bool | None = None
    timeout_ms: int = 5_000
    retries: int = 0
    max_output_bytes: int = 65_536
    requires: tuple[str, ...] = ()
    pre: tuple[PreContractFn, ...] = ()
    post: tuple[PostContractFn, ...] = ()
    max_calls: int | None = None
    allowed: bool = True
    state_updater: StateUpdaterFn | None = None

    def __post_init__(self) -> None:
        _validate_identifier(self.name)
        _validate_identifier(self.version)
        if self.timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be > 0, got {self.timeout_ms}")
        if self.retries < 0:
            raise ValueError(f"retries must be >= 0, got {self.retries}")
        if self.max_output_bytes <= 0:
            raise ValueError(f"max_output_bytes must be > 0, got {self.max_output_bytes}")
        if self.max_calls is not None and self.max_calls < 0:
            raise ValueError(f"max_calls must be >= 0, got {self.max_calls}")
        for dep in self.requires:
            _validate_identifier(dep)

    @property
    def is_retryable(self) -> bool:
        """WRITE tools are never auto-retried; PURE/READ retry unless idempotent=False."""
        if self.side_effect is SideEffect.WRITE:
            return False
        return True if self.idempotent is None else self.idempotent


class ToolRegistry:
    """In-memory catalog of registered ToolSpecs."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec_or_fn: ToolSpec | Callable[..., Any], *, replace: bool = False) -> ToolSpec:
        spec = getattr(spec_or_fn, "tool_spec", spec_or_fn)
        if not isinstance(spec, ToolSpec):
            raise TypeError(
                "Expected a ToolSpec or a function decorated with @tool"
            )
        if not replace and spec.name in self._tools:
            raise ValueError(f"Tool '{spec.name}' is already registered")
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list(self) -> list[ToolSpec]:
        return [self._tools[k] for k in sorted(self._tools)]

    def __contains__(self, name: str) -> bool:
        return name in self._tools
