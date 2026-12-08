"""Base types and protocol for pure guard functions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from harness.core.models import Budgets, ToolCall, Verdict
from harness.tools.registry import ToolSpec


@dataclass(frozen=True)
class GuardContext:
    """Immutable snapshot passed to each pre-execution guard."""

    call: ToolCall
    spec: ToolSpec
    state: dict[str, Any]
    completed_tools: frozenset[str]
    budgets: Budgets
    steps: int
    tool_calls: int
    total_tokens: int
    elapsed_ms: float
    cost_usd: float = 0.0
    per_tool_calls: dict[str, int] = field(default_factory=dict)
    allowed_tools: frozenset[str] | None = None
    denied_tools: frozenset[str] = frozenset()


class Guard(Protocol):
    name: str

    def check(self, ctx: GuardContext) -> Verdict: ...
