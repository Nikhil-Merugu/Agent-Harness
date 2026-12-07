"""Per-tool circuit breaker: CLOSED -> OPEN after N failures -> HALF_OPEN after cooldown."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from harness.core.models import ReasonCode, Verdict
from harness.guards.base import GuardContext


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class _ToolBreaker:
    state: BreakerState = BreakerState.CLOSED
    failures: int = 0
    opened_at: float | None = None
    probe_in_flight: bool = False


class CircuitBreaker:
    """Per-tool failure circuit breaker with cooldown and half-open probe."""

    name: str = "breaker"

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_ms: int = 30_000,
        monotonic: Callable[[], float] = time.monotonic,
        initial_state: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError(f"failure_threshold must be >= 1, got {failure_threshold}")
        if cooldown_ms < 0:
            raise ValueError(f"cooldown_ms must be >= 0, got {cooldown_ms}")
        self._default_threshold = failure_threshold
        self._default_cooldown_ms = cooldown_ms
        self._monotonic = monotonic
        self._tools: dict[str, _ToolBreaker] = {}
        if initial_state:
            for tool_name, entry in initial_state.items():
                self._tools[tool_name] = _ToolBreaker(
                    state=BreakerState(entry.get("state", BreakerState.CLOSED.value)),
                    failures=int(entry.get("failures", 0)),
                    opened_at=(
                        float(entry["opened_at"]) if entry.get("opened_at") is not None else None
                    ),
                    probe_in_flight=False,
                )

    def _entry(self, tool: str) -> _ToolBreaker:
        if tool not in self._tools:
            self._tools[tool] = _ToolBreaker()
        return self._tools[tool]

    def state_of(self, tool: str) -> BreakerState:
        return self._entry(tool).state

    def check(self, ctx: GuardContext) -> Verdict:
        cooldown_ms = (
            ctx.spec.breaker_cooldown_ms
            if ctx.spec.breaker_cooldown_ms is not None
            else self._default_cooldown_ms
        )
        return self.allow_key(ctx.call.tool, cooldown_ms=cooldown_ms)

    def allow_key(self, key: str, *, cooldown_ms: int | None = None) -> Verdict:
        """Check whether calls for `key` (tool or provider) may proceed."""
        entry = self._entry(key)
        resolved_cooldown = cooldown_ms if cooldown_ms is not None else self._default_cooldown_ms

        if entry.state is BreakerState.CLOSED:
            return Verdict.allow()

        if entry.state is BreakerState.OPEN:
            assert entry.opened_at is not None
            elapsed_ms = (self._monotonic() - entry.opened_at) * 1000.0
            if elapsed_ms < resolved_cooldown:
                remaining_ms = max(0, int(resolved_cooldown - elapsed_ms))
                return Verdict.reject(
                    ReasonCode.CIRCUIT_OPEN,
                    f"Circuit breaker open for '{key}' ({remaining_ms}ms cooldown remaining)",
                )
            entry.state = BreakerState.HALF_OPEN
            entry.probe_in_flight = True
            return Verdict.allow()

        # HALF_OPEN: allow one probe at a time.
        if entry.probe_in_flight:
            return Verdict.reject(
                ReasonCode.CIRCUIT_OPEN,
                f"Circuit breaker half-open probe already in flight for '{key}'",
            )
        entry.probe_in_flight = True
        return Verdict.allow()

    def record_success(self, tool: str) -> None:
        entry = self._entry(tool)
        entry.state = BreakerState.CLOSED
        entry.failures = 0
        entry.opened_at = None
        entry.probe_in_flight = False

    def record_failure(
        self,
        tool: str,
        *,
        failure_threshold: int | None = None,
    ) -> BreakerState:
        threshold = failure_threshold if failure_threshold is not None else self._default_threshold
        entry = self._entry(tool)
        entry.probe_in_flight = False

        if entry.state is BreakerState.HALF_OPEN:
            entry.state = BreakerState.OPEN
            entry.opened_at = self._monotonic()
            return entry.state

        entry.failures += 1
        if entry.failures >= threshold:
            entry.state = BreakerState.OPEN
            entry.opened_at = self._monotonic()
        return entry.state

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {
            tool: {
                "state": entry.state.value,
                "failures": entry.failures,
                "opened_at": entry.opened_at,
            }
            for tool, entry in sorted(self._tools.items())
        }
