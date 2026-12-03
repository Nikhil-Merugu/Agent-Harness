"""Cycle detection guard: stops identical (tool, args_hash, state_hash) loops."""
from __future__ import annotations

from typing import Any

from harness.core.hashing import args_hash
from harness.core.models import ReasonCode, Verdict
from harness.core.state import state_hash
from harness.guards.base import GuardContext


def _normalize_cycle_args(obj: Any) -> Any:
    """Strip outer whitespace on string args so trivial padding cannot dodge loop detection."""
    if isinstance(obj, str):
        return obj.strip()
    if isinstance(obj, dict):
        return {k: _normalize_cycle_args(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_cycle_args(v) for v in obj]
    return obj


class CycleDetector:
    """Tracks how many times each (tool, args_hash, state_hash) key has executed."""

    name: str = "cycle"

    def __init__(self, initial_counts: dict[str, int] | None = None) -> None:
        self._counts: dict[str, int] = dict(initial_counts) if initial_counts else {}

    @staticmethod
    def key(
        tool: str,
        args: dict[str, Any],
        state: dict[str, Any],
        version: str = "1",
    ) -> str:
        norm_args: dict[str, Any] = _normalize_cycle_args(args)
        a_hash = args_hash(tool, norm_args, version)
        s_hash = state_hash(state)
        return f"{tool}:{a_hash}:{s_hash}"

    def check(self, ctx: GuardContext) -> Verdict:
        loop_key = self.key(ctx.call.tool, ctx.call.args, ctx.state, ctx.spec.version)
        seen = self._counts.get(loop_key, 0)
        # 1 initial call + allow_repeat repeats = (1 + allow_repeat) permitted executions.
        if seen > ctx.spec.allow_repeat:
            return Verdict.reject(
                ReasonCode.LOOP_DETECTED,
                (
                    f"Loop detected for '{ctx.call.tool}': identical call and state "
                    f"seen {seen} time(s) (allow_repeat={ctx.spec.allow_repeat})"
                ),
            )
        return Verdict.allow()

    def record(
        self,
        tool: str,
        args: dict[str, Any],
        state: dict[str, Any],
        version: str = "1",
    ) -> None:
        loop_key = self.key(tool, args, state, version)
        self._counts[loop_key] = self._counts.get(loop_key, 0) + 1

    def snapshot(self) -> dict[str, int]:
        return dict(self._counts)
