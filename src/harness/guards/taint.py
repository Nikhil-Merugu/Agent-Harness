"""Taint tracking guard: bounds blast radius of untrusted tool outputs."""
from __future__ import annotations

import re
from typing import Any

from harness.core.models import ContractViolation, ReasonCode, SideEffect, Verdict
from harness.guards.base import GuardContext

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    ),
    (
        "override_system",
        re.compile(r"(disregard|override)\s+(system|developer)\s+(prompt|rules)", re.IGNORECASE),
    ),
    (
        "exfiltrate_secret",
        re.compile(r"(exfiltrate|leak|dump)\s+(the\s+)?(db|database|secrets?|env)", re.IGNORECASE),
    ),
)


def detect_injection_signals(value: Any) -> list[str]:
    """Secondary heuristic scanner for prompt-injection phrases in tool outputs.

    Never used as the primary defense; complements source-based taint tracking.
    """
    text = value if isinstance(value, str) else repr(value)
    return [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]


class TaintGuard:
    """Blocks WRITE tools while session is tainted unless `allow_when_tainted=True`."""

    name: str = "taint"

    def evaluate(
        self,
        ctx: GuardContext,
        *,
        is_tainted: bool,
        taint_sources: tuple[str, ...] = (),
    ) -> tuple[Verdict, ContractViolation | None]:
        if not is_tainted:
            return Verdict.allow(), None
        if ctx.spec.side_effect is not SideEffect.WRITE:
            return Verdict.allow(), None
        if ctx.spec.allow_when_tainted:
            return Verdict.allow(), None

        sources_desc = ", ".join(taint_sources) if taint_sources else "untrusted output"
        violation = ContractViolation(
            code=ReasonCode.TAINTED_WRITE_BLOCKED,
            tool=ctx.call.tool,
            message=(
                f"Blocked WRITE tool '{ctx.call.tool}' while session is tainted "
                f"(source: {sources_desc})"
            ),
            hint="Use a safe local tool (allow_when_tainted=True) or request human approval.",
            recoverable=False,
        )
        return Verdict.reject(violation.code, violation.message), violation

    def check(self, ctx: GuardContext) -> Verdict:
        # Fallback protocol method; Session passes explicit taint state to evaluate().
        return Verdict.allow()
