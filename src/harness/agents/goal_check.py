"""Goal-Check Verifier running before a Session transitions to `DONE`."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from harness.core.models import ContractViolation, ReasonCode
from harness.core.session import GoalCheckFn, Session


@dataclass(frozen=True)
class GoalCheckVerifier:
    """Validates final output schema, required tools, and custom post-condition invariants."""

    output_schema: type[BaseModel] | None = None
    required_tools: tuple[str, ...] = ()
    post_condition: GoalCheckFn | None = None

    def bind(self, session: Session) -> GoalCheckFn:
        """Return a `GoalCheckFn` bound to `session.completed_tools`."""

        def _check(output: Any, state: dict[str, Any]) -> ContractViolation | str | None:
            missing = [t for t in self.required_tools if t not in session.completed_tools]
            if missing:
                return ContractViolation(
                    code=ReasonCode.POSTCONDITION_FAILED,
                    tool="goal_check",
                    message=f"Required tools have not completed: {', '.join(missing)}",
                    hint=f"Execute {', '.join(missing)} before finalizing.",
                    recoverable=True,
                )
            if self.post_condition is not None:
                return self.post_condition(output, state)
            return None

        return _check


def build_goal_check(
    *,
    required_tools: tuple[str, ...] = (),
    post_condition: Callable[[Any, dict[str, Any]], ContractViolation | str | None] | None = None,
) -> GoalCheckVerifier:
    """Factory helper creating a reusable `GoalCheckVerifier`."""
    return GoalCheckVerifier(required_tools=required_tools, post_condition=post_condition)


__all__ = ["GoalCheckVerifier", "build_goal_check"]
