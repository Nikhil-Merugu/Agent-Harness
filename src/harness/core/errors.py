"""Exception types for thin decorator/caller wrappers over Session.execute()."""
from __future__ import annotations

from typing import Any

from harness.core.models import ContractViolation, Halt


class HarnessError(Exception):
    """Base error raised by opt-in raising wrappers such as @harness.tool."""


class HarnessViolationError(HarnessError):
    """Raised by raising wrappers when a tool call returns a ContractViolation."""

    def __init__(self, violation: ContractViolation) -> None:
        self.violation = violation
        super().__init__(violation.render())


class HarnessHaltError(HarnessError):
    """Raised by wrappers when a guard triggers REJECT or HALT."""

    def __init__(self, halt: Halt) -> None:
        self.halt = halt
        super().__init__(f"Halt[{halt.status.value}/{halt.reason}]: {halt.message}")

    @property
    def checkpoint(self) -> dict[str, Any]:
        return self.halt.checkpoint
