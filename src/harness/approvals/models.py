"""Structured Human-in-the-Loop (HITL) approval checkpoints, choices, and audit decision records."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from harness.core.models import Frozen, Identifier, NonNegativeInt


class PendingAction(Frozen):
    """Structured tool/action proposal awaiting human review."""

    tool: Identifier
    args: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = None
    description: str = ""


class ApprovalChoice(Frozen):
    """Selectable action choice or pre-built argument edit presented to the reviewer."""

    id: Identifier
    label: str
    description: str = ""
    decision: Literal["approve", "edit", "deny"] = "approve"
    edited_args: dict[str, Any] | None = None


class ApprovalCheckpoint(Frozen):
    """Rich structured approval request extending `HALTED_NEEDS_HUMAN`."""

    checkpoint_id: Identifier
    agent_id: str = "agent"
    run_id: str = ""
    pending_action: PendingAction
    reason: str
    suggested_action: str | None = None
    alternatives: tuple[ApprovalChoice, ...] = ()
    deadline_ms: NonNegativeInt | None = None
    created_at_ms: NonNegativeInt = 0
    escalation_target: str | None = None
    timeout_action: Literal["fail", "escalate"] = "escalate"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ApprovalDecision(Frozen):
    """Immutable compliance audit entry recording the outcome of an approval request."""

    checkpoint_id: Identifier
    agent_id: str
    run_id: str = ""
    decision: Literal["approve", "edit", "deny", "escalated", "timed_out"]
    decided_by: str
    decided_at_ms: NonNegativeInt
    comment: str = ""
    original_args: dict[str, Any] = Field(default_factory=dict)
    resolved_args: dict[str, Any] = Field(default_factory=dict)
    escalated_to: str | None = None
    selected_alternative_id: str | None = None


__all__ = [
    "ApprovalCheckpoint",
    "ApprovalChoice",
    "ApprovalDecision",
    "PendingAction",
]
