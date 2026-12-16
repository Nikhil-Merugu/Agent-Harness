"""Core contracts shared by every harness component.

Design rules:
  * Everything is frozen + extra="forbid": no silent mutation, no silent typos.
  * Guards communicate via machine-readable ReasonCodes, never free text.
    Evals assert on codes; humans read the message.
"""
from __future__ import annotations

import json
import re
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from harness.core.hashing import canonical_json

_CONTROL_OR_WS_RE = re.compile(r"[\x00-\x1f\x7f\s]+")


def _validate_identifier(value: str) -> str:
    if not value.strip() or value != value.strip():
        raise ValueError("Identifier must be non-empty without leading or trailing whitespace")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("Identifier must not contain control characters")
    value.encode("utf-8")
    return value


def _sanitize_single_line(text: str) -> str:
    return _CONTROL_OR_WS_RE.sub(" ", text).strip()


NonNegativeInt = Annotated[int, Field(ge=0, strict=True)]
NonNegativeFloat = Annotated[float, Field(ge=0.0, strict=True)]
StrictBool = Annotated[bool, Field(strict=True)]
Identifier = Annotated[str, Field(min_length=1, strict=True), AfterValidator(_validate_identifier)]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class SideEffect(StrEnum):
    """Decides cacheability, retry-safety and taint policy for a tool."""

    PURE = "pure"    # same args -> same result, no I/O. Cacheable, retryable.
    READ = "read"    # reads the world. Cacheable (with TTL), retryable.
    WRITE = "write"  # mutates the world. Never cached, never auto-retried,
                     # blocked while the session is tainted unless policy allows.


class ExecutionMode(StrEnum):
    """Kernel-enforced execution posture."""

    PLAN = "plan"
    SUPERVISED = "supervised"
    AUTONOMOUS = "autonomous"


class ReasonCode(StrEnum):
    # parse / schema
    UNPARSEABLE_OUTPUT = "UNPARSEABLE_OUTPUT"
    SCHEMA_INVALID = "SCHEMA_INVALID"
    OUTPUT_SCHEMA_INVALID = "OUTPUT_SCHEMA_INVALID"
    # policy
    TOOL_NOT_FOUND = "TOOL_NOT_FOUND"
    TOOL_NOT_ALLOWED = "TOOL_NOT_ALLOWED"
    ARG_POLICY_VIOLATION = "ARG_POLICY_VIOLATION"
    TAINTED_WRITE_BLOCKED = "TAINTED_WRITE_BLOCKED"
    # contracts (semantic, state-aware)
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    POSTCONDITION_FAILED = "POSTCONDITION_FAILED"
    # limits
    RATE_LIMITED = "RATE_LIMITED"
    BUDGET_STEPS = "BUDGET_STEPS"
    BUDGET_TOKENS = "BUDGET_TOKENS"
    BUDGET_WALL_TIME = "BUDGET_WALL_TIME"
    BUDGET_TOOL_CALLS = "BUDGET_TOOL_CALLS"
    REPAIR_EXHAUSTED = "REPAIR_EXHAUSTED"
    # resilience
    CIRCUIT_OPEN = "CIRCUIT_OPEN"
    LOOP_DETECTED = "LOOP_DETECTED"
    # tool execution
    TOOL_TIMEOUT = "TOOL_TIMEOUT"
    TOOL_ERROR = "TOOL_ERROR"
    OUTPUT_TOO_LARGE = "OUTPUT_TOO_LARGE"


class RunStatus(StrEnum):
    RUNNING = "running"
    DONE = "done"                              # caller finished normally
    HALTED_NEEDS_HUMAN = "halted_needs_human"  # loop/breaker/policy: pause + checkpoint
    BUDGET_EXCEEDED = "budget_exceeded"        # hard cap hit: pause + checkpoint
    ABORTED = "aborted"                        # harness stopped the run, no resume
    FAILED = "failed"                          # unrecoverable internal error


class Usage(Frozen):
    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class ModelTurn(Frozen):
    """Raw output of one LLM call. `text` is UNTRUSTED and may be malformed."""

    text: str
    usage: Usage = Field(default_factory=Usage)
    latency_ms: NonNegativeFloat = 0.0


class ToolCall(Frozen):
    """A *parsed* tool proposal. Existing as a ToolCall does not mean it is allowed."""

    call_id: Identifier
    tool: Identifier
    args: dict[str, Any]

    @field_validator("args")
    @classmethod
    def _validate_args_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        normalized: dict[str, Any] = json.loads(canonical_json(value))
        return normalized


class VerdictKind(StrEnum):
    ALLOW = "allow"
    REJECT = "reject"  # hard stop for this proposal
    REPAIR = "repair"  # send structured feedback to the model and retry (bounded)


class Verdict(Frozen):
    kind: VerdictKind
    reason: ReasonCode | None = None
    message: str = ""

    @model_validator(mode="after")
    def _check_reason_matches_kind(self) -> Verdict:
        if self.kind is VerdictKind.ALLOW and self.reason is not None:
            raise ValueError("ALLOW verdict must not carry a reason")
        if self.kind is not VerdictKind.ALLOW and self.reason is None:
            raise ValueError(f"{self.kind.value} verdict requires a ReasonCode")
        return self

    @classmethod
    def allow(cls) -> Verdict:
        return cls(kind=VerdictKind.ALLOW)

    @classmethod
    def reject(cls, reason: ReasonCode, message: str = "") -> Verdict:
        return cls(kind=VerdictKind.REJECT, reason=reason, message=message)

    @classmethod
    def repair(cls, reason: ReasonCode, message: str = "") -> Verdict:
        return cls(kind=VerdictKind.REPAIR, reason=reason, message=message)


class ToolOutcome(Frozen):
    ok: StrictBool
    output: Any = None
    error: ReasonCode | None = None
    error_detail: str = ""

    @model_validator(mode="after")
    def _check_error_matches_ok(self) -> ToolOutcome:
        if self.ok and self.error is not None:
            raise ValueError("Successful ToolOutcome must not carry an error")
        if not self.ok and self.error is None:
            raise ValueError("Failed ToolOutcome requires an error ReasonCode")
        return self


class Budgets(Frozen):
    """Hard execution limits checked before each action.

    A limit of `0` means zero allowance (block immediately), not unlimited.
    """

    max_steps: NonNegativeInt = 10
    max_tokens: NonNegativeInt = 20_000
    max_wall_time_ms: NonNegativeInt = 60_000
    max_tool_calls: NonNegativeInt = 20
    max_repairs: NonNegativeInt = 2
    cost_budget_usd: NonNegativeFloat | None = None
    # tool name -> max calls per run (simple, deterministic rate limit)
    per_tool_max_calls: dict[Identifier, NonNegativeInt] = Field(default_factory=dict)


class ContractViolation(Frozen):
    """What the harness hands back to the caller's loop instead of executing.

    Designed to be fed straight to an LLM: compiler-style, one line, no stack trace.
    """

    code: ReasonCode
    tool: Identifier
    message: str            # what is wrong, with concrete values
    hint: str = ""          # how to fix it
    recoverable: StrictBool = False

    def render(self, *, max_length: int = 400) -> str:
        clean_tool = _sanitize_single_line(self.tool)
        clean_msg = _sanitize_single_line(self.message)
        clean_hint = _sanitize_single_line(self.hint)
        sep = "" if clean_msg.endswith((".", "!", "?")) else "."
        tail = f" {clean_hint}" if clean_hint else ""
        rendered = f"ContractViolation[{self.code}] {clean_tool}: {clean_msg}{sep}{tail}"
        if max_length >= 3 and len(rendered) > max_length:
            return rendered[: max_length - 3].rstrip() + "..."
        return rendered[:max_length]


class Ok(Frozen):
    """Successful tool execution result returned by Session.execute()."""

    value: Any = None
    call_id: Identifier
    tool: Identifier
    cached: StrictBool = False
    latency_ms: NonNegativeFloat = 0.0


class Halt(Frozen):
    """Run-halting result returned by Session.execute() with a resumable checkpoint."""

    status: RunStatus
    reason: ReasonCode
    message: str = ""
    checkpoint: dict[str, Any] = Field(default_factory=dict)

    @field_validator("checkpoint")
    @classmethod
    def _validate_checkpoint(cls, value: dict[str, Any]) -> dict[str, Any]:
        normalized: dict[str, Any] = json.loads(canonical_json(value))
        return normalized

    @model_validator(mode="after")
    def _check_halt_status(self) -> Halt:
        if self.status in (RunStatus.RUNNING, RunStatus.DONE):
            raise ValueError(f"Halt cannot have status {self.status.value}")
        return self


class Checkpoint(Frozen):
    """Strict, versioned snapshot for pausing, resuming, and multi-turn continuation."""

    checkpoint_version: Literal[1] = 1
    run_id: Identifier
    status: RunStatus
    reason: ReasonCode | None = None
    turn: NonNegativeInt = 1
    step: NonNegativeInt
    tool_calls: NonNegativeInt
    total_tokens: NonNegativeInt
    repairs: NonNegativeInt
    per_tool_calls: dict[Identifier, NonNegativeInt] = Field(default_factory=dict)
    completed_tools: list[Identifier] = Field(default_factory=list)
    budgets: Budgets
    is_tainted: StrictBool = False
    taint_sources: list[str] = Field(default_factory=list)
    declassified_tools: list[Identifier] = Field(default_factory=list)
    declassified_call_ids: list[Identifier] = Field(default_factory=list)
    cycle_counts: dict[str, NonNegativeInt] = Field(default_factory=dict)
    breaker: dict[str, dict[str, Any]] = Field(default_factory=dict)
    next_seq: NonNegativeInt = 0
    elapsed_ms: NonNegativeFloat = 0.0
    mode: ExecutionMode = ExecutionMode.AUTONOMOUS
    pending_call: dict[str, Any] | None = None
    mem0_context: list[dict[str, Any]] = Field(default_factory=list)
    state: dict[str, Any] = Field(default_factory=dict)

    @field_validator("mem0_context")
    @classmethod
    def _validate_mem0_json(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = json.loads(canonical_json(value))
        return normalized

    @field_validator("state")
    @classmethod
    def _validate_state_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        normalized: dict[str, Any] = json.loads(canonical_json(value))
        return normalized


ExecuteResult = Ok | ContractViolation | Halt
