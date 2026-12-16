"""Trace events: the single source of truth for what happened in a run.

Assertions, metrics, debugging and replay are all derived from this log.
`ts` is wall-clock and non-deterministic; comparisons between runs must ignore it
(use `Event.stable_dict()`).
"""
from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter, field_validator, model_validator

from harness.core.hashing import canonical_json
from harness.core.models import (
    Budgets,
    Frozen,
    Identifier,
    NonNegativeFloat,
    NonNegativeInt,
    ReasonCode,
    RunStatus,
    StrictBool,
    ToolCall,
    ToolOutcome,
    Usage,
    Verdict,
)


def _validate_json_dict(value: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = json.loads(canonical_json(value))
    return normalized


class _Base(Frozen):
    schema_version: Annotated[int, Field(ge=1, strict=True)] = 1
    run_id: Identifier
    seq: NonNegativeInt   # strictly increasing per run, assigned by the Tracer
    ts: float             # non-deterministic; excluded from stable comparison

    def stable_dict(self) -> dict[str, Any]:
        """Return a run-independent dict suitable for cross-run trace comparison.

        Excludes non-deterministic or per-run identifiers: `ts`, `run_id`,
        `latency_ms`, and `call_id` (including inside `ToolStarted.call`).
        """
        d = self.model_dump(mode="json")
        for key in ("ts", "run_id", "latency_ms", "call_id"):
            d.pop(key, None)
        if isinstance(d.get("call"), dict):
            d["call"].pop("call_id", None)
        return d


class RunStarted(_Base):
    type: Literal["run_started"] = "run_started"
    task: str
    budgets: Budgets
    initial_state: dict[str, Any] = Field(default_factory=dict)
    parent_run_id: Identifier | None = None

    _check_initial_state = field_validator("initial_state")(_validate_json_dict)


class ModelProposed(_Base):
    """Optional: emitted only if the caller reports model turns (enables model replay)."""

    type: Literal["model_proposed"] = "model_proposed"
    step: NonNegativeInt
    text: str
    usage: Usage
    latency_ms: NonNegativeFloat


class GuardVerdict(_Base):
    type: Literal["guard_verdict"] = "guard_verdict"
    step: NonNegativeInt
    guard: Identifier
    call_id: Identifier | None
    verdict: Verdict


class ToolStarted(_Base):
    type: Literal["tool_started"] = "tool_started"
    step: NonNegativeInt
    call: ToolCall
    args_hash: str | None = None
    state_hash_before: str | None = None


class ToolFinished(_Base):
    type: Literal["tool_finished"] = "tool_finished"
    step: NonNegativeInt
    call_id: Identifier
    outcome: ToolOutcome
    cache_hit: bool = False
    latency_ms: NonNegativeFloat = 0.0
    token_cost: NonNegativeInt = 0
    state_diff: dict[str, Any] = Field(default_factory=dict)
    state_hash_after: str | None = None
    is_tainted: StrictBool = False

    _check_state_diff = field_validator("state_diff")(_validate_json_dict)


class MemoryRetrieved(_Base):
    """Snapshot of persistent memory hits so replay never queries vector stores live."""

    type: Literal["memory_retrieved"] = "memory_retrieved"
    step: NonNegativeInt
    query: str
    memory_types: list[str] = Field(default_factory=list)
    items: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("items")
    @classmethod
    def _validate_items(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = json.loads(canonical_json(value))
        return normalized


class RunFinished(_Base):
    type: Literal["run_finished"] = "run_finished"
    status: RunStatus
    reason: ReasonCode | None = None
    steps: NonNegativeInt
    total_tokens: NonNegativeInt
    final_output: Any = None
    checkpoint: dict[str, Any] | None = None  # present when halted/budget-exceeded

    @field_validator("checkpoint")
    @classmethod
    def _validate_checkpoint(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            return _validate_json_dict(value)
        return None

    @model_validator(mode="after")
    def _check_terminal_status(self) -> RunFinished:
        if self.status is RunStatus.RUNNING:
            raise ValueError("RunFinished cannot have status RUNNING")
        if self.status is RunStatus.DONE and self.reason is not None:
            raise ValueError("RunFinished with status DONE cannot carry a failure reason")
        return self


class AgentSpawned(_Base):
    """Records a child sub-agent session spawn and its carved budget allocation."""

    type: Literal["agent_spawned"] = "agent_spawned"
    step: NonNegativeInt
    parent_run_id: Identifier
    child_run_id: Identifier
    role: str
    skill_name: Identifier
    allocated_budgets: Budgets


class TraceSpanCompleted(_Base):
    """Records duration, outcome, and attributes of an `async with trace_span(...)` block."""

    type: Literal["trace_span"] = "trace_span"
    step: NonNegativeInt = 0
    span_name: str
    outcome: Literal["ok", "error"] = "ok"
    latency_ms: NonNegativeFloat = 0.0
    attributes: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None

    _check_attributes = field_validator("attributes")(_validate_json_dict)


class TaintDeclassified(_Base):
    """Records an explicit, human-approved taint clearance or scoped exception."""

    type: Literal["taint_declassified"] = "taint_declassified"
    step: NonNegativeInt = 0
    checkpoint_id: Identifier
    decided_by: str
    decision: Literal["approve", "edit"]
    scope: Literal["tool", "call", "session"]
    allowed_tools: list[Identifier] = Field(default_factory=list)
    allowed_call_ids: list[Identifier] = Field(default_factory=list)
    cleared_sources: list[str] = Field(default_factory=list)
    comment: str = ""


Event = Annotated[
    RunStarted
    | ModelProposed
    | GuardVerdict
    | ToolStarted
    | ToolFinished
    | MemoryRetrieved
    | AgentSpawned
    | TraceSpanCompleted
    | TaintDeclassified
    | RunFinished,
    Field(discriminator="type"),
]

event_adapter: TypeAdapter[Event] = TypeAdapter(Event)
