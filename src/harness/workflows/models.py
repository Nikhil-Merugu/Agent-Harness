"""Declarative Workflow DAG data models (`TOOL_CALL`, `BRANCH`, `LOOP`, `PARALLEL`, `MERGE`, `HUMAN_APPROVAL`)."""
from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import AliasChoices, Field, field_validator

from harness.core.models import Budgets, Frozen, Identifier


class WorkflowNodeType(StrEnum):
    """Supported declarative DAG node types."""

    TOOL_CALL = "TOOL_CALL"
    BRANCH = "BRANCH"
    LOOP = "LOOP"
    PARALLEL = "PARALLEL"
    MERGE = "MERGE"
    HUMAN_APPROVAL = "HUMAN_APPROVAL"

    @classmethod
    def _missing_(cls, value: object) -> WorkflowNodeType | None:
        if isinstance(value, str):
            norm = value.strip().upper()
            for member in cls:
                if member.value == norm:
                    return member
        return None


class MergeStrategy(StrEnum):
    """Built-in aggregation strategies for `MERGE` nodes."""

    SUM = "sum"
    AVG = "avg"
    MIN = "min"
    MAX = "max"
    COUNT = "count"
    CONCAT = "concat"
    FLATTEN = "flatten"
    MERGE_DICT = "merge_dict"
    PICK_FIRST = "pick_first"
    PICK_LAST = "pick_last"
    ALL = "all"


class NodeGuardConfig(Frozen):
    """Declarative per-node guardrails, timeouts, and retry rules."""

    timeout_ms: int | None = Field(default=None, ge=1)
    retries: int = Field(default=0, ge=0, le=20)
    allowed_tools: tuple[str, ...] | None = None
    denied_tools: tuple[str, ...] = ()
    allow_when_tainted: bool | None = None
    require_args_non_empty: tuple[str, ...] = ()
    arg_ranges: dict[str, tuple[float | None, float | None]] = Field(default_factory=dict)
    on_error: Literal["fail", "skip", "continue"] = "fail"


class WorkflowEdge(Frozen):
    """Directed dependency edge in a workflow DAG."""

    from_node: Identifier = Field(validation_alias=AliasChoices("from", "from_node", "source"))
    to_node: Identifier = Field(validation_alias=AliasChoices("to", "to_node", "target"))
    when: str | None = None
    label: str | None = None


class WorkflowNode(Frozen):
    """One declarative node in a workflow DAG."""

    id: Identifier
    type: WorkflowNodeType
    description: str = ""
    # Tool execution
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    # Branching
    expression: str | None = None
    decision_tool: str | None = None
    decision_args: dict[str, Any] = Field(default_factory=dict)
    cases: dict[str, str] = Field(default_factory=dict)
    default: str | None = None
    # Looping
    max_iterations: int = Field(default=5, ge=1, le=100)
    until: str | None = None
    while_cond: str | None = None
    steps: tuple[WorkflowNode, ...] = ()
    # Parallel & Merge
    branches: tuple[WorkflowNode, ...] = ()
    aggregator: MergeStrategy = MergeStrategy.ALL
    field: str | None = None
    sources: tuple[str, ...] = ()
    # Human approval
    prompt: str = "Human approval required"
    payload: dict[str, Any] = Field(default_factory=dict)
    require_when: str | None = None
    # Execution & ordering metadata
    guards: NodeGuardConfig | None = None
    timeout_ms: int | None = Field(default=None, ge=1)
    retries: int = Field(default=0, ge=0, le=20)
    depends_on: tuple[Identifier, ...] = ()
    allow_parallel: bool = True

    @field_validator("type", mode="before")
    @classmethod
    def _coerce_type(cls, value: Any) -> Any:
        if isinstance(value, str):
            norm = value.strip().upper()
            return WorkflowNodeType(norm)
        return value


class WorkflowDefinition(Frozen):
    """Validated declarative YAML workflow DAG definition."""

    name: Identifier
    version: str = "1.0"
    description: str = ""
    max_parallelism: int = Field(default=8, ge=1, le=64)
    budgets: Budgets | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    nodes: tuple[WorkflowNode, ...]
    edges: tuple[WorkflowEdge, ...] = ()

    def node_map(self) -> dict[str, WorkflowNode]:
        """Return node lookup keyed by node ID."""
        return {node.id: node for node in self.nodes}

    def resolved_edges(self) -> tuple[WorkflowEdge, ...]:
        """Return canonical deduplicated edges combining `edges` and `depends_on` / `cases`."""
        seen: set[tuple[str, str, str | None]] = set()
        out: list[WorkflowEdge] = []

        def _add(src: str, dst: str, when: str | None = None, label: str | None = None) -> None:
            key = (src, dst, when)
            if key in seen:
                return
            seen.add(key)
            out.append(WorkflowEdge(from_node=src, to_node=dst, when=when, label=label))

        for edge in self.edges:
            _add(edge.from_node, edge.to_node, when=edge.when, label=edge.label)

        for node in self.nodes:
            for dep in node.depends_on:
                _add(dep, node.id)
            if node.type is WorkflowNodeType.BRANCH:
                for cond_label, target_id in node.cases.items():
                    _add(node.id, target_id, when=cond_label, label=cond_label)
                if node.default is not None:
                    _add(node.id, node.default, when="default", label="default")

        return tuple(out)


__all__ = [
    "MergeStrategy",
    "NodeGuardConfig",
    "WorkflowDefinition",
    "WorkflowEdge",
    "WorkflowNode",
    "WorkflowNodeType",
]
