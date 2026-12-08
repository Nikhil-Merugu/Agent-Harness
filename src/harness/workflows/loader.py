"""Declarative workflow YAML parser, schema checks, and strict DAG acyclicity validation."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from harness.plugins.config import EnvSubstitutionError, substitute_env_vars
from harness.workflows.models import (
    WorkflowDefinition,
    WorkflowNode,
    WorkflowNodeType,
)


class WorkflowValidationError(ValueError):
    """Raised when a workflow YAML definition has invalid schema, missing refs, or cycles."""


@dataclass(frozen=True)
class WorkflowValidationResult:
    """Structured result returned by `validate_workflow_file(...)`."""

    valid: bool
    workflow_name: str | None = None
    node_count: int = 0
    edge_count: int = 0
    execution_order: tuple[str, ...] = ()
    errors: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "workflow_name": self.workflow_name,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "execution_order": list(self.execution_order),
            "errors": list(self.errors),
        }


def topological_order(workflow: WorkflowDefinition) -> list[str]:
    """Compute topological order via Kahn's algorithm and reject cyclic workflow graphs."""
    node_ids = [n.id for n in workflow.nodes]
    indegree: dict[str, int] = {nid: 0 for nid in node_ids}
    adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
    seen_pairs: set[tuple[str, str]] = set()

    for edge in workflow.resolved_edges():
        if edge.from_node == edge.to_node:
            raise WorkflowValidationError(
                f"Self-loop detected on node '{edge.from_node}'; workflow graphs must be acyclic"
            )
        pair = (edge.from_node, edge.to_node)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        adj[edge.from_node].append(edge.to_node)
        indegree[edge.to_node] += 1

    queue: deque[str] = deque(nid for nid in node_ids if indegree[nid] == 0)
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in adj[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(node_ids):
        cyclic = [nid for nid in node_ids if indegree[nid] > 0]
        raise WorkflowValidationError(
            f"Cycle detected in workflow '{workflow.name}' involving nodes: {', '.join(cyclic)}"
        )
    return order


def _validate_node_semantics(node: WorkflowNode, node_ids: set[str]) -> None:
    if node.type is WorkflowNodeType.TOOL_CALL and not node.tool:
        raise WorkflowValidationError(
            f"Node '{node.id}' of type TOOL_CALL must specify 'tool'"
        )
    if node.type is WorkflowNodeType.BRANCH:
        if not node.expression and not node.decision_tool:
            raise WorkflowValidationError(
                f"Node '{node.id}' of type BRANCH must specify 'expression' or 'decision_tool'"
            )
        for cond, target in node.cases.items():
            if target not in node_ids:
                raise WorkflowValidationError(
                    f"Branch '{node.id}' case '{cond}' references unknown node '{target}'"
                )
        if node.default is not None and node.default not in node_ids:
            raise WorkflowValidationError(
                f"Branch '{node.id}' default target references unknown node '{node.default}'"
            )
    if node.type is WorkflowNodeType.LOOP:
        if not node.tool and not node.steps:
            raise WorkflowValidationError(
                f"Node '{node.id}' of type LOOP must specify 'tool' or inline 'steps'"
            )
        step_ids = {s.id for s in node.steps}
        for sub in node.steps:
            _validate_node_semantics(sub, step_ids | node_ids)
    if node.type is WorkflowNodeType.PARALLEL:
        branch_ids = {b.id for b in node.branches}
        for sub in node.branches:
            _validate_node_semantics(sub, branch_ids | node_ids)
    if node.type is WorkflowNodeType.MERGE:
        for src in node.sources:
            if src not in node_ids:
                raise WorkflowValidationError(
                    f"Merge node '{node.id}' references unknown source node '{src}'"
                )


def validate_workflow(workflow: WorkflowDefinition) -> list[str]:
    """Validate structural integrity, node semantics, and DAG acyclicity; return topo order."""
    seen: set[str] = set()
    for node in workflow.nodes:
        if node.id in seen:
            raise WorkflowValidationError(f"Duplicate workflow node ID '{node.id}'")
        seen.add(node.id)

    for edge in workflow.edges:
        if edge.from_node not in seen:
            raise WorkflowValidationError(
                f"Edge references unknown source node '{edge.from_node}'"
            )
        if edge.to_node not in seen:
            raise WorkflowValidationError(
                f"Edge references unknown target node '{edge.to_node}'"
            )

    for node in workflow.nodes:
        for dep in node.depends_on:
            if dep not in seen:
                raise WorkflowValidationError(
                    f"Node '{node.id}' depends_on unknown node '{dep}'"
                )
        _validate_node_semantics(node, seen)

    return topological_order(workflow)


def parse_workflow_yaml(
    raw_yaml: str,
    *,
    environ: Mapping[str, str] | None = None,
    strict_env: bool = False,
) -> WorkflowDefinition:
    """Parse and strictly validate a declarative YAML workflow DAG definition."""
    try:
        loaded = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        raise WorkflowValidationError(f"Invalid workflow YAML syntax: {exc}") from exc

    if not isinstance(loaded, dict):
        raise WorkflowValidationError("Workflow YAML root must be a mapping")

    if "workflow" in loaded and isinstance(loaded["workflow"], dict) and "nodes" not in loaded:
        loaded = loaded["workflow"]

    try:
        resolved = substitute_env_vars(loaded, environ=environ, strict=strict_env)
    except EnvSubstitutionError as exc:
        raise WorkflowValidationError(str(exc)) from exc

    try:
        wf = WorkflowDefinition.model_validate(resolved)
    except ValidationError as exc:
        raise WorkflowValidationError(f"Workflow schema validation failed: {exc}") from exc

    validate_workflow(wf)
    return wf


def load_workflow_file(
    path: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
    strict_env: bool = False,
) -> WorkflowDefinition:
    """Load, parse, and validate a workflow YAML file from disk."""
    p = Path(path)
    if not p.is_file():
        raise WorkflowValidationError(f"Workflow YAML file not found: {p}")
    return parse_workflow_yaml(
        p.read_text(encoding="utf-8"),
        environ=environ,
        strict_env=strict_env,
    )


def validate_workflow_file(
    path: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
    strict_env: bool = False,
) -> WorkflowValidationResult:
    """Non-throwing validator returning structured diagnostics and topological order."""
    try:
        wf = load_workflow_file(path, environ=environ, strict_env=strict_env)
        order = topological_order(wf)
        return WorkflowValidationResult(
            valid=True,
            workflow_name=wf.name,
            node_count=len(wf.nodes),
            edge_count=len(wf.resolved_edges()),
            execution_order=tuple(order),
        )
    except WorkflowValidationError as exc:
        return WorkflowValidationResult(valid=False, errors=(str(exc),))


__all__ = [
    "WorkflowValidationError",
    "WorkflowValidationResult",
    "load_workflow_file",
    "parse_workflow_yaml",
    "topological_order",
    "validate_workflow",
    "validate_workflow_file",
]
