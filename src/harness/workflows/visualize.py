"""Mermaid & Graphviz DOT visualization helpers for declarative workflow DAGs."""
from __future__ import annotations

from typing import Literal

from harness.workflows.models import WorkflowDefinition, WorkflowNode, WorkflowNodeType


def _escape_mermaid(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ").strip()


def _escape_dot(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").strip()


def _node_summary(node: WorkflowNode) -> str:
    if node.type is WorkflowNodeType.TOOL_CALL:
        return f"{node.id}: {node.tool or 'tool'}"
    if node.type is WorkflowNodeType.BRANCH:
        cond = node.expression or node.decision_tool or "branch"
        return f"{node.id}: {cond}"
    if node.type is WorkflowNodeType.LOOP:
        target = node.tool or f"{len(node.steps)} steps"
        return f"{node.id}: loop({target}, max={node.max_iterations})"
    if node.type is WorkflowNodeType.PARALLEL:
        return f"{node.id}: parallel"
    if node.type is WorkflowNodeType.MERGE:
        return f"{node.id}: merge({node.aggregator.value})"
    return f"{node.id}: human approval"


def _mermaid_shape(node: WorkflowNode) -> str:
    label = _escape_mermaid(_node_summary(node))
    nid = node.id
    if node.type is WorkflowNodeType.BRANCH:
        return f'{nid}{{"{label}"}}'
    if node.type is WorkflowNodeType.LOOP:
        return f'{nid}[["{label}"]]'
    if node.type is WorkflowNodeType.PARALLEL:
        return f'{nid}[/"{label}"/]'
    if node.type is WorkflowNodeType.MERGE:
        return f'{nid}(("{label}"))'
    if node.type is WorkflowNodeType.HUMAN_APPROVAL:
        return f'{nid}(["{label}"])'
    return f'{nid}["{label}"]'


def render_mermaid(
    workflow: WorkflowDefinition,
    *,
    direction: Literal["TD", "TB", "LR", "RL"] = "TD",
) -> str:
    """Render `workflow` as a Mermaid flowchart diagram suitable for Markdown & audits."""
    lines: list[str] = [f"flowchart {direction}"]
    class_map: dict[WorkflowNodeType, str] = {
        WorkflowNodeType.TOOL_CALL: "tool",
        WorkflowNodeType.BRANCH: "branch",
        WorkflowNodeType.LOOP: "loop",
        WorkflowNodeType.PARALLEL: "parallel",
        WorkflowNodeType.MERGE: "merge",
        WorkflowNodeType.HUMAN_APPROVAL: "human",
    }

    for node in workflow.nodes:
        lines.append(f"    {_mermaid_shape(node)}:::{class_map[node.type]}")

    for edge in workflow.resolved_edges():
        lbl = edge.label or edge.when
        if lbl:
            lines.append(f"    {edge.from_node} -->|{_escape_mermaid(lbl)}| {edge.to_node}")
        else:
            lines.append(f"    {edge.from_node} --> {edge.to_node}")

    lines.extend([
        "    classDef tool fill:#eef6ff,stroke:#2563eb,color:#0f172a;",
        "    classDef branch fill:#fef3c7,stroke:#d97706,color:#0f172a;",
        "    classDef loop fill:#f3e8ff,stroke:#7c3aed,color:#0f172a;",
        "    classDef parallel fill:#ecfdf5,stroke:#059669,color:#0f172a;",
        "    classDef merge fill:#f1f5f9,stroke:#475569,color:#0f172a;",
        "    classDef human fill:#ffe4e6,stroke:#e11d48,color:#0f172a;",
    ])
    return "\n".join(lines) + "\n"


def render_graphviz(
    workflow: WorkflowDefinition,
    *,
    rankdir: Literal["TB", "LR", "BT", "RL"] = "TB",
) -> str:
    """Render `workflow` as a Graphviz DOT digraph string."""
    dot_shapes: dict[WorkflowNodeType, tuple[str, str]] = {
        WorkflowNodeType.TOOL_CALL: ("box", "#eef6ff"),
        WorkflowNodeType.BRANCH: ("diamond", "#fef3c7"),
        WorkflowNodeType.LOOP: ("doubleoctagon", "#f3e8ff"),
        WorkflowNodeType.PARALLEL: ("parallelogram", "#ecfdf5"),
        WorkflowNodeType.MERGE: ("ellipse", "#f1f5f9"),
        WorkflowNodeType.HUMAN_APPROVAL: ("hexagon", "#ffe4e6"),
    }
    lines: list[str] = [
        f'digraph "{_escape_dot(workflow.name)}" {{',
        f"    rankdir={rankdir};",
        '    node [fontname="Inter,Arial,sans-serif", style=filled];',
    ]

    for node in workflow.nodes:
        shape, fill = dot_shapes[node.type]
        label = _escape_dot(_node_summary(node))
        lines.append(
            f'    "{_escape_dot(node.id)}" [label="{label}", shape={shape}, fillcolor="{fill}"];'
        )

    for edge in workflow.resolved_edges():
        lbl = edge.label or edge.when
        if lbl:
            lines.append(
                f'    "{_escape_dot(edge.from_node)}" -> "{_escape_dot(edge.to_node)}" '
                f'[label="{_escape_dot(lbl)}"];'
            )
        else:
            lines.append(
                f'    "{_escape_dot(edge.from_node)}" -> "{_escape_dot(edge.to_node)}";'
            )

    lines.append("}")
    return "\n".join(lines) + "\n"


__all__ = [
    "render_graphviz",
    "render_mermaid",
]
