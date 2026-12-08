"""Comprehensive tests for Declarative Workflow DAG Support (v3.0 Phase 1.4)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import anyio
import pytest
from typer.testing import CliRunner

from harness import (
    Harness,
    MergeStrategy,
    NodeExecutionStatus,
    SideEffect,
    WorkflowEngine,
    WorkflowNodeType,
    WorkflowValidationError,
    parse_workflow_yaml,
    render_graphviz,
    render_mermaid,
)
from harness.cli.main import app


def test_workflow_loader_rejects_cycles_and_bad_refs() -> None:
    cyclic_yaml = """
name: cyclic_flow
nodes:
  - id: a
    type: TOOL_CALL
    tool: step_a
  - id: b
    type: TOOL_CALL
    tool: step_b
edges:
  - from: a
    to: b
  - from: b
    to: a
"""
    with pytest.raises(WorkflowValidationError, match="Cycle detected"):
        parse_workflow_yaml(cyclic_yaml)

    self_loop_yaml = """
name: self_loop
nodes:
  - id: a
    type: tool_call
    tool: step_a
edges:
  - from: a
    to: a
"""
    with pytest.raises(WorkflowValidationError, match="Self-loop"):
        parse_workflow_yaml(self_loop_yaml)

    missing_ref_yaml = """
name: bad_edge
nodes:
  - id: start
    type: TOOL_CALL
    tool: ping
edges:
  - from: start
    to: missing_node
"""
    with pytest.raises(WorkflowValidationError, match="unknown target node"):
        parse_workflow_yaml(missing_ref_yaml)


def test_data_pipeline_scenario_branch_and_shared_sink() -> None:
    harness = Harness()

    @harness.tool(side_effect=SideEffect.READ, untrusted=False)
    def fetch_csv(source: str) -> dict[str, Any]:
        return {"rows": 100, "source": source}

    @harness.tool(side_effect=SideEffect.READ, untrusted=False)
    def validate_schema(rows: int, quality: float) -> dict[str, Any]:
        return {"rows": rows, "data_quality": quality}

    @harness.tool(side_effect=SideEffect.WRITE)
    def enrich_ml(rows: int) -> dict[str, Any]:
        return {"rows": rows, "enriched": True}

    @harness.tool(side_effect=SideEffect.WRITE)
    def repair_missing(rows: int) -> dict[str, Any]:
        return {"rows": rows, "repaired": True}

    @harness.tool(side_effect=SideEffect.WRITE)
    def save_warehouse(final_state: Any) -> dict[str, Any]:
        return {"saved": True, "payload": final_state}

    yaml_text = """
name: data_pipeline
nodes:
  - id: fetch_csv
    type: TOOL_CALL
    tool: fetch_csv
    args:
      source: "{{ inputs.source }}"
  - id: validate_schema
    type: TOOL_CALL
    tool: validate_schema
    depends_on: [fetch_csv]
    args:
      rows: "{{ nodes.fetch_csv.rows }}"
      quality: "{{ inputs.quality }}"
  - id: check_quality
    type: BRANCH
    depends_on: [validate_schema]
    expression: "if data_quality > 0.95 then 'enrich' else 'repair'"
  - id: enrich
    type: TOOL_CALL
    tool: enrich_ml
    args:
      rows: "{{ nodes.fetch_csv.rows }}"
  - id: repair
    type: TOOL_CALL
    tool: repair_missing
    args:
      rows: "{{ nodes.fetch_csv.rows }}"
  - id: save
    type: TOOL_CALL
    tool: save_warehouse
    args:
      final_state: "{{ result }}"
edges:
  - from: check_quality
    to: enrich
    when: enrich
  - from: check_quality
    to: repair
    when: repair
  - from: enrich
    to: save
  - from: repair
    to: save
"""
    wf = parse_workflow_yaml(yaml_text)
    engine = WorkflowEngine(harness)

    # High quality -> enrich executes, repair skipped, save executes
    res_high = engine.run_sync(wf, inputs={"source": "s3://sales.csv", "quality": 0.98})
    assert res_high.status == "completed"
    assert res_high.node_results["enrich"].status is NodeExecutionStatus.COMPLETED
    assert res_high.node_results["repair"].status is NodeExecutionStatus.SKIPPED
    assert res_high.outputs["save"]["saved"] is True
    assert res_high.outputs["save"]["payload"]["enriched"] is True

    # Low quality -> repair executes, enrich skipped, save executes
    res_low = engine.run_sync(wf, inputs={"source": "s3://sales.csv", "quality": 0.80})
    assert res_low.status == "completed"
    assert res_low.node_results["repair"].status is NodeExecutionStatus.COMPLETED
    assert res_low.node_results["enrich"].status is NodeExecutionStatus.SKIPPED
    assert res_low.outputs["save"]["payload"]["repaired"] is True


def test_code_review_scenario_loop_with_human_approval_resume() -> None:
    harness = Harness()

    @harness.tool(side_effect=SideEffect.READ, untrusted=False)
    def generate_code(spec: str) -> dict[str, Any]:
        return {"code": f"def f(): return {spec}"}

    @harness.tool(side_effect=SideEffect.READ, untrusted=False, allow_repeat=5)
    def run_linter(code: str) -> dict[str, Any]:
        err_cnt = 1 if "bug" in code else 0
        return {"errors": err_cnt, "code": code}

    @harness.tool(side_effect=SideEffect.WRITE)
    def deploy_service(code: str) -> dict[str, Any]:
        return {"deployed": True, "code": code}

    yaml_text = """
name: code_review_pipeline
nodes:
  - id: gen
    type: TOOL_CALL
    tool: generate_code
    args:
      spec: "{{ inputs.spec }}"
  - id: lint
    type: TOOL_CALL
    tool: run_linter
    depends_on: [gen]
    args:
      code: "{{ nodes.gen.code }}"
  - id: check_lint
    type: BRANCH
    depends_on: [lint]
    expression: "if errors == 0 then 'clean_deploy' else 'fix_loop'"
  - id: clean_deploy
    type: TOOL_CALL
    tool: deploy_service
    args:
      code: "{{ nodes.gen.code }}"
  - id: fix_loop
    type: LOOP
    max_iterations: 4
    until: "result.errors == 0"
    steps:
      - id: edit_gate
        type: HUMAN_APPROVAL
        prompt: "Fix lint errors in generated code"
        payload:
          code: "{{ nodes.gen.code }}"
      - id: re_lint
        type: TOOL_CALL
        tool: run_linter
        args:
          code: "{{ edit_gate.edited_code }}"
  - id: fixed_deploy
    type: TOOL_CALL
    tool: deploy_service
    depends_on: [fix_loop]
    args:
      code: "{{ nodes.fix_loop.code }}"
edges:
  - from: check_lint
    to: clean_deploy
    when: clean_deploy
  - from: check_lint
    to: fix_loop
    when: fix_loop
"""
    wf = parse_workflow_yaml(yaml_text)
    engine = WorkflowEngine(harness)

    # Initial run detects bug in code -> enters fix_loop -> pauses at HUMAN_APPROVAL
    paused = engine.run_sync(wf, inputs={"spec": "bug_value"})
    assert paused.status == "waiting_approval"
    assert paused.pending_approval_node == "fix_loop"
    assert paused.checkpoint is not None
    assert paused.checkpoint.pending_loop_iteration == 1

    # Iteration 1 edit still has 'bug' -> re-lint fails -> loop pauses at iteration 2!
    paused2 = engine.resume_sync(
        wf,
        paused.checkpoint,
        approved=True,
        response_data={"edited_code": "def f(): return still_bug"},
    )
    assert paused2.status == "waiting_approval"
    assert paused2.checkpoint is not None
    assert paused2.checkpoint.pending_loop_iteration == 2

    # Iteration 2 edit fixes bug -> re-lint passes (errors=0) -> exits loop -> deploys!
    done = engine.resume_sync(
        wf,
        paused2.checkpoint,
        approved=True,
        response_data={"edited_code": "def f(): return 42"},
    )
    assert done.status == "completed"
    assert done.node_results["fix_loop"].iterations == 2
    assert done.node_results["clean_deploy"].status is NodeExecutionStatus.SKIPPED
    assert done.outputs["fixed_deploy"] == {"deployed": True, "code": "def f(): return 42"}


def test_expense_approval_workflow_high_and_low_amounts() -> None:
    harness = Harness()

    @harness.tool(side_effect=SideEffect.WRITE)
    def create_expense(amount: float, owner: str) -> dict[str, Any]:
        return {"amount": amount, "owner": owner}

    @harness.tool(side_effect=SideEffect.READ, untrusted=False)
    def policy_check(amount: float) -> dict[str, Any]:
        return {"policy_ok": True, "amount": amount}

    @harness.tool(side_effect=SideEffect.WRITE)
    def auto_approve(amount: float) -> dict[str, Any]:
        return {"approved": True, "mode": "auto", "amount": amount}

    @harness.tool(side_effect=SideEffect.WRITE)
    def notify_finance(amount: float) -> dict[str, Any]:
        return {"notified": True, "amount": amount}

    yaml_text = """
name: expense_approval
nodes:
  - id: create
    type: TOOL_CALL
    tool: create_expense
    args:
      amount: "{{ inputs.amount }}"
      owner: "{{ inputs.owner }}"
  - id: policy
    type: TOOL_CALL
    tool: policy_check
    depends_on: [create]
    args:
      amount: "{{ nodes.create.amount }}"
  - id: amount_gate
    type: BRANCH
    depends_on: [policy]
    expression: "if amount > 5000 then 'human_approve' else 'auto_approve'"
  - id: human_approve
    type: HUMAN_APPROVAL
    prompt: "Approve expense of ${{ amount }} for {{ inputs.owner }}"
    payload:
      amount: "{{ amount }}"
  - id: auto_approve
    type: TOOL_CALL
    tool: auto_approve
    args:
      amount: "{{ amount }}"
  - id: notify
    type: TOOL_CALL
    tool: notify_finance
    args:
      amount: "{{ inputs.amount }}"
edges:
  - from: amount_gate
    to: human_approve
    when: human_approve
  - from: amount_gate
    to: auto_approve
    when: auto_approve
  - from: human_approve
    to: notify
  - from: auto_approve
    to: notify
"""
    wf = parse_workflow_yaml(yaml_text)
    engine = WorkflowEngine(harness)

    # Under $5k -> auto-approves cleanly
    low = engine.run_sync(wf, inputs={"amount": 1200, "owner": "alice"})
    assert low.status == "completed"
    assert low.node_results["auto_approve"].status is NodeExecutionStatus.COMPLETED
    assert low.node_results["human_approve"].status is NodeExecutionStatus.SKIPPED
    assert low.outputs["notify"]["notified"] is True

    # Over $5k -> pauses at human_approve -> completes after approval resume
    high_paused = engine.run_sync(wf, inputs={"amount": 7500, "owner": "bob"})
    assert high_paused.status == "waiting_approval"
    assert high_paused.pending_approval_node == "human_approve"
    assert high_paused.pending_approval_prompt == "Approve expense of $7500.0 for bob"
    assert high_paused.checkpoint is not None

    high_done = engine.resume_sync(wf, high_paused.checkpoint, approved=True, response_data={"approver": "cfo"})
    assert high_done.status == "completed"
    assert high_done.outputs["human_approve"]["approver"] == "cfo"
    assert high_done.outputs["notify"]["notified"] is True


def test_parallel_execution_and_merge_aggregations() -> None:
    harness = Harness()

    @harness.tool(side_effect=SideEffect.READ, untrusted=False)
    async def slow_shard(val: int) -> dict[str, Any]:
        await anyio.sleep(0.05)
        return {"score": val, "tags": [f"t{val}"]}

    wf = parse_workflow_yaml("""
name: parallel_merge
max_parallelism: 4
nodes:
  - id: fork
    type: PARALLEL
  - id: s1
    type: TOOL_CALL
    tool: slow_shard
    depends_on: [fork]
    args: {val: 10}
  - id: s2
    type: TOOL_CALL
    tool: slow_shard
    depends_on: [fork]
    args: {val: 20}
  - id: s3
    type: TOOL_CALL
    tool: slow_shard
    depends_on: [fork]
    args: {val: 30}
  - id: merge_sum
    type: MERGE
    aggregator: sum
    field: score
    depends_on: [s1, s2, s3]
  - id: merge_avg
    type: MERGE
    aggregator: avg
    field: score
    depends_on: [s1, s2, s3]
  - id: merge_flat
    type: MERGE
    aggregator: flatten
    field: tags
    depends_on: [s1, s2, s3]
  - id: merge_first
    type: MERGE
    aggregator: pick_first
    field: score
    depends_on: [s1, s2, s3]
""")
    engine = WorkflowEngine(harness)
    t0 = time.monotonic()
    res = engine.run_sync(wf)
    dt = time.monotonic() - t0

    assert res.status == "completed"
    # Three 50ms tasks ran in parallel well under 140ms (vs 150ms+ sequential)
    assert dt < 0.14
    assert any(set(w) == {"s1", "s2", "s3"} for w in res.execution_waves)
    assert res.outputs["merge_sum"] == 60.0
    assert res.outputs["merge_avg"] == 20.0
    assert res.outputs["merge_flat"] == ["t10", "t20", "t30"]
    assert res.outputs["merge_first"] == 10
    assert MergeStrategy.SUM.value == "sum"


def test_node_guards_retries_and_decision_tool_branch() -> None:
    harness = Harness()
    calls = {"flaky": 0}

    @harness.tool(side_effect=SideEffect.READ, untrusted=False)
    def decide(flag: str) -> dict[str, str]:
        return {"branch": flag}

    @harness.tool(side_effect=SideEffect.WRITE, allow_repeat=5)
    def flaky(amount: int) -> dict[str, Any]:
        calls["flaky"] += 1
        if calls["flaky"] < 3:
            raise RuntimeError("transient error")
        return {"amount": amount, "ok": True}

    wf = parse_workflow_yaml("""
name: guarded_retry
nodes:
  - id: router
    type: BRANCH
    decision_tool: decide
    decision_args:
      flag: "{{ inputs.flag }}"
  - id: work
    type: TOOL_CALL
    tool: flaky
    retries: 2
    guards:
      arg_ranges:
        amount: [1, 100]
    args:
      amount: "{{ inputs.amount }}"
edges:
  - from: router
    to: work
    when: go
""")
    engine = WorkflowEngine(harness)
    ok_res = engine.run_sync(wf, inputs={"flag": "go", "amount": 50})
    assert ok_res.status == "completed"
    assert ok_res.node_results["work"].attempts == 3
    assert ok_res.outputs["work"]["ok"] is True

    # Out-of-range arg rejected declaratively by node guard before tool executes
    bad_res = engine.run_sync(wf, inputs={"flag": "go", "amount": 500})
    assert bad_res.status == "failed"
    assert bad_res.error is not None and "ARG_POLICY_VIOLATION" in bad_res.error


def test_workflow_visualization_and_cli_commands(tmp_path: Path) -> None:
    wf_path = tmp_path / "sample.yaml"
    wf_path.write_text(
        """
name: audit_demo
nodes:
  - id: start
    type: TOOL_CALL
    tool: fetch
  - id: branch_node
    type: BRANCH
    depends_on: [start]
    expression: "if ok then 'approve_step' else 'loop_step'"
  - id: approve_step
    type: HUMAN_APPROVAL
  - id: loop_step
    type: LOOP
    tool: retry_tool
    max_iterations: 3
    until: "result.success == true"
  - id: par_step
    type: PARALLEL
    depends_on: [approve_step, loop_step]
  - id: merge_step
    type: MERGE
    aggregator: concat
    depends_on: [par_step]
edges:
  - from: branch_node
    to: approve_step
    when: approve_step
  - from: branch_node
    to: loop_step
    when: loop_step
""",
        encoding="utf-8",
    )
    runner = CliRunner()
    val_res = runner.invoke(app, ["workflow", "validate", str(wf_path), "--json"])
    assert val_res.exit_code == 0, val_res.output
    parsed_json = json.loads(val_res.output)
    assert parsed_json["valid"] is True
    assert parsed_json["node_count"] == 6

    mmd_res = runner.invoke(app, ["workflow", "visualize", str(wf_path), "--format", "mermaid"])
    assert mmd_res.exit_code == 0
    assert "flowchart TD" in mmd_res.output
    assert "classDef human" in mmd_res.output

    dot_res = runner.invoke(app, ["workflow", "visualize", str(wf_path), "--format", "dot"])
    assert dot_res.exit_code == 0
    assert 'digraph "audit_demo"' in dot_res.output
    assert "shape=diamond" in dot_res.output
    assert "shape=hexagon" in dot_res.output

    wf = parse_workflow_yaml(wf_path.read_text(encoding="utf-8"))
    assert "approve_step" in render_mermaid(wf)
    assert "merge_step" in render_graphviz(wf)
    assert wf.node_map()["loop_step"].type is WorkflowNodeType.LOOP
