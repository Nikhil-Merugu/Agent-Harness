"""Async/sync DAG workflow execution engine with parallelism, branching, looping, merging & approval pause/resume."""
from __future__ import annotations

import functools
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from enum import StrEnum
from typing import Any, Literal, TypeVar

import anyio
from pydantic import Field

from harness.core.models import (
    Budgets,
    ContractViolation,
    Frozen,
    Halt,
    Ok,
    ReasonCode,
    RunStatus,
    ToolCall,
)
from harness.core.session import Harness, Session
from harness.telemetry import start_span
from harness.workflows.expr import evaluate_expression, render_template_value
from harness.workflows.loader import validate_workflow
from harness.workflows.models import (
    MergeStrategy,
    NodeGuardConfig,
    WorkflowDefinition,
    WorkflowEdge,
    WorkflowNode,
    WorkflowNodeType,
)


class NodeExecutionStatus(StrEnum):
    """Lifecycle states tracked for each node during DAG execution."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"
    WAITING_APPROVAL = "waiting_approval"


class NodeExecutionRecord(Frozen):
    """Per-node execution outcome and audit summary."""

    node_id: str
    node_type: WorkflowNodeType
    status: NodeExecutionStatus
    attempts: int = 0
    iterations: int = 0
    output: Any = None
    error: str | None = None
    selected_branch: str | None = None
    latency_ms: float = 0.0
    cached: bool = False


class WorkflowCheckpoint(Frozen):
    """Serializable checkpoint allowing human-approval pause and deterministic resume."""

    workflow_name: str
    run_id: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    pending_node_id: str
    pending_step_id: str | None = None
    pending_loop_iteration: int | None = None
    pending_loop_step_idx: int | None = None
    pending_prompt: str = ""
    pending_payload: dict[str, Any] = Field(default_factory=dict)
    node_results: dict[str, NodeExecutionRecord] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    edge_states: dict[str, str] = Field(default_factory=dict)
    execution_order: list[str] = Field(default_factory=list)
    execution_waves: list[list[str]] = Field(default_factory=list)
    session_checkpoint: dict[str, Any] | None = None


class WorkflowRunResult(Frozen):
    """Final or paused result of executing a declarative `WorkflowDefinition`."""

    workflow_name: str
    run_id: str
    status: Literal["completed", "waiting_approval", "failed", "halted"]
    node_results: dict[str, NodeExecutionRecord] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    final_output: Any = None
    execution_order: list[str] = Field(default_factory=list)
    execution_waves: list[list[str]] = Field(default_factory=list)
    pending_approval_node: str | None = None
    pending_approval_prompt: str | None = None
    pending_approval_payload: dict[str, Any] | None = None
    checkpoint: WorkflowCheckpoint | None = None
    error: str | None = None


class _LoopPauseException(Exception):
    def __init__(
        self,
        *,
        step_id: str,
        iteration: int,
        step_idx: int,
        prompt: str,
        payload: dict[str, Any],
    ) -> None:
        super().__init__(prompt)
        self.step_id = step_id
        self.iteration = iteration
        self.step_idx = step_idx
        self.prompt = prompt
        self.payload = payload


def _extract_field(value: Any, dotted: str | None) -> Any:
    if not dotted:
        return value
    cur = value
    for part in dotted.split("."):
        if isinstance(cur, Mapping):
            cur = cur.get(part)
        else:
            cur = getattr(cur, part, None)
    return cur


def _aggregate_values(
    strategy: MergeStrategy,
    values: list[Any],
    *,
    field_path: str | None = None,
) -> Any:
    extracted = [_extract_field(v, field_path) for v in values]
    if strategy is MergeStrategy.COUNT:
        return len(extracted)
    if strategy is MergeStrategy.PICK_FIRST:
        for item in extracted:
            if item is not None:
                return item
        return None
    if strategy is MergeStrategy.PICK_LAST:
        for item in reversed(extracted):
            if item is not None:
                return item
        return None
    if strategy is MergeStrategy.SUM:
        return sum(float(x) for x in extracted if isinstance(x, (int, float)) and not isinstance(x, bool))
    if strategy is MergeStrategy.AVG:
        nums = [float(x) for x in extracted if isinstance(x, (int, float)) and not isinstance(x, bool)]
        return (sum(nums) / len(nums)) if nums else 0.0
    if strategy is MergeStrategy.MIN:
        present = [x for x in extracted if x is not None]
        return min(present) if present else None
    if strategy is MergeStrategy.MAX:
        present = [x for x in extracted if x is not None]
        return max(present) if present else None
    if strategy is MergeStrategy.CONCAT:
        if all(isinstance(x, str) for x in extracted):
            return "".join(extracted)
        if all(isinstance(x, (list, tuple)) for x in extracted):
            combined: list[Any] = []
            for x in extracted:
                combined.extend(x)
            return combined
        return extracted
    if strategy is MergeStrategy.FLATTEN:
        flat: list[Any] = []
        for x in extracted:
            if isinstance(x, (list, tuple)):
                flat.extend(x)
            elif x is not None:
                flat.append(x)
        return flat
    if strategy is MergeStrategy.MERGE_DICT:
        merged: dict[str, Any] = {}
        for x in extracted:
            if isinstance(x, Mapping):
                merged.update(x)
        return merged
    return extracted


def _edge_key(edge: WorkflowEdge) -> str:
    return f"{edge.from_node}->{edge.to_node}:{edge.when or ''}"


def _edge_matches_branch(edge: WorkflowEdge, selected: str) -> bool:
    if edge.when is not None:
        return edge.when.strip().lower() == selected.strip().lower()
    if edge.label is not None:
        return edge.label.strip().lower() == selected.strip().lower()
    return edge.to_node.strip().lower() == selected.strip().lower()


def _normalize_branch_value(raw: Any) -> str:
    if isinstance(raw, bool):
        return "true" if raw else "false"
    if isinstance(raw, Mapping):
        if "branch" in raw:
            return str(raw["branch"])
        if "target" in raw:
            return str(raw["target"])
        if "result" in raw:
            return _normalize_branch_value(raw["result"])
    if raw is None:
        return "default"
    return str(raw)


def _check_node_guards(
    guards: NodeGuardConfig | None,
    tool_name: str,
    args: dict[str, Any],
) -> ContractViolation | None:
    if guards is None:
        return None
    if guards.allowed_tools is not None and tool_name not in guards.allowed_tools:
        return ContractViolation(
            code=ReasonCode.TOOL_NOT_ALLOWED,
            tool=tool_name,
            message=f"Node guard forbids tool '{tool_name}' (not in node allowed_tools)",
            recoverable=False,
        )
    if tool_name in guards.denied_tools:
        return ContractViolation(
            code=ReasonCode.TOOL_NOT_ALLOWED,
            tool=tool_name,
            message=f"Node guard denies tool '{tool_name}'",
            recoverable=False,
        )
    for req_key in guards.require_args_non_empty:
        val = args.get(req_key)
        if val is None or (isinstance(val, (str, list, dict)) and len(val) == 0):
            return ContractViolation(
                code=ReasonCode.ARG_POLICY_VIOLATION,
                tool=tool_name,
                message=f"Node guard requires non-empty argument '{req_key}'",
                recoverable=True,
            )
    for arg_key, (low, high) in guards.arg_ranges.items():
        if arg_key not in args:
            continue
        raw_val = args[arg_key]
        if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
            return ContractViolation(
                code=ReasonCode.ARG_POLICY_VIOLATION,
                tool=tool_name,
                message=f"Node guard expected numeric argument '{arg_key}'",
                recoverable=True,
            )
        if low is not None and raw_val < low:
            return ContractViolation(
                code=ReasonCode.ARG_POLICY_VIOLATION,
                tool=tool_name,
                message=f"Argument '{arg_key}'={raw_val} below node guard min {low}",
                recoverable=True,
            )
        if high is not None and raw_val > high:
            return ContractViolation(
                code=ReasonCode.ARG_POLICY_VIOLATION,
                tool=tool_name,
                message=f"Argument '{arg_key}'={raw_val} above node guard max {high}",
                recoverable=True,
            )
    return None


_T = TypeVar("_T")


def _run_coro_sync(fn: Callable[[], Awaitable[_T]]) -> _T:
    async def _runner() -> _T:
        return await fn()

    try:
        return anyio.run(_runner)
    except RuntimeError:
        import asyncio
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, _runner()).result()


class WorkflowEngine:
    """Executes declarative YAML `WorkflowDefinition` DAGs inside a guarded `Harness` `Session`."""

    def __init__(self, harness: Harness) -> None:
        self.harness = harness

    @staticmethod
    def _build_context(
        *,
        workflow: WorkflowDefinition,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any],
        execution_order: list[str],
        session: Session,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        merged_inputs = {**workflow.inputs, **dict(inputs)}
        ctx: dict[str, Any] = {}
        # Flatten workflow inputs first, then completed dict outputs in execution order
        for k, v in merged_inputs.items():
            ctx[k] = v
        for nid in execution_order:
            if nid in outputs and isinstance(outputs[nid], Mapping):
                for k, v in outputs[nid].items():
                    ctx[k] = v

        last_res = outputs[execution_order[-1]] if execution_order and execution_order[-1] in outputs else None
        ctx["inputs"] = merged_inputs
        ctx["nodes"] = {nid: outputs.get(nid) for nid in execution_order if nid in outputs}
        ctx["results"] = dict(outputs)
        ctx["state"] = session.state.snapshot()
        ctx["result"] = last_res
        if extra:
            ctx.update(extra)
        return ctx

    async def _run_tool_node(
        self,
        *,
        node: WorkflowNode,
        tool_name: str,
        raw_args: dict[str, Any],
        context: Mapping[str, Any],
        session: Session,
    ) -> tuple[Any, int, float, bool, str | None, bool]:
        """Run one tool invocation honoring node guards, timeouts, and retries.

        Returns `(output, attempts, latency_ms, cached, error_msg, halted)`.
        """
        rendered_args = render_template_value(raw_args, context)
        if not isinstance(rendered_args, dict):
            rendered_args = {}

        guard_err = _check_node_guards(node.guards, tool_name, rendered_args)
        if guard_err is not None:
            return None, 1, 0.0, False, f"{guard_err.code.value}: {guard_err.message}", False

        timeout_ms = node.timeout_ms or (node.guards.timeout_ms if node.guards else None)
        max_retries = max(node.retries, node.guards.retries if node.guards else 0)
        attempts = 0
        total_latency_ms = 0.0
        last_err = ""

        while attempts <= max_retries:
            attempts += 1
            call_id = f"wf_{node.id}_{attempts}_{uuid.uuid4().hex[:8]}"
            call = ToolCall(call_id=call_id, tool=tool_name, args=rendered_args)
            t0 = time.monotonic()

            res: Any = None
            timed_out = False
            if timeout_ms is not None:
                with anyio.move_on_after(timeout_ms / 1000.0) as scope:
                    res = await session.execute(call)
                timed_out = scope.cancelled_caught
            else:
                res = await session.execute(call)

            dt = max(0.0, (time.monotonic() - t0) * 1000.0)
            total_latency_ms += dt

            if timed_out:
                last_err = f"TOOL_TIMEOUT: node '{node.id}' exceeded timeout_ms={timeout_ms}"
                if attempts <= max_retries:
                    continue
                return None, attempts, total_latency_ms, False, last_err, False

            if isinstance(res, Ok):
                return res.value, attempts, total_latency_ms, res.cached, None, False

            if isinstance(res, Halt):
                return None, attempts, total_latency_ms, False, f"{res.reason.value}: {res.message}", True

            assert isinstance(res, ContractViolation)
            last_err = f"{res.code.value}: {res.message}"
            retryable = res.recoverable or res.code in {
                ReasonCode.TOOL_TIMEOUT,
                ReasonCode.TOOL_ERROR,
            }
            if attempts <= max_retries and retryable:
                continue
            return None, attempts, total_latency_ms, False, last_err, False

        return None, attempts, total_latency_ms, False, last_err, False

    async def _execute_loop_node(
        self,
        *,
        node: WorkflowNode,
        workflow: WorkflowDefinition,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any],
        execution_order: list[str],
        session: Session,
        resume_cursor: tuple[int, int] | None,
        approval_data: dict[str, Any] | None,
        approval_granted: bool | None,
    ) -> tuple[Any, int, int, float, str | None, bool]:
        t0 = time.monotonic()
        start_iter = resume_cursor[0] if resume_cursor is not None else 1
        start_step = resume_cursor[1] if resume_cursor is not None else 0
        history: list[Any] = []
        last_result: Any = None
        total_attempts = 0
        iterations_done = 0

        for it in range(start_iter, node.max_iterations + 1):
            iterations_done = it
            extra = {
                "iteration": it,
                "iter": it,
                "loop_result": last_result,
                "result": last_result,
                "history": history,
            }
            loop_ctx = self._build_context(
                workflow=workflow,
                inputs=inputs,
                outputs=outputs,
                execution_order=execution_order,
                session=session,
                extra=extra,
            )

            if (
                node.while_cond
                and it == start_iter
                and resume_cursor is None
                and not bool(evaluate_expression(node.while_cond, loop_ctx))
            ):
                break

            if node.steps:
                step_outputs: dict[str, Any] = {}
                step_start_idx = start_step if it == start_iter and resume_cursor is not None else 0
                for s_idx in range(step_start_idx, len(node.steps)):
                    sub = node.steps[s_idx]
                    sub_ctx = dict(loop_ctx)
                    sub_ctx["loop_steps"] = step_outputs
                    sub_ctx.update(step_outputs)

                    if sub.type is WorkflowNodeType.HUMAN_APPROVAL:
                        if (
                            resume_cursor is not None
                            and it == start_iter
                            and s_idx == start_step
                        ):
                            if approval_granted is False:
                                return (
                                    approval_data,
                                    total_attempts,
                                    iterations_done,
                                    (time.monotonic() - t0) * 1000.0,
                                    f"Human approval denied at loop step '{sub.id}'",
                                    True,
                                )
                            sub_out = {**(approval_data or {}), "approved": True}
                            step_outputs[sub.id] = sub_out
                            last_result = sub_out
                            continue

                        prompt = str(render_template_value(sub.prompt, sub_ctx))
                        payload = render_template_value(sub.payload, sub_ctx)
                        raise _LoopPauseException(
                            step_id=sub.id,
                            iteration=it,
                            step_idx=s_idx,
                            prompt=prompt,
                            payload=payload if isinstance(payload, dict) else {"value": payload},
                        )

                    if sub.type is WorkflowNodeType.TOOL_CALL:
                        assert sub.tool is not None
                        out, att, _dt, _c, err, halted = await self._run_tool_node(
                            node=sub,
                            tool_name=sub.tool,
                            raw_args=sub.args,
                            context=sub_ctx,
                            session=session,
                        )
                        total_attempts += att
                        if halted or err is not None:
                            return (
                                None,
                                total_attempts,
                                iterations_done,
                                (time.monotonic() - t0) * 1000.0,
                                err,
                                halted,
                            )
                        step_outputs[sub.id] = out
                        last_result = out
                    elif sub.type is WorkflowNodeType.BRANCH and sub.expression:
                        last_result = evaluate_expression(sub.expression, sub_ctx)
                        step_outputs[sub.id] = last_result

                history.append(last_result)
            else:
                assert node.tool is not None
                out, att, _dt, _c, err, halted = await self._run_tool_node(
                    node=node,
                    tool_name=node.tool,
                    raw_args=node.args,
                    context=loop_ctx,
                    session=session,
                )
                total_attempts += att
                if halted or err is not None:
                    return (
                        None,
                        total_attempts,
                        iterations_done,
                        (time.monotonic() - t0) * 1000.0,
                        err,
                        halted,
                    )
                last_result = out
                history.append(out)

            check_ctx = self._build_context(
                workflow=workflow,
                inputs=inputs,
                outputs=outputs,
                execution_order=execution_order,
                session=session,
                extra={
                    "iteration": it,
                    "iter": it,
                    "result": last_result,
                    "loop_result": last_result,
                    "history": history,
                },
            )
            if node.until and bool(evaluate_expression(node.until, check_ctx)):
                break
            if node.while_cond and not bool(evaluate_expression(node.while_cond, check_ctx)):
                break

        dt_ms = (time.monotonic() - t0) * 1000.0
        return last_result, max(1, total_attempts), iterations_done, dt_ms, None, False

    async def run(
        self,
        workflow: WorkflowDefinition,
        *,
        inputs: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        session: Session | None = None,
    ) -> WorkflowRunResult:
        """Execute a validated workflow DAG from start to finish or until `HUMAN_APPROVAL`."""
        validate_workflow(workflow)
        resolved_run_id = run_id or f"wf_{uuid.uuid4().hex[:12]}"
        return await self._execute_graph(
            workflow=workflow,
            inputs=dict(inputs or {}),
            run_id=resolved_run_id,
            session=session,
        )

    def run_sync(
        self,
        workflow: WorkflowDefinition,
        *,
        inputs: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        session: Session | None = None,
    ) -> WorkflowRunResult:
        """Synchronous wrapper around `await engine.run(...)`."""
        return _run_coro_sync(
            functools.partial(
                self.run,
                workflow,
                inputs=inputs,
                run_id=run_id,
                session=session,
            )
        )

    async def resume(
        self,
        workflow: WorkflowDefinition,
        checkpoint: WorkflowCheckpoint,
        *,
        approved: bool = True,
        response_data: Mapping[str, Any] | None = None,
        session: Session | None = None,
    ) -> WorkflowRunResult:
        """Resume a paused workflow from `checkpoint` after a `HUMAN_APPROVAL` gate."""
        validate_workflow(workflow)
        return await self._execute_graph(
            workflow=workflow,
            inputs=dict(checkpoint.inputs),
            run_id=checkpoint.run_id,
            session=session,
            checkpoint=checkpoint,
            approved=approved,
            response_data=dict(response_data or {}),
        )

    def resume_sync(
        self,
        workflow: WorkflowDefinition,
        checkpoint: WorkflowCheckpoint,
        *,
        approved: bool = True,
        response_data: Mapping[str, Any] | None = None,
        session: Session | None = None,
    ) -> WorkflowRunResult:
        """Synchronous wrapper around `await engine.resume(...)`."""
        return _run_coro_sync(
            functools.partial(
                self.resume,
                workflow,
                checkpoint,
                approved=approved,
                response_data=response_data,
                session=session,
            )
        )

    async def _execute_graph(
        self,
        *,
        workflow: WorkflowDefinition,
        inputs: dict[str, Any],
        run_id: str,
        session: Session | None = None,
        checkpoint: WorkflowCheckpoint | None = None,
        approved: bool | None = None,
        response_data: dict[str, Any] | None = None,
    ) -> WorkflowRunResult:
        node_map = workflow.node_map()
        edges = workflow.resolved_edges()
        incoming: dict[str, list[WorkflowEdge]] = {n.id: [] for n in workflow.nodes}
        outgoing: dict[str, list[WorkflowEdge]] = {n.id: [] for n in workflow.nodes}
        for e in edges:
            incoming[e.to_node].append(e)
            outgoing[e.from_node].append(e)

        node_results: dict[str, NodeExecutionRecord] = (
            dict(checkpoint.node_results)
            if checkpoint is not None
            else {
                n.id: NodeExecutionRecord(
                    node_id=n.id,
                    node_type=n.type,
                    status=NodeExecutionStatus.PENDING,
                )
                for n in workflow.nodes
            }
        )
        outputs: dict[str, Any] = dict(checkpoint.outputs) if checkpoint is not None else {}
        edge_states: dict[str, str] = (
            dict(checkpoint.edge_states)
            if checkpoint is not None
            else {_edge_key(e): "unresolved" for e in edges}
        )
        execution_order: list[str] = list(checkpoint.execution_order) if checkpoint else []
        execution_waves: list[list[str]] = (
            [list(w) for w in checkpoint.execution_waves] if checkpoint else []
        )

        # Acquire or resume session
        owns_session = session is None
        if session is not None:
            active_session = session
        elif checkpoint is not None and checkpoint.session_checkpoint is not None:
            active_session = self.harness.resume(checkpoint.session_checkpoint)
        else:
            active_session = self.harness.session(
                run_id=run_id,
                task=f"workflow:{workflow.name}",
                budgets=workflow.budgets or self.harness.default_budgets or Budgets(max_steps=200, max_tool_calls=200),
            )

        resumed_pending_id = checkpoint.pending_node_id if checkpoint is not None else None
        if resumed_pending_id is not None and resumed_pending_id in node_results:
            prev_rec = node_results[resumed_pending_id]
            node_results[resumed_pending_id] = prev_rec.model_copy(
                update={"status": NodeExecutionStatus.PENDING}
            )

        sem = anyio.Semaphore(workflow.max_parallelism)
        final_status: Literal["completed", "waiting_approval", "failed", "halted"] = "completed"
        error_msg: str | None = None
        pause_info: tuple[str, str | None, int | None, int | None, str, dict[str, Any]] | None = None

        async def _run_single_node(node: WorkflowNode) -> NodeExecutionRecord:
            nonlocal pause_info
            ctx = self._build_context(
                workflow=workflow,
                inputs=inputs,
                outputs=outputs,
                execution_order=execution_order,
                session=active_session,
            )
            t_node = time.monotonic()

            async with sem:
                with start_span(
                    f"workflow.node.{node.id}",
                    component="workflow",
                    attributes={"workflow": workflow.name, "node_id": node.id, "node_type": node.type.value},
                ) as node_span:
                    if node.type is WorkflowNodeType.TOOL_CALL:
                        assert node.tool is not None
                        out, att, dt_ms, cached, err, halted = await self._run_tool_node(
                            node=node,
                            tool_name=node.tool,
                            raw_args=node.args,
                            context=ctx,
                            session=active_session,
                        )
                        if halted:
                            node_span.set_status("ERROR", err or "halted")
                            return NodeExecutionRecord(
                                node_id=node.id,
                                node_type=node.type,
                                status=NodeExecutionStatus.FAILED,
                                attempts=att,
                                error=err,
                                latency_ms=dt_ms,
                            )
                        if err is not None:
                            on_err = node.guards.on_error if node.guards else "fail"
                            if on_err == "skip":
                                return NodeExecutionRecord(
                                    node_id=node.id,
                                    node_type=node.type,
                                    status=NodeExecutionStatus.SKIPPED,
                                    attempts=att,
                                    error=err,
                                    latency_ms=dt_ms,
                                )
                            if on_err == "continue":
                                return NodeExecutionRecord(
                                    node_id=node.id,
                                    node_type=node.type,
                                    status=NodeExecutionStatus.COMPLETED,
                                    attempts=att,
                                    output={"error": err},
                                    error=err,
                                    latency_ms=dt_ms,
                                )
                            node_span.set_status("ERROR", err)
                            return NodeExecutionRecord(
                                node_id=node.id,
                                node_type=node.type,
                                status=NodeExecutionStatus.FAILED,
                                attempts=att,
                                error=err,
                                latency_ms=dt_ms,
                            )
                        return NodeExecutionRecord(
                            node_id=node.id,
                            node_type=node.type,
                            status=NodeExecutionStatus.COMPLETED,
                            attempts=att,
                            output=out,
                            latency_ms=dt_ms,
                            cached=cached,
                        )

                    if node.type is WorkflowNodeType.BRANCH:
                        selected: str
                        if node.decision_tool:
                            out, att, dt_ms, _c, err, _h = await self._run_tool_node(
                                node=node,
                                tool_name=node.decision_tool,
                                raw_args=node.decision_args,
                                context=ctx,
                                session=active_session,
                            )
                            if err is not None:
                                node_span.set_status("ERROR", err)
                                return NodeExecutionRecord(
                                    node_id=node.id,
                                    node_type=node.type,
                                    status=NodeExecutionStatus.FAILED,
                                    attempts=att,
                                    error=err,
                                    latency_ms=dt_ms,
                                )
                            selected = _normalize_branch_value(out)
                        else:
                            assert node.expression is not None
                            eval_val = evaluate_expression(node.expression, ctx)
                            selected = _normalize_branch_value(eval_val)

                        # Map via explicit cases if provided
                        mapped_target = node.cases.get(selected, node.default)
                        dt_ms = (time.monotonic() - t_node) * 1000.0
                        return NodeExecutionRecord(
                            node_id=node.id,
                            node_type=node.type,
                            status=NodeExecutionStatus.COMPLETED,
                            attempts=1,
                            output={"branch": selected, **({"target": mapped_target} if mapped_target else {})},
                            selected_branch=selected,
                            latency_ms=dt_ms,
                        )

                    if node.type is WorkflowNodeType.PARALLEL:
                        if not node.branches:
                            return NodeExecutionRecord(
                                node_id=node.id,
                                node_type=node.type,
                                status=NodeExecutionStatus.COMPLETED,
                                output=ctx.get("result"),
                                latency_ms=(time.monotonic() - t_node) * 1000.0,
                            )
                        sub_results: dict[str, NodeExecutionRecord] = {}

                        async def _exec_branch(branch_node: WorkflowNode) -> None:
                            rec = await _run_single_node(branch_node)
                            sub_results[branch_node.id] = rec

                        if workflow.max_parallelism > 1 and node.allow_parallel:
                            async with anyio.create_task_group() as tg:
                                for b in node.branches:
                                    tg.start_soon(_exec_branch, b)
                        else:
                            for b in node.branches:
                                await _exec_branch(b)

                        dt_ms = (time.monotonic() - t_node) * 1000.0
                        branch_outputs = {
                            bid: rec.output
                            for bid, rec in sub_results.items()
                            if rec.status is NodeExecutionStatus.COMPLETED
                        }
                        failed_sub = [r for r in sub_results.values() if r.status is NodeExecutionStatus.FAILED]
                        for bid, rec in sub_results.items():
                            node_results[bid] = rec
                            if rec.status is NodeExecutionStatus.COMPLETED:
                                outputs[bid] = rec.output
                        if failed_sub:
                            return NodeExecutionRecord(
                                node_id=node.id,
                                node_type=node.type,
                                status=NodeExecutionStatus.FAILED,
                                output=branch_outputs,
                                error=failed_sub[0].error,
                                latency_ms=dt_ms,
                            )
                        return NodeExecutionRecord(
                            node_id=node.id,
                            node_type=node.type,
                            status=NodeExecutionStatus.COMPLETED,
                            attempts=1,
                            output=branch_outputs,
                            latency_ms=dt_ms,
                        )

                    if node.type is WorkflowNodeType.MERGE:
                        src_ids = list(node.sources) if node.sources else [
                            e.from_node
                            for e in incoming[node.id]
                            if edge_states.get(_edge_key(e)) == "active"
                        ]
                        vals = [
                            outputs[sid]
                            for sid in src_ids
                            if sid in outputs
                            and node_results[sid].status is NodeExecutionStatus.COMPLETED
                        ]
                        merged = _aggregate_values(node.aggregator, vals, field_path=node.field)
                        return NodeExecutionRecord(
                            node_id=node.id,
                            node_type=node.type,
                            status=NodeExecutionStatus.COMPLETED,
                            attempts=1,
                            output=merged,
                            latency_ms=(time.monotonic() - t_node) * 1000.0,
                        )

                    if node.type is WorkflowNodeType.LOOP:
                        cursor = (
                            (checkpoint.pending_loop_iteration, checkpoint.pending_loop_step_idx)
                            if (
                                checkpoint is not None
                                and checkpoint.pending_node_id == node.id
                                and checkpoint.pending_loop_iteration is not None
                                and checkpoint.pending_loop_step_idx is not None
                            )
                            else None
                        )
                        try:
                            out, att, iters, dt_ms, err, halted = await self._execute_loop_node(
                                node=node,
                                workflow=workflow,
                                inputs=inputs,
                                outputs=outputs,
                                execution_order=execution_order,
                                session=active_session,
                                resume_cursor=cursor,
                                approval_data=response_data if cursor is not None else None,
                                approval_granted=approved if cursor is not None else None,
                            )
                        except _LoopPauseException as pause:
                            pause_info = (
                                node.id,
                                pause.step_id,
                                pause.iteration,
                                pause.step_idx,
                                pause.prompt,
                                pause.payload,
                            )
                            return NodeExecutionRecord(
                                node_id=node.id,
                                node_type=node.type,
                                status=NodeExecutionStatus.WAITING_APPROVAL,
                                iterations=pause.iteration,
                                latency_ms=(time.monotonic() - t_node) * 1000.0,
                            )

                        if err is not None:
                            node_span.set_status("ERROR", err)
                            return NodeExecutionRecord(
                                node_id=node.id,
                                node_type=node.type,
                                status=NodeExecutionStatus.FAILED,
                                attempts=att,
                                iterations=iters,
                                error=err,
                                latency_ms=dt_ms,
                            )
                        return NodeExecutionRecord(
                            node_id=node.id,
                            node_type=node.type,
                            status=NodeExecutionStatus.COMPLETED,
                            attempts=att,
                            iterations=iters,
                            output=out,
                            latency_ms=dt_ms,
                        )

                    # HUMAN_APPROVAL
                    if node.require_when is not None and not bool(
                        evaluate_expression(node.require_when, ctx)
                    ):
                        return NodeExecutionRecord(
                            node_id=node.id,
                            node_type=node.type,
                            status=NodeExecutionStatus.COMPLETED,
                            attempts=1,
                            output={"approved": True, "auto_approved": True},
                            latency_ms=(time.monotonic() - t_node) * 1000.0,
                        )

                    if checkpoint is not None and checkpoint.pending_node_id == node.id:
                        if approved is False:
                            return NodeExecutionRecord(
                                node_id=node.id,
                                node_type=node.type,
                                status=NodeExecutionStatus.FAILED,
                                attempts=1,
                                output=response_data,
                                error="Human approval denied",
                                latency_ms=(time.monotonic() - t_node) * 1000.0,
                            )
                        return NodeExecutionRecord(
                            node_id=node.id,
                            node_type=node.type,
                            status=NodeExecutionStatus.COMPLETED,
                            attempts=1,
                            output={**(response_data or {}), "approved": True},
                            latency_ms=(time.monotonic() - t_node) * 1000.0,
                        )

                    rendered_prompt = str(render_template_value(node.prompt, ctx))
                    rendered_payload = render_template_value(node.payload, ctx)
                    pause_info = (
                        node.id,
                        None,
                        None,
                        None,
                        rendered_prompt,
                        rendered_payload if isinstance(rendered_payload, dict) else {"value": rendered_payload},
                    )
                    return NodeExecutionRecord(
                        node_id=node.id,
                        node_type=node.type,
                        status=NodeExecutionStatus.WAITING_APPROVAL,
                        latency_ms=(time.monotonic() - t_node) * 1000.0,
                    )

        with start_span(
            f"workflow.{workflow.name}",
            component="workflow",
            attributes={"workflow": workflow.name, "run_id": run_id},
        ) as wf_span:
            try:
                while True:
                    # 1. Propagate SKIPPED across nodes whose all incoming edges are pruned
                    progressed = True
                    while progressed:
                        progressed = False
                        for node in workflow.nodes:
                            rec = node_results[node.id]
                            if rec.status is not NodeExecutionStatus.PENDING:
                                continue
                            inc = incoming[node.id]
                            if inc and all(edge_states[_edge_key(e)] == "pruned" for e in inc):
                                node_results[node.id] = rec.model_copy(
                                    update={"status": NodeExecutionStatus.SKIPPED}
                                )
                                for e in outgoing[node.id]:
                                    edge_states[_edge_key(e)] = "pruned"
                                progressed = True

                    # 2. Collect ready nodes (all incoming resolved and >=1 active, or no incoming edges)
                    ready: list[WorkflowNode] = []
                    for node in workflow.nodes:
                        if node_results[node.id].status is not NodeExecutionStatus.PENDING:
                            continue
                        inc = incoming[node.id]
                        if not inc:
                            ready.append(node)
                            continue
                        if all(edge_states[_edge_key(e)] != "unresolved" for e in inc) and any(
                            edge_states[_edge_key(e)] == "active" for e in inc
                        ):
                            ready.append(node)

                    if not ready:
                        break

                    wave_records: dict[str, NodeExecutionRecord] = {}

                    can_parallel = (
                        workflow.max_parallelism > 1
                        and len(ready) > 1
                        and all(
                            n.allow_parallel and n.type is not WorkflowNodeType.HUMAN_APPROVAL
                            for n in ready
                        )
                    )
                    if can_parallel:
                        async def _exec_ready(
                            nd: WorkflowNode,
                            target_records: dict[str, NodeExecutionRecord],
                        ) -> None:
                            target_records[nd.id] = await _run_single_node(nd)

                        async with anyio.create_task_group() as tg:
                            for n in ready:
                                tg.start_soon(_exec_ready, n, wave_records)
                    else:
                        for n in ready:
                            wave_records[n.id] = await _run_single_node(n)
                            if pause_info is not None:
                                break

                    executed_in_wave: list[str] = []
                    for nid, rec in wave_records.items():
                        node_results[nid] = rec
                        if rec.status is NodeExecutionStatus.COMPLETED:
                            outputs[nid] = rec.output
                            execution_order.append(nid)
                            executed_in_wave.append(nid)
                            src_node = node_map[nid]
                            if src_node.type is WorkflowNodeType.BRANCH:
                                sel = rec.selected_branch or "default"
                                matched_any = False
                                for e in outgoing[nid]:
                                    if _edge_matches_branch(e, sel):
                                        edge_states[_edge_key(e)] = "active"
                                        matched_any = True
                                if not matched_any:
                                    for e in outgoing[nid]:
                                        if (e.when or e.label or "").strip().lower() == "default" or (
                                            src_node.default == e.to_node
                                        ):
                                            edge_states[_edge_key(e)] = "active"
                                            matched_any = True
                                for e in outgoing[nid]:
                                    if edge_states[_edge_key(e)] == "unresolved":
                                        edge_states[_edge_key(e)] = "pruned"
                            else:
                                for e in outgoing[nid]:
                                    edge_states[_edge_key(e)] = "active"
                        elif rec.status is NodeExecutionStatus.SKIPPED:
                            for e in outgoing[nid]:
                                edge_states[_edge_key(e)] = "pruned"
                        elif rec.status is NodeExecutionStatus.FAILED:
                            final_status = "halted" if (active_session.status is not RunStatus.RUNNING) else "failed"
                            error_msg = rec.error or f"Node '{nid}' failed"
                            wf_span.set_status("ERROR", error_msg)
                            break

                    if executed_in_wave:
                        execution_waves.append(executed_in_wave)

                    if pause_info is not None:
                        p_nid, p_sid, p_iter, p_sidx, p_prompt, p_payload = pause_info
                        wf_cp = WorkflowCheckpoint(
                            workflow_name=workflow.name,
                            run_id=run_id,
                            inputs=inputs,
                            pending_node_id=p_nid,
                            pending_step_id=p_sid,
                            pending_loop_iteration=p_iter,
                            pending_loop_step_idx=p_sidx,
                            pending_prompt=p_prompt,
                            pending_payload=p_payload,
                            node_results=node_results,
                            outputs=outputs,
                            edge_states=edge_states,
                            execution_order=execution_order,
                            execution_waves=execution_waves,
                            session_checkpoint=active_session.checkpoint(
                                RunStatus.HALTED_NEEDS_HUMAN, None
                            ),
                        )
                        return WorkflowRunResult(
                            workflow_name=workflow.name,
                            run_id=run_id,
                            status="waiting_approval",
                            node_results=node_results,
                            outputs=outputs,
                            final_output=outputs.get(execution_order[-1]) if execution_order else None,
                            execution_order=execution_order,
                            execution_waves=execution_waves,
                            pending_approval_node=p_nid,
                            pending_approval_prompt=p_prompt,
                            pending_approval_payload=p_payload,
                            checkpoint=wf_cp,
                        )

                    if final_status in {"failed", "halted"}:
                        return WorkflowRunResult(
                            workflow_name=workflow.name,
                            run_id=run_id,
                            status=final_status,
                            node_results=node_results,
                            outputs=outputs,
                            final_output=outputs.get(execution_order[-1]) if execution_order else None,
                            execution_order=execution_order,
                            execution_waves=execution_waves,
                            error=error_msg,
                        )

                # Unreachable pending nodes check
                final_out = outputs.get(execution_order[-1]) if execution_order else None
                return WorkflowRunResult(
                    workflow_name=workflow.name,
                    run_id=run_id,
                    status="completed",
                    node_results=node_results,
                    outputs=outputs,
                    final_output=final_out,
                    execution_order=execution_order,
                    execution_waves=execution_waves,
                )
            finally:
                if owns_session:
                    if pause_info is None and active_session.status is RunStatus.RUNNING:
                        await active_session.afinish(
                            outputs.get(execution_order[-1]) if execution_order else None
                        )
                    elif pause_info is not None:
                        active_session._run_close_hooks()


__all__ = [
    "NodeExecutionRecord",
    "NodeExecutionStatus",
    "WorkflowCheckpoint",
    "WorkflowEngine",
    "WorkflowRunResult",
]
