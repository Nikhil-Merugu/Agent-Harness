"""Supervisor Agent pattern orchestrating specialized A2A workers (sequential, fan-out, dynamic)."""
from __future__ import annotations

import functools
import inspect
import json
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from enum import StrEnum
from typing import Any, Literal, TypeVar

import anyio
from pydantic import Field

from harness.a2a.models import (
    A2AIntent,
    A2AMessage,
    A2ATaskState,
    AgentCard,
    AgentSkillCard,
    AuthSchemeConfig,
)
from harness.a2a.router import A2ARouter
from harness.approvals.manager import ApprovalWorkflowManager
from harness.core.models import Budgets, Frozen, Identifier, RunStatus
from harness.core.session import Harness, Session
from harness.providers.registry import ChatMessage, ProviderRegistry
from harness.providers.vault import ProviderName
from harness.telemetry import start_span

_T = TypeVar("_T")

WorkerHandlerFn = Callable[[Session, str, dict[str, Any]], Any]
ClassifierFn = Callable[[str, list["WorkerAgentSpec"], dict[str, Any]], Any]
QualityJudgeFn = Callable[[str, str, Any], Any]
AggregatorFn = Callable[[list["WorkerExecutionReport"]], Any]


class OrchestrationPattern(StrEnum):
    """Built-in Supervisor orchestration modes."""

    SEQUENTIAL = "sequential"
    FAN_OUT_FAN_IN = "fan_out_fan_in"
    DYNAMIC = "dynamic"


class FailurePolicy(StrEnum):
    """How the supervisor responds when a worker fails or violates quality/latency SLAs."""

    RETRY = "retry"
    ESCALATE = "escalate"
    FAIL = "fail"


class WorkerAgentSpec(Frozen):
    """Specialized narrow worker agent profile registered with the supervisor & A2A router."""

    role: Identifier
    agent_id: Identifier | None = None
    description: str = ""
    system_prompt: str = ""
    allowed_tools: tuple[str, ...] = ()
    budgets: Budgets = Field(
        default_factory=lambda: Budgets(max_steps=8, max_tool_calls=8, max_tokens=8000)
    )
    max_latency_ms: int | None = None
    required_scopes: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()

    @property
    def resolved_agent_id(self) -> str:
        return self.agent_id or f"worker_{self.role}"


class WorkerExecutionReport(Frozen):
    """Per-worker A2A delegation result, SLA latency, & quality judge outcome."""

    role: str
    agent_id: str
    task_id: str
    status: Literal["completed", "failed", "escalated"]
    output: Any = None
    latency_ms: float = 0.0
    attempts: int = 1
    quality_score: float | None = None
    cost_usd: float = 0.0
    error: str | None = None


class SupervisorResult(Frozen):
    """Aggregate result produced by `SupervisorAgent.run(...)`."""

    pattern: OrchestrationPattern
    selected_roles: tuple[str, ...]
    status: Literal["completed", "escalated", "failed"]
    worker_reports: list[WorkerExecutionReport] = Field(default_factory=list)
    aggregated_output: Any = None
    total_cost_usd: float = 0.0
    error: str | None = None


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


def _default_aggregate(reports: list[WorkerExecutionReport]) -> dict[str, Any]:
    return {
        "results_by_role": {r.role: r.output for r in reports if r.status == "completed"},
        "final": next(
            (r.output for r in reversed(reports) if r.status == "completed"),
            None,
        ),
        "completed_count": sum(1 for r in reports if r.status == "completed"),
    }


class SupervisorAgent:
    """Routes incoming tasks via A2A to narrow, budget-isolated worker agents with monitoring."""

    def __init__(
        self,
        harness: Harness,
        *,
        workers: Sequence[WorkerAgentSpec],
        worker_runners: Mapping[str, WorkerHandlerFn],
        router: A2ARouter | None = None,
        supervisor_id: str = "supervisor",
        auth_token: str | None = None,
        provider_registry: ProviderRegistry | None = None,
        provider: ProviderName | str | None = None,
        model: str | None = None,
        classifier: ClassifierFn | None = None,
        quality_judge: QualityJudgeFn | None = None,
        min_quality_score: float = 0.5,
        aggregator: AggregatorFn | None = None,
        approval_manager: ApprovalWorkflowManager | None = None,
        failure_policy: FailurePolicy | str = FailurePolicy.RETRY,
        max_retries: int = 1,
        max_dynamic_rounds: int = 6,
    ) -> None:
        self.harness = harness
        self.workers: dict[str, WorkerAgentSpec] = {w.role: w for w in workers}
        self._ordered_workers = list(workers)
        self.worker_runners = dict(worker_runners)
        self.router = router or A2ARouter()
        self.supervisor_id = supervisor_id
        self.provider_registry = provider_registry
        self.provider = provider
        self.model = model
        self._classifier = classifier
        self._quality_judge = quality_judge
        self.min_quality_score = min_quality_score
        self._aggregator = aggregator or _default_aggregate
        self.approval_manager = approval_manager
        self.failure_policy = FailurePolicy(failure_policy)
        self.max_retries = max(0, max_retries)
        self.max_dynamic_rounds = max(1, max_dynamic_rounds)

        all_scopes = {s for w in workers for s in w.required_scopes}
        if auth_token is None:
            resolved_token = f"sup_{uuid.uuid4().hex[:12]}"
            self.router.register_token(resolved_token, scopes=all_scopes | {"a2a:delegate"})
        else:
            resolved_token = auth_token
        self.auth_token = resolved_token
        self.client = self.router.client(supervisor_id, auth_token=self.auth_token)

        self._register_workers()

    def _register_workers(self) -> None:
        for spec in self._ordered_workers:
            runner = self.worker_runners.get(spec.role)
            if runner is None:
                raise ValueError(f"Missing worker runner for role '{spec.role}'")

            card = AgentCard(
                agent_id=spec.resolved_agent_id,
                name=f"Worker ({spec.role})",
                description=spec.description or spec.system_prompt,
                available_intents=(A2AIntent.DELEGATE_TASK, A2AIntent.REQUEST_INFO),
                required_scopes=spec.required_scopes,
                authentication=AuthSchemeConfig(
                    scheme="oauth2" if spec.required_scopes else "none",
                    scopes_supported=spec.required_scopes,
                ),
                skills=(
                    AgentSkillCard(
                        id=f"skill_{spec.role}",
                        name=spec.role,
                        description=spec.description,
                        required_scopes=spec.required_scopes,
                    ),
                ),
            )

            async def _worker_a2a_handler(
                msg: A2AMessage,
                *,
                _spec: WorkerAgentSpec = spec,
                _fn: WorkerHandlerFn = runner,
            ) -> dict[str, Any]:
                sess = self.harness.session(
                    run_id=f"w_{_spec.role}_{uuid.uuid4().hex[:8]}",
                    task=msg.task_description,
                    budgets=_spec.budgets,
                    allowed_tools=_spec.allowed_tools or None,
                    initial_state=dict(msg.context.get("shared_state") or {}),
                    tainted=bool(msg.context.get("is_tainted", False)),
                )
                with sess:
                    raw = _fn(sess, msg.task_description, dict(msg.context))
                    out = await raw if inspect.isawaitable(raw) else raw
                    if sess.status is RunStatus.RUNNING:
                        sess.finish(final_output=out)
                    return {
                        "role": _spec.role,
                        "output": out,
                        "status": sess.status.value,
                        "steps": sess.steps,
                        "tokens": sess.total_tokens,
                        "cost_usd": sess.cost_incurred,
                    }

            self.router.register_agent(card, _worker_a2a_handler, replace=True)

    async def classify_role(
        self,
        task: str,
        *,
        context: dict[str, Any] | None = None,
        executed_roles: Sequence[str] = (),
    ) -> str:
        """Select the next worker role using custom classifier, LLM router, or keyword fallback."""
        ctx = dict(context or {})
        ctx["executed_roles"] = list(executed_roles)

        if self._classifier is not None:
            raw = self._classifier(task, self._ordered_workers, ctx)
            chosen = await raw if inspect.isawaitable(raw) else raw
            return str(chosen)

        if self.provider_registry is not None:
            roles_desc = "\n".join(
                f"- {w.role}: {w.description or w.system_prompt or w.role}"
                for w in self._ordered_workers
            )
            prompt = (
                "Select the single best worker role from the list below for this task, "
                "or reply DONE if all work in `executed_roles` satisfies the task.\n"
                f"Task: {task}\n"
                f"Executed roles: {list(executed_roles)}\n"
                f"Roles:\n{roles_desc}\n"
                "Respond with JSON: {\"role\": \"<role_or_DONE>\"}"
            )
            try:
                resp = await self.provider_registry.chat(
                    [ChatMessage(role="user", content=prompt)],
                    provider=self.provider,
                    model=self.model,
                    temperature=0.0,
                    max_tokens=128,
                )
                txt = resp.text.strip()
                if txt.startswith("{"):
                    parsed = json.loads(txt)
                    cand = str(parsed.get("role", "")).strip()
                    if cand.upper() == "DONE":
                        return "DONE"
                    if cand in self.workers:
                        return cand
                for w in self._ordered_workers:
                    if w.role.lower() in txt.lower():
                        return w.role
                if "done" in txt.lower():
                    return "DONE"
            except Exception as exc:  # noqa: BLE001 - safe fallback to deterministic routing
                del exc

        # Deterministic keyword + unexecuted fallback
        lowered = task.lower()
        for w in self._ordered_workers:
            if w.role in executed_roles:
                continue
            if w.role.lower() in lowered or any(kw.lower() in lowered for kw in w.keywords):
                return w.role
        for w in self._ordered_workers:
            if w.role not in executed_roles:
                return w.role
        return "DONE"

    async def _evaluate_quality(self, role: str, task: str, output: Any) -> float | None:
        if self._quality_judge is not None:
            raw = self._quality_judge(role, task, output)
            val = await raw if inspect.isawaitable(raw) else raw
            return float(val)
        if self.provider_registry is not None:
            try:
                resp = await self.provider_registry.chat(
                    [
                        ChatMessage(
                            role="user",
                            content=(
                                f"Rate worker '{role}' output for task '{task}' from 0.0 to 1.0 as JSON "
                                '{"score": 0.0..1.0}.\n'
                                f"Output: {output}"
                            ),
                        )
                    ],
                    provider=self.provider,
                    model=self.model,
                    temperature=0.0,
                    max_tokens=64,
                )
                data = json.loads(resp.text.strip())
                return float(data["score"])
            except Exception:  # noqa: BLE001
                return None
        return None

    async def _delegate_with_supervision(
        self,
        spec: WorkerAgentSpec,
        task: str,
        *,
        context: dict[str, Any],
    ) -> WorkerExecutionReport:
        max_attempts = 1 + self.max_retries if self.failure_policy is FailurePolicy.RETRY else 1
        attempts = 0
        last_error: str | None = None
        last_task_id = ""
        last_dt_ms = 0.0
        last_score: float | None = None
        last_cost = 0.0

        while attempts < max_attempts:
            attempts += 1
            t0 = time.monotonic()
            task_rec = await self.client.delegate_task(
                spec.resolved_agent_id,
                task,
                context=context,
                deadline_ms=spec.max_latency_ms,
                scopes=spec.required_scopes,
            )
            dt_ms = max(0.0, (time.monotonic() - t0) * 1000.0)
            last_task_id = task_rec.task_id
            last_dt_ms = dt_ms

            if task_rec.state is not A2ATaskState.COMPLETED:
                last_error = task_rec.error or f"Worker ended in state {task_rec.state.value}"
                continue

            payload = task_rec.output if isinstance(task_rec.output, Mapping) else {"output": task_rec.output}
            worker_out = payload.get("output")
            last_cost = float(payload.get("cost_usd", 0.0))

            if spec.max_latency_ms is not None and dt_ms > spec.max_latency_ms:
                last_error = f"Worker latency {dt_ms:.1f}ms exceeded threshold {spec.max_latency_ms}ms"
                continue
            if (
                spec.budgets.cost_budget_usd is not None
                and last_cost > float(spec.budgets.cost_budget_usd) + 1e-9
            ):
                last_error = f"Worker cost ${last_cost:.4f} exceeded budget ${spec.budgets.cost_budget_usd:.4f}"
                continue

            q_score = await self._evaluate_quality(spec.role, task, worker_out)
            last_score = q_score
            if q_score is not None and q_score < self.min_quality_score:
                last_error = (
                    f"Worker output quality score {q_score:.2f} < min_quality_score {self.min_quality_score:.2f}"
                )
                continue

            return WorkerExecutionReport(
                role=spec.role,
                agent_id=spec.resolved_agent_id,
                task_id=task_rec.task_id,
                status="completed",
                output=worker_out,
                latency_ms=round(dt_ms, 3),
                attempts=attempts,
                quality_score=q_score,
                cost_usd=last_cost,
            )

        if self.failure_policy is FailurePolicy.ESCALATE:
            if self.approval_manager is not None:
                await self.approval_manager.create_checkpoint(
                    agent_id=spec.resolved_agent_id,
                    tool="supervisor_escalation",
                    args={"role": spec.role, "task": task},
                    reason=last_error or "Worker supervision check failed",
                )
            return WorkerExecutionReport(
                role=spec.role,
                agent_id=spec.resolved_agent_id,
                task_id=last_task_id,
                status="escalated",
                latency_ms=round(last_dt_ms, 3),
                attempts=attempts,
                quality_score=last_score,
                cost_usd=last_cost,
                error=last_error,
            )

        return WorkerExecutionReport(
            role=spec.role,
            agent_id=spec.resolved_agent_id,
            task_id=last_task_id,
            status="failed",
            latency_ms=round(last_dt_ms, 3),
            attempts=attempts,
            quality_score=last_score,
            cost_usd=last_cost,
            error=last_error or "Worker execution failed",
        )

    async def run(
        self,
        task: str,
        *,
        pattern: OrchestrationPattern | str = OrchestrationPattern.DYNAMIC,
        roles: Sequence[str] | None = None,
        context: Mapping[str, Any] | None = None,
        parent_session: Session | None = None,
    ) -> SupervisorResult:
        """Orchestrate worker agents over A2A using sequential, fan-out/fan-in, or dynamic routing."""
        resolved_pattern = OrchestrationPattern(pattern)
        shared_ctx = dict(context or {})
        if parent_session is not None:
            shared_ctx.setdefault("is_tainted", parent_session.is_tainted)
            shared_ctx.setdefault("shared_state", parent_session.state.snapshot())

        reports: list[WorkerExecutionReport] = []
        selected: list[str] = []

        with start_span(
            f"supervisor.{resolved_pattern.value}",
            component="agents",
            attributes={"supervisor": self.supervisor_id, "pattern": resolved_pattern.value},
        ):
            if resolved_pattern is OrchestrationPattern.SEQUENTIAL:
                plan = list(roles) if roles is not None else [w.role for w in self._ordered_workers]
                for role in plan:
                    spec = self.workers.get(role)
                    if spec is None:
                        return SupervisorResult(
                            pattern=resolved_pattern,
                            selected_roles=tuple(selected),
                            status="failed",
                            worker_reports=reports,
                            error=f"Unknown worker role '{role}'",
                        )
                    selected.append(role)
                    rep = await self._delegate_with_supervision(spec, task, context=shared_ctx)
                    reports.append(rep)
                    if rep.status != "completed":
                        return SupervisorResult(
                            pattern=resolved_pattern,
                            selected_roles=tuple(selected),
                            status="escalated" if rep.status == "escalated" else "failed",
                            worker_reports=reports,
                            total_cost_usd=round(sum(r.cost_usd for r in reports), 6),
                            error=rep.error,
                        )
                    shared_ctx["previous_output"] = rep.output
                    shared_ctx[f"{role}_output"] = rep.output

            elif resolved_pattern is OrchestrationPattern.FAN_OUT_FAN_IN:
                plan = list(roles) if roles is not None else [w.role for w in self._ordered_workers]
                selected.extend(plan)
                fan_reports: dict[str, WorkerExecutionReport] = {}

                async def _run_fan(role_name: str, target: dict[str, WorkerExecutionReport]) -> None:
                    sp = self.workers[role_name]
                    target[role_name] = await self._delegate_with_supervision(
                        sp, task, context=dict(shared_ctx)
                    )

                async with anyio.create_task_group() as tg:
                    for role in plan:
                        if role not in self.workers:
                            return SupervisorResult(
                                pattern=resolved_pattern,
                                selected_roles=tuple(selected),
                                status="failed",
                                error=f"Unknown worker role '{role}'",
                            )
                        tg.start_soon(_run_fan, role, fan_reports)

                for role in plan:
                    rep = fan_reports[role]
                    reports.append(rep)
                    if rep.status != "completed":
                        return SupervisorResult(
                            pattern=resolved_pattern,
                            selected_roles=tuple(selected),
                            status="escalated" if rep.status == "escalated" else "failed",
                            worker_reports=reports,
                            total_cost_usd=round(sum(r.cost_usd for r in reports), 6),
                            error=rep.error,
                        )

            else:  # DYNAMIC
                for _round in range(self.max_dynamic_rounds):
                    next_role = await self.classify_role(
                        task, context=shared_ctx, executed_roles=selected
                    )
                    if next_role == "DONE":
                        break
                    spec = self.workers.get(next_role)
                    if spec is None:
                        return SupervisorResult(
                            pattern=resolved_pattern,
                            selected_roles=tuple(selected),
                            status="failed",
                            worker_reports=reports,
                            error=f"Classifier returned unknown role '{next_role}'",
                        )
                    selected.append(next_role)
                    rep = await self._delegate_with_supervision(spec, task, context=shared_ctx)
                    reports.append(rep)
                    if rep.status != "completed":
                        return SupervisorResult(
                            pattern=resolved_pattern,
                            selected_roles=tuple(selected),
                            status="escalated" if rep.status == "escalated" else "failed",
                            worker_reports=reports,
                            total_cost_usd=round(sum(r.cost_usd for r in reports), 6),
                            error=rep.error,
                        )
                    shared_ctx["previous_output"] = rep.output
                    shared_ctx[f"{next_role}_output"] = rep.output

            aggregated = self._aggregator(reports)
            return SupervisorResult(
                pattern=resolved_pattern,
                selected_roles=tuple(selected),
                status="completed",
                worker_reports=reports,
                aggregated_output=aggregated,
                total_cost_usd=round(sum(r.cost_usd for r in reports), 6),
            )

    def run_sync(
        self,
        task: str,
        *,
        pattern: OrchestrationPattern | str = OrchestrationPattern.DYNAMIC,
        roles: Sequence[str] | None = None,
        context: Mapping[str, Any] | None = None,
        parent_session: Session | None = None,
    ) -> SupervisorResult:
        """Synchronous convenience wrapper over `await supervisor.run(...)`."""
        return _run_coro_sync(
            functools.partial(
                self.run,
                task,
                pattern=pattern,
                roles=roles,
                context=context,
                parent_session=parent_session,
            )
        )


__all__ = [
    "AggregatorFn",
    "ClassifierFn",
    "FailurePolicy",
    "OrchestrationPattern",
    "QualityJudgeFn",
    "SupervisorAgent",
    "SupervisorResult",
    "WorkerAgentSpec",
    "WorkerExecutionReport",
    "WorkerHandlerFn",
]
