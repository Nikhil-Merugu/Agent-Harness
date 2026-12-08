"""Bounded sub-agent spawner, `AGENTS.md` registry, and skill-scoped LLM agent loop."""
from __future__ import annotations

import builtins
import math
import re
from collections.abc import Callable, Coroutine, Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from harness.agents.goal_check import GoalCheckVerifier
from harness.context.assembler import ContextAssembler
from harness.core.errors import HarnessHaltError
from harness.core.models import (
    Budgets,
    ContractViolation,
    ExecuteResult,
    Frozen,
    Halt,
    Identifier,
    ModelTurn,
    Ok,
    ReasonCode,
    RunStatus,
    SideEffect,
    ToolCall,
)
from harness.core.session import Harness, Session
from harness.providers.registry import ProviderRegistry
from harness.providers.vault import ProviderName
from harness.skills.loader import SkillDefinition, SkillRegistry
from harness.telemetry import baggage_scope, start_span
from harness.tools.decorator import get_active_session
from harness.trace.events import AgentSpawned, Event
from harness.trace.writer import JsonlSink, MemorySink, TraceSink, read_trace

_AGENT_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n(.*))?\Z", re.DOTALL)


class AgentFrontmatter(Frozen):
    """Strict YAML frontmatter schema for `AGENTS.md` definitions."""

    name: Identifier
    role: str
    description: str
    skill_name: Identifier
    budget_fraction: float = Field(default=0.4, gt=0.0, le=1.0)
    max_depth: int = Field(default=3, ge=1, le=10)
    provider: ProviderName | None = None
    model: str | None = None


class AgentDefinition(Frozen):
    """Declarative agent profile always bound to an explicit `skill_name`."""

    name: Identifier
    role: str
    description: str
    skill_name: Identifier
    budget_fraction: float = 0.4
    max_depth: int = 3
    provider: ProviderName | None = None
    model: str | None = None
    system_policy: str = ""
    source_path: str | None = None


def parse_agent_markdown(
    raw_text: str,
    *,
    source_path: str | Path | None = None,
) -> AgentDefinition:
    """Parse an `AGENTS.md` definition (YAML frontmatter + system policy Markdown body)."""
    match = _AGENT_FRONTMATTER_RE.match(raw_text)
    if match is None:
        raise ValueError("AGENTS.md must begin with YAML frontmatter enclosed by `---`")
    loaded = yaml.safe_load(match.group(1))
    if not isinstance(loaded, dict):
        raise TypeError("AGENTS.md YAML frontmatter must parse to a mapping")
    fm = AgentFrontmatter.model_validate(loaded)
    return AgentDefinition(
        name=fm.name,
        role=fm.role,
        description=fm.description,
        skill_name=fm.skill_name,
        budget_fraction=fm.budget_fraction,
        max_depth=fm.max_depth,
        provider=fm.provider,
        model=fm.model,
        system_policy=(match.group(2) or "").strip(),
        source_path=str(source_path) if source_path is not None else None,
    )


def builtin_default_agents() -> list[AgentDefinition]:
    """Built-in specialist agents paired 1-to-1 with built-in `SKILL.md` profiles."""
    return [
        AgentDefinition(
            name="coordinator-agent",
            role="Coordinator",
            description="Plans work and delegates bounded slices to specialist sub-agents.",
            skill_name="coordinator",
            system_policy="Decompose tasks safely and delegate via spawn_agent.",
        ),
        AgentDefinition(
            name="sql-analyst-agent",
            role="SQL Analyst",
            description="Runs read-only analytics against SQL/DuckDB connectors.",
            skill_name="sql-analyst",
            system_policy="Inspect schemas first and execute read-only SELECT queries.",
        ),
        AgentDefinition(
            name="workspace-researcher-agent",
            role="Workspace Researcher",
            description="Reads sandboxed workspace files and writes drafts under ./drafts/.",
            skill_name="workspace-researcher",
            system_policy="Read workspace files safely and summarize findings into ./drafts/.",
        ),
        AgentDefinition(
            name="refund-operator-agent",
            role="Refund Operator",
            description="Verifies customers, inspects orders, and issues bounded refunds.",
            skill_name="refund-operator",
            system_policy="Verify customer identity before issuing any refund.",
        ),
    ]


class AgentRegistry:
    """Catalog of declarative agent profiles validating skill bindings."""

    def __init__(self, initial: builtins.list[AgentDefinition] | None = None) -> None:
        self._agents: dict[str, AgentDefinition] = {}
        for item in initial or ():
            self.register(item)

    @classmethod
    def with_defaults(cls) -> AgentRegistry:
        return cls(initial=builtin_default_agents())

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        *,
        include_defaults: bool = False,
    ) -> AgentRegistry:
        reg = cls.with_defaults() if include_defaults else cls()
        root = Path(directory)
        if not root.exists():
            return reg
        for agent_path in sorted({*root.rglob("AGENTS.md"), *root.rglob("*.agent.md")}):
            if agent_path.is_file():
                agent = parse_agent_markdown(
                    agent_path.read_text(encoding="utf-8"), source_path=agent_path
                )
                reg.register(agent, replace=True)
        return reg

    def register(self, agent: AgentDefinition, *, replace: bool = False) -> AgentDefinition:
        if not replace and agent.name in self._agents:
            raise ValueError(f"Agent '{agent.name}' is already registered")
        self._agents[agent.name] = agent
        return agent

    def get(self, name: str) -> AgentDefinition | None:
        return self._agents.get(name)

    def list(self) -> builtins.list[AgentDefinition]:
        return [self._agents[k] for k in sorted(self._agents)]

    def validate_skills(self, skill_registry: SkillRegistry) -> None:
        """Verify every registered agent resolves cleanly to an existing skill."""
        missing = [
            f"{a.name} -> {a.skill_name}"
            for a in self._agents.values()
            if a.skill_name not in skill_registry
        ]
        if missing:
            raise ValueError(f"Agents reference unknown skills: {', '.join(missing)}")


ChildRunnerFn = Callable[[Session, str, SkillDefinition], Coroutine[Any, Any, Any]]


class BudgetCarveFractions(Frozen):
    """Per-dimension fractional budget allocation carved from remaining parent capacity."""

    steps: float = Field(default=0.4, gt=0.0, le=1.0)
    tool_calls: float = Field(default=0.4, gt=0.0, le=1.0)
    tokens: float = Field(default=0.4, gt=0.0, le=1.0)
    wall_time_ms: float = Field(default=0.4, gt=0.0, le=1.0)
    cost_usd: float = Field(default=0.4, gt=0.0, le=1.0)


def carve_child_budgets(
    parent: Session,
    *,
    fraction: float = 0.4,
    fractions: BudgetCarveFractions | Mapping[str, float] | None = None,
    skill: SkillDefinition | None = None,
) -> Budgets:
    """Carve bounded child budgets from remaining parent capacity (strictly <= remaining)."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    if isinstance(fractions, BudgetCarveFractions):
        f_cfg = fractions
    elif fractions is not None:
        f_cfg = BudgetCarveFractions(
            steps=float(fractions.get("steps", fraction)),
            tool_calls=float(fractions.get("tool_calls", fraction)),
            tokens=float(fractions.get("tokens", fraction)),
            wall_time_ms=float(fractions.get("wall_time_ms", fraction)),
            cost_usd=float(fractions.get("cost_usd", fraction)),
        )
    else:
        f_cfg = BudgetCarveFractions(
            steps=fraction,
            tool_calls=fraction,
            tokens=fraction,
            wall_time_ms=fraction,
            cost_usd=fraction,
        )

    rem_steps = parent.remaining_steps
    rem_calls = parent.remaining_tool_calls
    rem_tokens = parent.remaining_tokens
    rem_wall = parent.remaining_wall_time_ms
    rem_cost = parent.remaining_cost_usd

    if rem_steps < 1:
        raise HarnessHaltError(
            Halt(
                status=RunStatus.BUDGET_EXCEEDED,
                reason=ReasonCode.BUDGET_STEPS,
                message="Parent session has 0 remaining steps for sub-agent spawn",
                checkpoint=parent.checkpoint(RunStatus.BUDGET_EXCEEDED, ReasonCode.BUDGET_STEPS),
            )
        )
    if rem_tokens < 1:
        raise HarnessHaltError(
            Halt(
                status=RunStatus.BUDGET_EXCEEDED,
                reason=ReasonCode.BUDGET_TOKENS,
                message="Parent session has 0 remaining tokens for sub-agent spawn",
                checkpoint=parent.checkpoint(RunStatus.BUDGET_EXCEEDED, ReasonCode.BUDGET_TOKENS),
            )
        )

    steps = max(1, min(rem_steps, math.floor(rem_steps * f_cfg.steps)))
    calls = max(1, min(rem_calls, math.floor(rem_calls * f_cfg.tool_calls))) if rem_calls >= 1 else 0
    tokens = max(1, min(rem_tokens, math.floor(rem_tokens * f_cfg.tokens)))
    wall = max(1, min(rem_wall, math.floor(rem_wall * f_cfg.wall_time_ms))) if rem_wall >= 1 else 1
    cost_budget: float | None = None
    if rem_cost is not None:
        cost_budget = round(max(0.0, min(rem_cost, rem_cost * f_cfg.cost_usd)), 6)

    if skill is not None and skill.budget_override is not None:
        ov = skill.budget_override
        steps = min(steps, ov.max_steps)
        calls = min(calls, ov.max_tool_calls)
        tokens = min(tokens, ov.max_tokens)
        wall = min(wall, ov.max_wall_time_ms)
        if ov.cost_budget_usd is not None:
            cost_budget = (
                min(cost_budget, float(ov.cost_budget_usd))
                if cost_budget is not None
                else float(ov.cost_budget_usd)
            )

    return Budgets(
        max_steps=steps,
        max_tool_calls=calls,
        max_tokens=tokens,
        max_wall_time_ms=wall,
        max_repairs=parent.budgets.max_repairs,
        cost_budget_usd=cost_budget,
    )


class SubAgentSpawner:
    """Instantiates skill-scoped child Sessions with carved budgets and taint inheritance."""

    def __init__(
        self,
        *,
        skill_registry: SkillRegistry,
        runner: ChildRunnerFn,
        budget_fraction: float = 0.4,
        budget_fractions: BudgetCarveFractions | Mapping[str, float] | None = None,
        max_depth: int = 3,
        trace_dir: str | Path | None = None,
        escalate_budget_exceeded: bool = False,
        escalation_policy: Literal["escalate", "return_error", "raise"] = "escalate",
    ) -> None:
        self.skill_registry = skill_registry
        self.runner = runner
        self.budget_fraction = budget_fraction
        self.budget_fractions = budget_fractions
        self.max_depth = max_depth
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        self.escalate_budget_exceeded = escalate_budget_exceeded
        self.escalation_policy = escalation_policy

    async def spawn(
        self,
        *,
        parent: Session,
        role: str,
        task: str,
        skill_name: str,
        goal_check: GoalCheckVerifier | None = None,
        output_schema: type[BaseModel] | None = None,
    ) -> dict[str, Any]:
        if parent.spawn_depth >= self.max_depth:
            raise ValueError(
                f"Sub-agent spawn depth limit reached ({parent.spawn_depth}/{self.max_depth})"
            )

        skill = self.skill_registry.get(skill_name)
        if skill is None:
            raise ValueError(f"Unknown skill {skill_name!r}; every sub-agent requires a valid skill")

        child_budgets = carve_child_budgets(
            parent,
            fraction=self.budget_fraction,
            fractions=self.budget_fractions,
            skill=skill,
        )
        parent.reserve_child_budgets(child_budgets)

        # Pick child sink: file trace in `trace_dir` when set, else in-memory sink
        child_run_id = f"{parent.run_id}_sub_{parent.steps}_{parent.spawn_depth + 1}"
        child_sink: TraceSink
        if self.trace_dir is not None:
            child_sink = JsonlSink.for_run(self.trace_dir, child_run_id)
            owns_sink = True
        else:
            child_sink = MemorySink()
            owns_sink = False

        child_session = Session(
            parent.registry,
            task=task,
            run_id=child_run_id,
            budgets=child_budgets,
            initial_state=parent.state.snapshot(),
            output_schema=output_schema or (goal_check.output_schema if goal_check else None),
            sink=child_sink,
            clock=parent.tracer.clock,
            monotonic=parent.monotonic,
            tainted=parent.is_tainted,
            taint_sources=parent.taint_sources,
            metrics=parent._metrics,
            parent_run_id=parent.run_id,
            spawn_depth=parent.spawn_depth + 1,
            skill=skill,
            _owns_sink=owns_sink,
        )

        parent.tracer.emit(
            AgentSpawned,
            step=parent.steps,
            parent_run_id=parent.run_id,
            child_run_id=child_session.run_id,
            role=role,
            skill_name=skill.name,
            allocated_budgets=child_budgets,
        )
        if parent.is_tainted and parent._metrics is not None:
            parent._metrics.record_taint_cascade()

        child_output: Any = None
        breach_reason: ReasonCode | None = None
        with (
            start_span(
                f"subagent.{role}",
                component="session",
                attributes={
                    "parent_run_id": parent.run_id,
                    "child_run_id": child_run_id,
                    "skill": skill.name,
                    "spawn_depth": child_session.spawn_depth,
                },
            ),
            baggage_scope(session_id=child_run_id),
            child_session,
        ):
            if goal_check is not None:
                child_session.set_goal_check(goal_check.bind(child_session))
            try:
                child_output = await self.runner(child_session, task, skill)
                if child_session.status is RunStatus.RUNNING:
                    fin_res = await child_session.finalize(child_output)
                    if isinstance(fin_res, Ok):
                        child_output = fin_res.value
                    elif isinstance(fin_res, ContractViolation):
                        child_output = {"violation": fin_res.render()}
                    else:
                        child_output = {"halted": fin_res.reason.value}
            finally:
                breach_reason = parent.consume_child_usage(
                    steps=child_session.steps,
                    tool_calls=child_session.tool_calls,
                    tokens=child_session.total_tokens,
                    cost_usd=child_session.cost_incurred,
                    reserved=child_budgets,
                    child_tainted=child_session.is_tainted,
                    child_label=f"subagent:{role}",
                )

        escalated = False
        failure_reason: ReasonCode | None = breach_reason
        if (
            failure_reason is None
            and self.escalate_budget_exceeded
            and child_session.status is RunStatus.BUDGET_EXCEEDED
        ):
            failure_reason = (
                child_session.last_halt.reason
                if child_session.last_halt is not None
                else ReasonCode.BUDGET_STEPS
            )

        if failure_reason is not None:
            if self.escalation_policy == "raise":
                raise HarnessHaltError(
                    Halt(
                        status=RunStatus.BUDGET_EXCEEDED,
                        reason=failure_reason,
                        message=f"Sub-agent '{role}' budget breach ({failure_reason.value})",
                        checkpoint=parent.checkpoint(RunStatus.BUDGET_EXCEEDED, failure_reason),
                    )
                )
            if self.escalation_policy == "escalate":
                escalated = True
                parent.escalate_budget_halt(
                    failure_reason,
                    f"Sub-agent '{role}' caused budget exhaustion ({failure_reason.value})",
                )

        unused_returned = {
            "steps": max(0, child_budgets.max_steps - child_session.steps),
            "tool_calls": max(0, child_budgets.max_tool_calls - child_session.tool_calls),
            "tokens": max(0, child_budgets.max_tokens - child_session.total_tokens),
            "cost_usd": (
                round(max(0.0, float(child_budgets.cost_budget_usd) - child_session.cost_incurred), 6)
                if child_budgets.cost_budget_usd is not None
                else None
            ),
        }

        return {
            "child_run_id": child_session.run_id,
            "parent_run_id": parent.run_id,
            "role": role,
            "skill_name": skill.name,
            "status": child_session.status.value,
            "is_tainted": child_session.is_tainted,
            "steps_used": child_session.steps,
            "steps_taken": child_session.steps,
            "tool_calls_used": child_session.tool_calls,
            "tokens_used": child_session.total_tokens,
            "cost_incurred": child_session.cost_incurred,
            "state_hash": child_session.state.hash(),
            "carved_budgets": child_budgets.model_dump(mode="json"),
            "unused_returned": unused_returned,
            "parent_remaining_steps": parent.remaining_steps,
            "parent_remaining_tokens": parent.remaining_tokens,
            "budget_escalated": escalated,
            "output": child_output,
        }

    def register_tool(
        self,
        harness: Harness,
        *,
        name: str = "spawn_agent",
        replace: bool = False,
    ) -> Any:
        """Register the built-in `spawn_agent(role, task, skill_name)` tool on `harness`."""
        spawner = self

        def _spawn_preflight(call: ToolCall, _state: dict[str, Any]) -> ContractViolation | None:
            parent = get_active_session()
            if parent is None:
                return ContractViolation(
                    code=ReasonCode.PRECONDITION_FAILED,
                    tool=call.tool,
                    message="spawn_agent requires an active Session",
                )
            if parent.spawn_depth >= spawner.max_depth:
                return ContractViolation(
                    code=ReasonCode.PRECONDITION_FAILED,
                    tool=call.tool,
                    message=(
                        f"Recursive sub-agent depth exceeded ({parent.spawn_depth}/{spawner.max_depth})"
                    ),
                    hint="Finish the task without spawning further sub-agents.",
                )
            skill_name = str(call.args.get("skill_name", ""))
            if skill_name not in spawner.skill_registry:
                return ContractViolation(
                    code=ReasonCode.PRECONDITION_FAILED,
                    tool=call.tool,
                    message=f"Unknown skill {skill_name!r} for sub-agent spawn",
                    hint="Provide a registered skill_name from SkillRegistry.",
                )
            if parent.remaining_steps < 1:
                return ContractViolation(
                    code=ReasonCode.BUDGET_STEPS,
                    tool=call.tool,
                    message="Parent session has insufficient remaining steps for sub-agent",
                )
            if parent.remaining_tokens < 1:
                return ContractViolation(
                    code=ReasonCode.BUDGET_TOKENS,
                    tool=call.tool,
                    message="Parent session has insufficient remaining tokens for sub-agent",
                )
            return None

        if replace:
            harness.registry.unregister(name)

        @harness.tool(
            name=name,
            side_effect=SideEffect.READ,
            untrusted=False,
            pre_flight=[_spawn_preflight],
            require_session=True,
        )
        async def spawn_agent(role: str, task: str, skill_name: str) -> dict[str, Any]:
            """Spawn a bounded, skill-scoped child agent inheriting parent taint."""
            parent = get_active_session()
            if parent is None:
                raise RuntimeError("spawn_agent requires an active Session")
            return await spawner.spawn(
                parent=parent,
                role=role,
                task=task,
                skill_name=skill_name,
            )

        return spawn_agent


class LLMAgentLoop:
    """Skill-bound LLM tool-calling loop over `ProviderRegistry` + `ContextAssembler`."""

    def __init__(
        self,
        *,
        providers: ProviderRegistry,
        skill: SkillDefinition,
        system_policy: str = "You are a reliable tool-using agent operating under strict contracts.",
        provider: ProviderName | str | None = None,
        model: str | None = None,
        assembler: ContextAssembler | None = None,
        goal_check: GoalCheckVerifier | None = None,
        max_turns: int = 8,
    ) -> None:
        self.providers = providers
        self.skill = skill
        self.system_policy = system_policy
        self.provider = provider
        self.model = model
        self.assembler = assembler or ContextAssembler()
        self.goal_check = goal_check
        self.max_turns = max_turns

    async def run(
        self,
        session: Session,
        task: str,
        *,
        events_provider: Callable[[], list[Event]] | None = None,
    ) -> ExecuteResult:
        """Execute up to `max_turns` against `session` using masked skill tools + goal check."""
        session.activate_skill(self.skill)
        if self.goal_check is not None:
            session.set_goal_check(self.goal_check.bind(session))

        for _ in range(self.max_turns):
            if session.status is not RunStatus.RUNNING:
                return await session.finalize(None)

            # Build tool schemas strictly from skill-masked visible tools
            tools_schema: list[dict[str, Any]] = [
                {
                    "name": spec.name,
                    "description": (spec.fn.__doc__ or "").strip(),
                    "parameters": spec.input_model.model_json_schema(),
                }
                for spec in session.visible_tools()
            ]
            trace_events: list[Event]
            if events_provider is not None:
                trace_events = events_provider()
            elif isinstance(session.sink, MemorySink):
                trace_events = list(session.sink.events)
            elif isinstance(session.sink, JsonlSink):
                trace_events = read_trace(session.sink.path, run_id=session.run_id)
            else:
                trace_events = []
            ctx = self.assembler.assemble(
                system_policy=self.system_policy,
                active_skill=self.skill.instructions,
                session_state=session.state.snapshot(),
                events=trace_events,
                budgets=session.budgets,
                user_goal=task,
            )
            resp = await self.providers.chat(
                list(ctx.messages),
                provider=self.provider,
                model=self.model,
                tools=tools_schema,
                max_tokens=min(1024, max(64, session.remaining_tokens or 64)),
            )
            session.record_model_turn(ModelTurn(text=resp.text, usage=resp.usage, latency_ms=0.0))

            if not resp.tool_calls:
                res = await session.finalize(resp.text)
                if isinstance(res, Ok):
                    return res
                if isinstance(res, Halt):
                    return res
                # Goal check / schema returned REPAIR -> continue loop so LLM can self-repair
                continue

            for tc in resp.tool_calls:
                exec_res = await session.execute(
                    {"tool": tc.name, "args": tc.arguments},
                    call_id=tc.id,
                )
                if isinstance(exec_res, Halt):
                    return exec_res

        return await session.finalize("")


__all__ = [
    "AgentDefinition",
    "AgentFrontmatter",
    "AgentRegistry",
    "ChildRunnerFn",
    "LLMAgentLoop",
    "SubAgentSpawner",
    "builtin_default_agents",
    "carve_child_budgets",
    "parse_agent_markdown",
]
