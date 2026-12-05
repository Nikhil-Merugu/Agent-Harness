"""Layer 5 tests: SKILL.md masking, Sub-Agent budget carving/taint, and GoalCheckVerifier."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio
from pydantic import BaseModel, ConfigDict

from harness import (
    Budgets,
    ContractViolation,
    GoalCheckVerifier,
    Harness,
    LLMAgentLoop,
    ModelTurn,
    ProviderResponse,
    ProviderToolCall,
    ReasonCode,
    Session,
    SideEffect,
    SkillDefinition,
    SkillRegistry,
    SubAgentSpawner,
    ToolCall,
)


class _ReportOut(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    summary: str
    score: int


def test_skill_masking_subagent_budget_carving_taint_and_goal_check(tmp_path: Path) -> None:
    h = Harness(budgets=Budgets(max_steps=10, max_tool_calls=10), trace_dir=tmp_path)

    @h.tool(side_effect=SideEffect.READ, untrusted=False)
    def safe_lookup(q: str) -> dict[str, str]:
        return {"q": q}

    @h.tool(side_effect=SideEffect.WRITE)
    def danger_write(x: str) -> dict[str, str]:
        return {"x": x}

    skill = SkillDefinition.model_validate(
        {
            "name": "safe-reader",
            "description": "Masks out danger_write.",
            "allowed_tools": ["safe_lookup"],
            "instructions": "Only inspect.",
        }
    )
    reg = SkillRegistry([skill])

    seen_schemas: list[list[str]] = []

    class _FakeLLM:
        def __init__(self) -> None:
            self.turn = 0

        async def chat(
            self,
            messages: Any,
            *,
            provider: Any = None,
            model: Any = None,
            tools: Any = None,
            **kwargs: Any,
        ) -> ProviderResponse:
            seen_schemas.append(sorted(str(t["name"]) for t in (tools or [])))
            self.turn += 1
            if self.turn == 1:
                # Model tries invoking hidden tool outside allowed_tools
                return ProviderResponse(
                    provider="openai",
                    model="gpt-5",
                    text="",
                    tool_calls=[
                        ProviderToolCall(id="tc1", name="danger_write", arguments='{"x": "hack"}')
                    ],
                )
            return ProviderResponse(provider="openai", model="gpt-5", text='{"done": true}')

    async def _run() -> None:
        # 1. SKILL.md hides danger_write from LLM tool schema and blocks direct invocation
        with h.session(task="skill mask", skill=skill) as s_skill:
            blk = await s_skill.execute(ToolCall(call_id="d1", tool="danger_write", args={"x": "no"}))
            assert isinstance(blk, ContractViolation)
            assert blk.code is ReasonCode.TOOL_NOT_ALLOWED
            loop = LLMAgentLoop(providers=_FakeLLM(), skill=skill, max_turns=3)  # type: ignore[arg-type]
            await loop.run(s_skill, "test")
            assert seen_schemas[0] == ["safe_lookup"]

        # 2. spawn_agent carves <=40% parent budget, deducts usage, propagates taint, and checks goal
        async def _child_runner(child: Session, _task: str, _sk: SkillDefinition) -> dict[str, Any]:
            assert child.is_tainted is True
            assert child.budgets.max_steps <= 4  # 40% of 10 remaining steps
            await child.execute(ToolCall(call_id="c1", tool="safe_lookup", args={"q": "1"}))
            await child.execute(ToolCall(call_id="c2", tool="safe_lookup", args={"q": "2"}))
            return {"incomplete": True}  # missing required ReportOut fields -> REPAIR

        spawner = SubAgentSpawner(
            skill_registry=reg,
            runner=_child_runner,
            budget_fraction=0.4,
            trace_dir=tmp_path,
        )
        goal_check = GoalCheckVerifier(output_schema=_ReportOut)

        with h.session(task="parent run", tainted=True) as parent:
            parent.record_model_turn(ModelTurn(text="ok"))
            res = await spawner.spawn(
                parent=parent,
                role="child-analyst",
                task="produce report",
                skill_name="safe-reader",
                goal_check=goal_check,
            )
            assert res["is_tainted"] is True
            assert parent.steps == res["steps_used"] >= 2  # parent deducted child's actual steps_used
            # Incomplete Pydantic schema returns GoalCheck REPAIR violation rather than silently passing
            assert "violation" in res["output"]
            assert ReasonCode.SCHEMA_INVALID.value in res["output"]["violation"]

        # Re-registering spawn_agent with replace=True works without duplicate registration errors
        spawner.register_tool(h)
        spawner.register_tool(h, replace=True)

    anyio.run(_run)
