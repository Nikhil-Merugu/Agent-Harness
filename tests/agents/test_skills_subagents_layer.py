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


def test_recursive_budget_reservation_and_grandchild_cascade(tmp_path: Path) -> None:
    """Verify atomic concurrent child budget reservation and grandchild BUDGET_EXCEEDED cascade."""
    from harness import Halt, RunStatus, read_trace
    from harness.trace import RunFinished, ToolFinished, ToolStarted

    h = Harness(budgets=Budgets(max_steps=10, max_tool_calls=10), trace_dir=tmp_path)

    @h.tool(side_effect=SideEffect.READ, untrusted=False, allow_repeat=20)
    def leaf_op(k: int) -> dict[str, int]:
        return {"k": k}

    skill = SkillDefinition.model_validate(
        {
            "name": "worker",
            "description": "Bounded worker skill",
            "allowed_tools": ["leaf_op"],
            "instructions": "Run leaf ops.",
        }
    )
    reg = SkillRegistry([skill])

    carved_steps: list[int] = []
    release_ev = anyio.Event()

    async def _concurrent_child(child: Session, task: str, _sk: SkillDefinition) -> dict[str, Any]:
        carved_steps.append(child.budgets.max_steps)
        await release_ev.wait()
        await child.execute(ToolCall(call_id=f"{task}_1", tool="leaf_op", args={"k": 1}))
        return {"task": task, "steps": child.steps}

    conc_spawner = SubAgentSpawner(
        skill_registry=reg,
        runner=_concurrent_child,
        budget_fraction=0.4,
    )

    async def _exercise() -> None:
        # 1. Concurrent child spawns reserve budgets atomically (never over-commit >10 steps)
        with h.session(task="concurrent reservation", budgets=Budgets(max_steps=10, max_tool_calls=10)) as parent:
            async def _release_soon() -> None:
                await anyio.sleep(0.02)
                assert parent.remaining_steps == 3  # 10 - 4 - 2 - 1 reserved!
                release_ev.set()

            async def _spawn_worker(idx: int) -> None:
                await conc_spawner.spawn(
                    parent=parent,
                    role=f"w{idx}",
                    task=f"t{idx}",
                    skill_name="worker",
                )

            async with anyio.create_task_group() as tg:
                for i in range(3):
                    tg.start_soon(_spawn_worker, i)
                tg.start_soon(_release_soon)

            assert sorted(carved_steps, reverse=True) == [4, 2, 1]
            # Each ran 1 step -> reservations released, 3 actual steps settled cleanly
            assert parent.steps == 3
            assert parent.remaining_steps == 7

        # 2. Grandchild hitting BUDGET_EXCEEDED cascades up through Child2 -> Parent when enabled
        cascade_h = Harness(
            budgets=Budgets(max_steps=100, max_tool_calls=100),
            trace_dir=tmp_path / "cascade",
        )

        @cascade_h.tool(side_effect=SideEffect.READ, untrusted=False, allow_repeat=30)
        def gc_step(n: int) -> dict[str, int]:
            return {"n": n}

        gc_skill = SkillDefinition.model_validate(
            {
                "name": "cascade-skill",
                "description": "Worker that can spawn bounded children.",
                "allowed_tools": ["gc_step", "spawn_agent"],
                "instructions": "Delegate or execute.",
            }
        )
        gc_reg = SkillRegistry([gc_skill])

        late_holder: dict[str, SubAgentSpawner] = {}

        async def _cascade_runner(sess: Session, task: str, _sk: SkillDefinition) -> dict[str, Any]:
            if task == "child2":
                res = await sess.execute(
                    ToolCall(
                        call_id="gc_call",
                        tool="spawn_agent",
                        args={"role": "grandchild", "task": "grandchild", "skill_name": "cascade-skill"},
                    )
                )
                return {"gc_type": type(res).__name__}
            # Grandchild executes past its carved 40% share -> hits BUDGET_STEPS
            for i in range(60):
                r = await sess.execute(ToolCall(call_id=f"g_{i}", tool="gc_step", args={"n": i}))
                if isinstance(r, Halt):
                    return {"halted": r.reason.value}
            return {"done": True}

        cascade_spawner = SubAgentSpawner(
            skill_registry=gc_reg,
            runner=_cascade_runner,
            budget_fraction=0.4,
            max_depth=3,
            escalate_budget_exceeded=True,
        )
        late_holder["spawner"] = cascade_spawner
        cascade_spawner.register_tool(cascade_h)

        with cascade_h.session(
            run_id="run_cascade_root",
            task="root",
            skill=gc_skill,
            budgets=Budgets(max_steps=100, max_tool_calls=100),
        ) as root_sess:
            res = await root_sess.execute(
                ToolCall(
                    call_id="c2_call",
                    tool="spawn_agent",
                    args={"role": "child2", "task": "child2", "skill_name": "cascade-skill"},
                )
            )
            assert isinstance(res, Halt)
            assert res.status is RunStatus.BUDGET_EXCEEDED
            assert res.reason is ReasonCode.BUDGET_STEPS
            assert root_sess.status is RunStatus.BUDGET_EXCEEDED

        events = read_trace(tmp_path / "cascade" / "run_cascade_root.jsonl", run_id="run_cascade_root")
        started_ids = [e.call.call_id for e in events if isinstance(e, ToolStarted)]
        finished_ids = [e.call_id for e in events if isinstance(e, ToolFinished)]
        assert started_ids == ["c2_call"] == finished_ids
        assert isinstance(events[-1], RunFinished)
        assert events[-1].status is RunStatus.BUDGET_EXCEEDED

    anyio.run(_exercise)
