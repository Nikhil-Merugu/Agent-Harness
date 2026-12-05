from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from harness import (
    AgentRegistry,
    AgentSpawned,
    Budgets,
    ContractViolation,
    CredentialVault,
    Harness,
    LLMAgentLoop,
    MemorySink,
    MemoryType,
    ModelTurn,
    Ok,
    ProviderRegistry,
    ReasonCode,
    RunStatus,
    SideEffect,
    SkillRegistry,
    SubAgentSpawner,
    ToolCall,
    Usage,
    build_goal_check,
    parse_agent_markdown,
    parse_skill_markdown,
    read_trace,
)
from harness.trace.events import RunStarted


def test_skill_md_parser_dynamic_masking_and_agent_skill_binding(tmp_path: Path) -> None:
    skill_dir = tmp_path / "skills" / "sql-analyst"
    skill_dir.mkdir(parents=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        """---
name: sql-analyst
description: Read-only database exploration skill
allowed_tools:
  - inspect_schema
  - query_sql
memory_scopes:
  - domain_fact
budget_override:
  max_steps: 8
  max_tool_calls: 6
taint_policy: strict
---
Always inspect the schema before running SELECT queries.
""",
        encoding="utf-8",
    )

    skills = SkillRegistry.from_directory(tmp_path / "skills")
    loaded = skills.require("sql-analyst")
    assert loaded.allowed_tools == ("inspect_schema", "query_sql")
    assert loaded.memory_scopes == (MemoryType.DOMAIN_FACT,)
    assert loaded.permits_memory_type(MemoryType.DOMAIN_FACT) is True
    assert loaded.permits_memory_type(MemoryType.USER_PREFERENCE) is False
    assert "Always inspect the schema" in loaded.instructions

    # Built-in agents validate cleanly against built-in skills; missing skill fails fast
    default_skills = SkillRegistry.with_defaults()
    default_agents = AgentRegistry.with_defaults()
    default_agents.validate_skills(default_skills)

    bad_agent = parse_agent_markdown(
        """---
name: rogue-agent
role: Rogue
description: Missing skill binding
skill_name: nonexistent-skill
---
Do things.
"""
    )
    default_agents.register(bad_agent)
    with pytest.raises(ValueError, match="nonexistent-skill"):
        default_agents.validate_skills(default_skills)

    # Dynamic ToolRegistry masking on Session
    h = Harness()

    @h.tool(side_effect=SideEffect.READ, untrusted=False)
    def inspect_schema() -> list[str]:
        return ["orders"]

    @h.tool(side_effect=SideEffect.READ, untrusted=True)
    def query_sql(sql: str) -> dict[str, Any]:
        return {"sql": sql}

    @h.tool(side_effect=SideEffect.WRITE)
    def drop_everything() -> str:
        return "dropped"

    with h.session(skill=loaded) as session:
        assert [s.name for s in session.visible_tools()] == ["inspect_schema", "query_sql"]
        blocked = session.execute_sync(
            ToolCall(call_id="c1", tool="drop_everything", args={})
        )
        assert isinstance(blocked, ContractViolation)
        assert blocked.code is ReasonCode.TOOL_NOT_ALLOWED

        # Activating a narrower skill cannot widen already-masked tools
        wider = parse_skill_markdown(
            """---
name: wider
description: Attempt widen
allowed_tools: [inspect_schema, drop_everything]
---
"""
        )
        assert session.activate_skill(wider) == ["inspect_schema"]


@pytest.mark.anyio
async def test_exit_gate_subagent_budget_carving_recursive_depth_and_taint_inheritance(
    tmp_path: Path,
) -> None:
    """Exit Gate (M13): child <= 40% remaining parent budget, actual usage deducted, taint inherited."""
    skills = SkillRegistry.with_defaults()
    h = Harness(budgets=Budgets(max_steps=12, max_tool_calls=10, max_tokens=1000))
    sink = MemorySink()

    @h.tool(side_effect=SideEffect.READ)
    def fetch_external(url: str) -> str:
        return f"External content from {url}"

    @h.tool(side_effect=SideEffect.WRITE)
    def send_email(to: str, body: str) -> dict[str, Any]:
        return {"sent": True, "to": to}

    @h.tool(side_effect=SideEffect.READ, untrusted=False, allow_repeat=5)
    def inspect_schema() -> dict[str, Any]:
        return {"tables": ["orders"]}

    @h.tool(side_effect=SideEffect.READ, untrusted=False, allow_repeat=5)
    def query_sql(sql: str) -> dict[str, Any]:
        return {"rows": [1, 2]}

    child_observed: dict[str, Any] = {}

    async def child_runner(child: Any, task: str, skill: Any) -> dict[str, Any]:
        child_observed["parent_run_id"] = child.parent_run_id
        child_observed["is_tainted"] = child.is_tainted
        child_observed["budgets"] = child.budgets
        child_observed["visible_tools"] = [s.name for s in child.visible_tools()]

        # Child inherited parent taint; attempting send_email is outside skill OR tainted-blocked
        child.record_model_turn(
            ModelTurn(text="plan", usage=Usage(input_tokens=50, output_tokens=50), latency_ms=0.0)
        )
        r1 = await child.execute(ToolCall(call_id="ch_1", tool="inspect_schema", args={}))
        assert isinstance(r1, Ok)

        # Trying to exceed child's carved step cap (40% of 8 remaining = 3 steps -> hits BUDGET_STEPS)
        r2 = await child.execute(ToolCall(call_id="ch_2", tool="query_sql", args={"sql": "SELECT 1"}))
        assert isinstance(r2, Ok)
        r3 = await child.execute(ToolCall(call_id="ch_3", tool="query_sql", args={"sql": "SELECT 2"}))
        assert isinstance(r3, Ok)
        r4 = await child.execute(ToolCall(call_id="ch_4", tool="query_sql", args={"sql": "SELECT 3"}))
        return {"status_r4": type(r4).__name__, "reason": getattr(r4, "reason", None)}

    child_traces = tmp_path / "child_traces"
    spawner = SubAgentSpawner(
        skill_registry=skills,
        runner=child_runner,
        budget_fraction=0.4,
        max_depth=2,
        trace_dir=child_traces,
    )
    spawner.register_tool(h)

    parent_skill = parse_skill_markdown(
        """---
name: parent-coord
description: Coordinator with read + spawn
allowed_tools: [fetch_external, spawn_agent, inspect_schema, query_sql]
---
Coordinate safely.
"""
    )

    with h.session(
        run_id="run_parent",
        budgets=Budgets(max_steps=12, max_tool_calls=10, max_tokens=1000),
        skill=parent_skill,
        sink=sink,
    ) as parent:
        # Step 1: parent taints itself with an untrusted READ
        taint_res = await parent.execute(
            ToolCall(call_id="p_1", tool="fetch_external", args={"url": "https://untrusted.test"})
        )
        assert isinstance(taint_res, Ok) and parent.is_tainted

        # Unknown skill rejected pre-flight
        bad_skill = await parent.execute(
            ToolCall(
                call_id="p_bad",
                tool="spawn_agent",
                args={"role": "hacker", "task": "x", "skill_name": "missing-skill"},
            )
        )
        assert isinstance(bad_skill, ContractViolation)
        assert bad_skill.code is ReasonCode.PRECONDITION_FAILED

        # Step 2: spawn bounded child (`sql-analyst`)
        spawn_res = await parent.execute(
            ToolCall(
                call_id="p_2",
                tool="spawn_agent",
                args={"role": "SQL Analyst", "task": "Count orders", "skill_name": "sql-analyst"},
            )
        )
        assert isinstance(spawn_res, Ok)

        # Child carved <= 40% of remaining 9 steps (= 3 steps) & <= 40% of 1000 tokens (= 400)
        assert child_observed["parent_run_id"] == "run_parent"
        assert child_observed["is_tainted"] is True
        assert child_observed["budgets"].max_steps == 3
        assert child_observed["budgets"].max_tokens == 400
        assert child_observed["visible_tools"] == ["inspect_schema", "query_sql"]
        assert spawn_res.value["output"]["status_r4"] == "Halt"
        assert spawn_res.value["output"]["reason"] == ReasonCode.BUDGET_STEPS

        # Parent deducted actual child usage (3 steps parent + 3 steps child = 6; 100 tokens)
        assert parent.steps <= parent.budgets.max_steps
        assert parent.steps == 6
        assert parent.total_tokens == 100

    # Verify trace linkage (`AgentSpawned` in parent + `parent_run_id` in child JSONL trace)
    assert any(
        isinstance(ev, AgentSpawned)
        and ev.parent_run_id == "run_parent"
        and ev.skill_name == "sql-analyst"
        for ev in sink.events
    )
    child_files = list(child_traces.glob("*.jsonl"))
    assert len(child_files) == 1
    child_events = read_trace(child_files[0])
    assert isinstance(child_events[0], RunStarted)
    assert child_events[0].parent_run_id == "run_parent"


class _GoalOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    summary: str
    verified: bool


class _MockLLMHttp:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.turn = 0

    async def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        self.calls.append(payload)
        self.turn += 1
        if self.turn == 1:
            # Turn 1 attempts to finalize early WITHOUT calling inspect_schema first!
            return {
                "model": payload["model"],
                "choices": [{"message": {"content": json.dumps({"summary": "early", "verified": False})}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        if self.turn == 2:
            # Receives REPAIR hint from GoalCheckVerifier -> runs required tool!
            return {
                "model": payload["model"],
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {"id": "tc_1", "function": {"name": "inspect_schema", "arguments": {}}}
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": json.dumps({"summary": "done", "verified": True})}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }


@pytest.mark.anyio
async def test_llm_agent_loop_sees_masked_skill_tools_and_goal_check_repairs() -> None:
    skills = SkillRegistry.with_defaults()
    sql_skill = skills.require("sql-analyst")
    h = Harness()

    @h.tool(side_effect=SideEffect.READ, untrusted=False)
    def inspect_schema() -> dict[str, Any]:
        return {"tables": ["customers"]}

    @h.tool(side_effect=SideEffect.READ, untrusted=False)
    def query_sql(sql: str) -> dict[str, Any]:
        return {"rows": []}

    @h.tool(side_effect=SideEffect.WRITE)
    def secret_admin_wipe() -> str:
        return "wiped"

    http = _MockLLMHttp()
    providers = ProviderRegistry(CredentialVault(), http_client=http)
    verifier = build_goal_check(
        required_tools=("inspect_schema",),
        post_condition=lambda out, _st: (
            None if isinstance(out, dict) and out.get("verified") else "verified must be true"
        ),
    )
    loop = LLMAgentLoop(
        providers=providers,
        skill=sql_skill,
        provider="ollama",
        goal_check=verifier,
        max_turns=5,
    )

    with h.session(
        task="Inspect DB",
        budgets=Budgets(max_steps=10, max_repairs=3),
        output_schema=_GoalOutput,
    ) as session:
        res = await loop.run(session, "Inspect DB schema")
        assert isinstance(res, Ok)
        assert res.value == {"summary": "done", "verified": True}
        assert session.status is RunStatus.DONE

    # Every LLM request saw ONLY masked `allowed_tools`, never `secret_admin_wipe`
    for req in http.calls:
        tool_names = [t["function"]["name"] for t in req["tools"]]
        assert tool_names == ["inspect_schema", "query_sql"]
        assert "secret_admin_wipe" not in tool_names
