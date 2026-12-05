"""Layer 4 tests: MCP Proxy coverage boundary and skill/mode `tools/list` filtering."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio

from harness import (
    Budgets,
    ExecutionMode,
    Harness,
    MCPProxy,
    MCPProxyPolicy,
    SideEffect,
    SkillDefinition,
)


def test_mcp_proxy_boundary_unregistered_and_skill_mode_tools_list(tmp_path: Path) -> None:
    h = Harness(budgets=Budgets(max_steps=10), trace_dir=tmp_path)

    @h.tool(side_effect=SideEffect.READ, untrusted=False)
    def sql_read(sql: str) -> dict[str, Any]:
        return {"sql": sql, "rows": []}

    @h.tool(side_effect=SideEffect.WRITE)
    def sql_write(note: str) -> dict[str, str]:
        return {"note": note}

    @h.tool(side_effect=SideEffect.WRITE)
    def send_email(to: str) -> dict[str, str]:
        return {"to": to}

    skill = SkillDefinition.model_validate(
        {
            "name": "readonly-analyst",
            "description": "Allows sql tools only; excludes send_email.",
            "allowed_tools": ["sql_read", "sql_write"],
            "instructions": "Analyze safely.",
        }
    )

    async def _run() -> None:
        # 1. Skill filtering hides send_email from tools/list
        with h.session(task="skill mcp", mode=ExecutionMode.AUTONOMOUS, skill=skill) as sess_auto:
            proxy_auto = MCPProxy(session=sess_auto, policy=MCPProxyPolicy())
            listed_auto = [t["name"] for t in (await proxy_auto.handle_tools_list())["tools"]]
            assert set(listed_auto) == {"sql_read", "sql_write"}

            # Unregistered tool returns TOOL_NOT_FOUND
            res_missing = await proxy_auto.handle_tools_call("nonexistent_tool", {})
            assert res_missing["isError"] is True
            assert "TOOL_NOT_FOUND" in res_missing["content"][0]["text"]

            # Tool masked out by skill returns TOOL_NOT_ALLOWED
            res_masked = await proxy_auto.handle_tools_call("send_email", {"to": "x@y.com"})
            assert res_masked["isError"] is True
            assert "TOOL_NOT_ALLOWED" in res_masked["content"][0]["text"]

        # 2. PLAN mode further hides SideEffect.WRITE (`sql_write`) from tools/list
        with h.session(task="plan mcp", mode=ExecutionMode.PLAN, skill=skill) as sess_plan:
            proxy_plan = MCPProxy(session=sess_plan, policy=MCPProxyPolicy())
            listed_plan = [t["name"] for t in (await proxy_plan.handle_tools_list())["tools"]]
            assert listed_plan == ["sql_read"]

    anyio.run(_run)
