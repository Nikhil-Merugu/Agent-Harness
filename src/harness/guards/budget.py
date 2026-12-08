"""Pre-execution budget and per-tool rate-limit guard."""
from __future__ import annotations

from harness.core.models import ReasonCode, Verdict
from harness.guards.base import GuardContext


class BudgetGuard:
    """Checks hard run budgets and per-tool limits before each execution."""

    name: str = "budget"

    def check(self, ctx: GuardContext) -> Verdict:
        budgets = ctx.budgets
        if ctx.steps >= budgets.max_steps:
            return Verdict.reject(
                ReasonCode.BUDGET_STEPS,
                f"Step budget exhausted ({ctx.steps}/{budgets.max_steps})",
            )
        if ctx.tool_calls >= budgets.max_tool_calls:
            return Verdict.reject(
                ReasonCode.BUDGET_TOOL_CALLS,
                f"Tool call budget exhausted ({ctx.tool_calls}/{budgets.max_tool_calls})",
            )
        if ctx.total_tokens >= budgets.max_tokens:
            return Verdict.reject(
                ReasonCode.BUDGET_TOKENS,
                f"Token budget exhausted ({ctx.total_tokens}/{budgets.max_tokens})",
            )
        if ctx.elapsed_ms >= budgets.max_wall_time_ms:
            return Verdict.reject(
                ReasonCode.BUDGET_WALL_TIME,
                f"Wall-time budget exhausted ({int(ctx.elapsed_ms)}ms/{budgets.max_wall_time_ms}ms)",
            )
        if budgets.cost_budget_usd is not None and ctx.cost_usd >= budgets.cost_budget_usd:
            return Verdict.reject(
                ReasonCode.BUDGET_TOKENS,
                f"Cost budget exhausted (${ctx.cost_usd:.4f}/${budgets.cost_budget_usd:.4f})",
            )

        tool_name = ctx.call.tool
        caps = [
            cap
            for cap in (budgets.per_tool_max_calls.get(tool_name), ctx.spec.max_calls)
            if cap is not None
        ]
        if caps:
            effective_cap = min(caps)
            used = ctx.per_tool_calls.get(tool_name, 0)
            if used >= effective_cap:
                return Verdict.reject(
                    ReasonCode.RATE_LIMITED,
                    f"Tool '{tool_name}' reached call limit ({used}/{effective_cap})",
                )

        return Verdict.allow()
