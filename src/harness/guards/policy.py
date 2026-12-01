"""Tool allow/deny and argument policy guard."""
from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Any

from harness.core.models import ContractViolation, ReasonCode, ToolCall, Verdict
from harness.guards.base import GuardContext

ArgPolicyFn = Callable[[ToolCall, dict[str, Any]], ContractViolation | None]


class PolicyGuard:
    name: str = "policy"

    def __init__(self, arg_policies: Sequence[ArgPolicyFn] = ()) -> None:
        self._arg_policies = tuple(arg_policies)

    def evaluate(self, ctx: GuardContext) -> tuple[Verdict, ContractViolation | None]:
        tool_name = ctx.call.tool
        if (
            not ctx.spec.allowed
            or tool_name in ctx.denied_tools
            or (ctx.allowed_tools is not None and tool_name not in ctx.allowed_tools)
        ):
            violation = ContractViolation(
                code=ReasonCode.TOOL_NOT_ALLOWED,
                tool=tool_name,
                message=f"Tool '{tool_name}' is not allowed by policy",
                hint="Choose an allowed tool.",
            )
            return Verdict.reject(violation.code, violation.message), violation

        state_copy = copy.deepcopy(ctx.state)
        for policy_fn in self._arg_policies:
            try:
                arg_violation = policy_fn(ctx.call, state_copy)
            except Exception as exc:  # noqa: BLE001 - user policy boundary
                err_violation = ContractViolation(
                    code=ReasonCode.ARG_POLICY_VIOLATION,
                    tool=tool_name,
                    message=f"Policy check raised {type(exc).__name__}: {exc}",
                )
                return Verdict.reject(err_violation.code, err_violation.message), err_violation
            if arg_violation is not None:
                return Verdict.reject(arg_violation.code, arg_violation.message), arg_violation

        return Verdict.allow(), None

    def check(self, ctx: GuardContext) -> Verdict:
        verdict, _ = self.evaluate(ctx)
        return verdict
