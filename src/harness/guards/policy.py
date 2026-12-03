"""Tool allow/deny and argument policy guard."""
from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import urlparse

from harness.core.models import ContractViolation, ReasonCode, ToolCall, Verdict
from harness.guards.base import GuardContext

ArgPolicyFn = Callable[[ToolCall, dict[str, Any]], ContractViolation | None]


def url_domain_allowlist(
    allowed_domains: Sequence[str],
    *,
    tool_names: Sequence[str] = (),
    arg_name: str = "url",
) -> ArgPolicyFn:
    """Block outbound HTTP(S) requests to hosts outside `allowed_domains`."""
    allowed = frozenset(d.lower().lstrip(".") for d in allowed_domains)
    scoped_tools = frozenset(tool_names)

    def _check(call: ToolCall, state: dict[str, Any]) -> ContractViolation | None:
        if scoped_tools and call.tool not in scoped_tools:
            return None
        raw_url = call.args.get(arg_name)
        if not isinstance(raw_url, str):
            return None
        parsed = urlparse(raw_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("http", "https") or not host:
            return ContractViolation(
                code=ReasonCode.ARG_POLICY_VIOLATION,
                tool=call.tool,
                message=f"Blocked non-HTTP(S) or invalid URL in '{arg_name}'",
                hint=f"Use an http(s) URL on: {', '.join(sorted(allowed))}.",
                recoverable=False,
            )
        if host not in allowed and not any(host.endswith(f".{dom}") for dom in allowed):
            return ContractViolation(
                code=ReasonCode.ARG_POLICY_VIOLATION,
                tool=call.tool,
                message=f"Outbound host '{host}' is not in allowed domains",
                hint=f"Allowed domains: {', '.join(sorted(allowed))}.",
                recoverable=False,
            )
        return None

    return _check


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
