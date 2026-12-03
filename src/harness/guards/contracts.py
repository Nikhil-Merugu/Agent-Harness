"""Deterministic pre-flight and post-flight semantic contracts."""
from __future__ import annotations

import copy
from typing import Any

from pydantic import ValidationError

from harness.core.models import ContractViolation, ReasonCode, ToolCall, Verdict
from harness.guards.base import GuardContext
from harness.guards.schema import _format_validation_error
from harness.tools.registry import ToolSpec


class PreContractGuard:
    """Enforces declarative `requires=[...]` ordering and Python pre-flight predicates."""

    name: str = "contracts.pre"

    def evaluate(self, ctx: GuardContext) -> tuple[Verdict, ContractViolation | None]:
        for dep in ctx.spec.requires:
            if dep not in ctx.completed_tools:
                violation = ContractViolation(
                    code=ReasonCode.PRECONDITION_FAILED,
                    tool=ctx.call.tool,
                    message=f"Requires '{dep}' to succeed before calling '{ctx.call.tool}'",
                    hint=f"Call '{dep}' first.",
                )
                return Verdict.repair(violation.code, violation.message), violation

        state_copy = copy.deepcopy(ctx.state)
        for predicate in ctx.spec.pre:
            try:
                pre_violation = predicate(ctx.call, state_copy)
            except Exception as exc:  # noqa: BLE001 - user predicate boundary
                err_violation = ContractViolation(
                    code=ReasonCode.PRECONDITION_FAILED,
                    tool=ctx.call.tool,
                    message=f"Pre-contract raised {type(exc).__name__}: {exc}",
                )
                return Verdict.reject(err_violation.code, err_violation.message), err_violation
            if pre_violation is not None:
                return Verdict.repair(pre_violation.code, pre_violation.message), pre_violation

        return Verdict.allow(), None

    def check(self, ctx: GuardContext) -> Verdict:
        verdict, _ = self.evaluate(ctx)
        return verdict


class PostContractGuard:
    """Enforces optional output schema validation and Python post-flight predicates."""

    name: str = "contracts.post"

    def evaluate(
        self,
        call: ToolCall,
        spec: ToolSpec,
        output: Any,
        state: dict[str, Any],
    ) -> tuple[Verdict, ContractViolation | None]:
        if spec.output_model is not None:
            try:
                spec.output_model.model_validate(output)
            except ValidationError as exc:
                violation = ContractViolation(
                    code=ReasonCode.OUTPUT_SCHEMA_INVALID,
                    tool=call.tool,
                    message=f"Output schema invalid: {_format_validation_error(exc)}",
                    recoverable=False,
                )
                return Verdict.reject(violation.code, violation.message), violation

        state_copy = copy.deepcopy(state)
        for predicate in spec.post:
            try:
                post_violation = predicate(call, output, state_copy)
            except Exception as exc:  # noqa: BLE001 - user predicate boundary
                err_violation = ContractViolation(
                    code=ReasonCode.POSTCONDITION_FAILED,
                    tool=call.tool,
                    message=f"Post-contract raised {type(exc).__name__}: {exc}",
                )
                return Verdict.reject(err_violation.code, err_violation.message), err_violation
            if post_violation is not None:
                return Verdict.reject(post_violation.code, post_violation.message), post_violation

        return Verdict.allow(), None
