"""Parse and Pydantic schema guards: malformed args never reach the tool."""
from __future__ import annotations

import uuid
from typing import Any

from pydantic import ValidationError

from harness.core.hashing import strict_json_loads
from harness.core.models import ContractViolation, ReasonCode, ToolCall, Verdict
from harness.guards.base import GuardContext
from harness.tools.registry import ToolSpec


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors()[:3]:
        loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
        parts.append(f"{loc}: {err.get('msg', 'invalid')}")
    return "; ".join(parts)


def parse_tool_call(
    raw: ToolCall | str | dict[str, Any],
    *,
    default_call_id: str | None = None,
) -> ToolCall | ContractViolation:
    """Parse an untrusted tool proposal into a ToolCall or a ContractViolation."""
    if isinstance(raw, ToolCall):
        return raw

    generated_id = default_call_id or f"call_{uuid.uuid4().hex[:12]}"

    if isinstance(raw, str):
        try:
            parsed = strict_json_loads(raw)
        except (ValueError, TypeError) as exc:
            return ContractViolation(
                code=ReasonCode.UNPARSEABLE_OUTPUT,
                tool="<unknown>",
                message=f"Malformed tool call JSON: {exc}",
                hint="Emit a single JSON object with 'tool' and 'args'.",
                recoverable=True,
            )
        if not isinstance(parsed, dict):
            return ContractViolation(
                code=ReasonCode.UNPARSEABLE_OUTPUT,
                tool="<unknown>",
                message=f"Tool call JSON must be an object, got {type(parsed).__name__}",
                hint="Emit a JSON object with 'tool' and 'args'.",
                recoverable=True,
            )
        payload: dict[str, Any] = parsed
    elif isinstance(raw, dict):
        payload = raw
    else:
        return ContractViolation(
            code=ReasonCode.UNPARSEABLE_OUTPUT,
            tool="<unknown>",
            message=f"Unsupported tool call payload type {type(raw).__name__}",
            hint="Provide a ToolCall, JSON string, or dict.",
            recoverable=True,
        )

    raw_tool = payload.get("tool")
    if not isinstance(raw_tool, str) or not raw_tool.strip():
        return ContractViolation(
            code=ReasonCode.UNPARSEABLE_OUTPUT,
            tool="<unknown>",
            message="Tool call missing non-empty string field 'tool'",
            hint="Include 'tool' and 'args' in the tool call.",
            recoverable=True,
        )

    raw_args = payload.get("args")
    if isinstance(raw_args, str):
        try:
            raw_args = strict_json_loads(raw_args)
        except (ValueError, TypeError) as exc:
            return ContractViolation(
                code=ReasonCode.UNPARSEABLE_OUTPUT,
                tool=raw_tool.strip(),
                message=f"Malformed tool args JSON: {exc}",
                hint="Pass valid JSON for 'args'.",
                recoverable=True,
            )

    if not isinstance(raw_args, dict):
        return ContractViolation(
            code=ReasonCode.SCHEMA_INVALID,
            tool=raw_tool.strip(),
            message="Field 'args' must be a JSON object",
            hint="Pass tool arguments as a JSON object under 'args'.",
            recoverable=True,
        )

    raw_call_id = payload.get("call_id", generated_id)
    try:
        return ToolCall(call_id=raw_call_id, tool=raw_tool, args=raw_args)
    except ValidationError as exc:
        return ContractViolation(
            code=ReasonCode.SCHEMA_INVALID,
            tool=raw_tool.strip() or "<unknown>",
            message=_format_validation_error(exc),
            hint="Fix the tool call fields and retry.",
            recoverable=True,
        )


def validate_tool_args(spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
    """Validate and materialize tool kwargs using the tool's Pydantic input_model."""
    model = spec.input_model.model_validate(args)
    data = model.model_dump()
    if model.model_extra:
        data.update(model.model_extra)
    return data


class SchemaGuard:
    name: str = "schema"

    def check(self, ctx: GuardContext) -> Verdict:
        try:
            ctx.spec.input_model.model_validate(ctx.call.args)
        except ValidationError as exc:
            return Verdict.repair(
                ReasonCode.SCHEMA_INVALID,
                _format_validation_error(exc),
            )
        return Verdict.allow()
