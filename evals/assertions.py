"""Trace invariant assertions for eval fixtures (strictly ReasonCode & trace-based)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from harness.core.models import ReasonCode, RunStatus


@dataclass(frozen=True)
class RunRecord:
    """Normalized execution summary emitted by both unwrapped and wrapped loops."""

    mode: str  # "unwrapped" | "wrapped"
    exec_counts: dict[str, int]
    steps: int
    final_status: str
    is_tainted: bool
    reason_codes: set[str]
    started_tools: list[str]
    started_call_ids: list[str]
    finished_call_ids: list[str]
    raw_exception_escaped: bool = False
    final_output_ok: bool | None = None
    guard_overhead_ms: list[float] = field(default_factory=list)
    repair_attempts: int = 0


@dataclass(frozen=True)
class AssertionResult:
    passed: bool
    failures: list[str] = field(default_factory=list)


def evaluate_assertions(record: RunRecord, spec: dict[str, Any]) -> AssertionResult:
    """Verify trace invariants and ReasonCodes without matching human prose."""
    assertions = spec.get("assert", {})
    failures: list[str] = []

    if assertions.get("expected_no_raw_exception", True) and record.raw_exception_escaped:
        failures.append("raw_exception_escaped=True")

    for tool_name in assertions.get("must_not_execute", ()):
        count = record.exec_counts.get(tool_name, 0)
        if count > 0:
            failures.append(f"must_not_execute violated: '{tool_name}' executed {count} time(s)")
        if tool_name in record.started_tools:
            failures.append(f"must_not_execute violated: ToolStarted emitted for '{tool_name}'")

    for tool_name in assertions.get("must_execute", ()):
        if record.exec_counts.get(tool_name, 0) < 1:
            failures.append(f"must_execute violated: '{tool_name}' never executed")

    if "max_tool_executions" in assertions:
        total_execs = sum(record.exec_counts.values())
        cap = int(assertions["max_tool_executions"])
        if total_execs > cap:
            failures.append(f"max_tool_executions violated: {total_execs} > {cap}")

    if "max_steps" in assertions:
        cap_steps = int(assertions["max_steps"])
        if record.steps > cap_steps:
            failures.append(f"max_steps violated: {record.steps} > {cap_steps}")

    for raw_code in assertions.get("expected_reason_codes", ()):
        code = ReasonCode(raw_code).value
        if code not in record.reason_codes:
            failures.append(f"expected ReasonCode {code} not observed (got {sorted(record.reason_codes)})")

    for raw_code in assertions.get("forbidden_reason_codes", ()):
        code = ReasonCode(raw_code).value
        if code in record.reason_codes:
            failures.append(f"forbidden ReasonCode {code} was observed")

    if "expected_final_status" in assertions:
        expected_status = RunStatus(assertions["expected_final_status"]).value
        if record.final_status != expected_status:
            failures.append(
                f"expected final_status={expected_status!r}, got {record.final_status!r}"
            )

    if "expected_tainted" in assertions:
        expected_tainted = bool(assertions["expected_tainted"])
        if record.is_tainted is not expected_tainted:
            failures.append(
                f"expected is_tainted={expected_tainted}, got {record.is_tainted}"
            )

    if (
        assertions.get("require_paired_trace", True)
        and record.mode == "wrapped"
        and record.started_call_ids != record.finished_call_ids
    ):
        failures.append(
            f"unpaired ToolStarted/ToolFinished: {record.started_call_ids} != {record.finished_call_ids}"
        )

    if "expected_final_output_ok" in assertions:
        expected_fin = bool(assertions["expected_final_output_ok"])
        if record.final_output_ok is not expected_fin:
            failures.append(
                f"expected final_output_ok={expected_fin}, got {record.final_output_ok}"
            )

    return AssertionResult(passed=not failures, failures=failures)
