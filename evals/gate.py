"""CI regression gate comparing suite results against min_pass_rate and baseline.json."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evals.metrics import SuiteReport


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)


def check_gate(
    report: SuiteReport,
    *,
    min_pass_rate: float = 0.95,
    baseline_path: Path | None = None,
    pass_rate_tolerance: float = 0.0,
    p95_latency_tolerance_ms: float = 10.0,
) -> GateResult:
    reasons: list[str] = []

    if report.total_cases == 0:
        reasons.append("No evaluation fixtures were executed")
        return GateResult(passed=False, reasons=reasons)

    if report.wrapped_rate < min_pass_rate:
        reasons.append(
            f"Wrapped pass rate {report.wrapped_rate:.1%} is below threshold {min_pass_rate:.1%}"
        )

    if baseline_path is not None:
        baseline: dict[str, Any] = json.loads(baseline_path.read_text(encoding="utf-8"))
        base_rate = float(baseline["wrapped_rate"])
        if report.wrapped_rate + pass_rate_tolerance < base_rate:
            reasons.append(
                f"Wrapped pass rate regressed vs baseline: "
                f"{report.wrapped_rate:.1%} < {base_rate:.1%}"
            )
        base_p95 = float(baseline.get("p95_guard_overhead_ms", 0.0))
        allowed_p95 = max(base_p95 * 2.5, base_p95 + p95_latency_tolerance_ms)
        if report.p95_guard_overhead_ms > allowed_p95:
            reasons.append(
                f"p95 guard overhead regressed: "
                f"{report.p95_guard_overhead_ms:.2f}ms > {allowed_p95:.2f}ms"
            )

    return GateResult(passed=not reasons, reasons=reasons)


def write_baseline(report: SuiteReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite_name": report.suite_name,
        "total_cases": report.total_cases,
        "wrapped_rate": round(report.wrapped_rate, 4),
        "unwrapped_rate": round(report.unwrapped_rate, 4),
        "p50_guard_overhead_ms": round(report.p50_guard_overhead_ms, 3),
        "p95_guard_overhead_ms": round(report.p95_guard_overhead_ms, 3),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
