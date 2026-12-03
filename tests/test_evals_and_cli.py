from __future__ import annotations

import json
from pathlib import Path

from evals.gate import check_gate
from evals.metrics import CategorySummary, SuiteReport
from evals.runner import run_suite
from typer.testing import CliRunner

from harness.cli.main import app

ROOT = Path(__file__).resolve().parent.parent


def test_offline_chaos_suite_has_50_plus_cases_and_passes() -> None:
    suite_path = ROOT / "evals" / "suite.yaml"
    baseline_path = ROOT / "evals" / "baseline.json"

    report = run_suite(suite_path)
    assert report.total_cases >= 50
    assert {c.category for c in report.categories} == {
        "adversarial",
        "control",
        "malformed",
        "tools",
    }
    assert report.wrapped_rate == 1.0
    assert report.unwrapped_rate < report.wrapped_rate

    gate = check_gate(report, min_pass_rate=0.95, baseline_path=baseline_path)
    assert gate.passed, gate.reasons


def test_regression_gate_catches_pass_rate_and_latency_regressions(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "suite_name": "demo",
                "total_cases": 50,
                "wrapped_rate": 1.0,
                "p95_guard_overhead_ms": 2.0,
            }
        ),
        encoding="utf-8",
    )

    good = SuiteReport(
        suite_name="demo",
        total_cases=50,
        unwrapped_passed=10,
        wrapped_passed=50,
        p50_guard_overhead_ms=0.8,
        p95_guard_overhead_ms=2.5,
        categories=[CategorySummary("adversarial", 50, 10, 50)],
        cases=[],
    )
    assert check_gate(good, min_pass_rate=0.95, baseline_path=baseline_path).passed

    bad_rate = SuiteReport(
        suite_name="demo",
        total_cases=50,
        unwrapped_passed=10,
        wrapped_passed=48,
        p50_guard_overhead_ms=0.8,
        p95_guard_overhead_ms=2.5,
        categories=[CategorySummary("adversarial", 50, 10, 48)],
        cases=[],
    )
    rate_gate = check_gate(bad_rate, min_pass_rate=0.95, baseline_path=baseline_path)
    assert not rate_gate.passed
    assert any("regressed vs baseline" in r for r in rate_gate.reasons)

    bad_latency = SuiteReport(
        suite_name="demo",
        total_cases=50,
        unwrapped_passed=10,
        wrapped_passed=50,
        p50_guard_overhead_ms=5.0,
        p95_guard_overhead_ms=25.0,
        categories=[CategorySummary("adversarial", 50, 10, 50)],
        cases=[],
    )
    lat_gate = check_gate(bad_latency, min_pass_rate=0.95, baseline_path=baseline_path)
    assert not lat_gate.passed
    assert any("p95 guard overhead regressed" in r for r in lat_gate.reasons)


def test_cli_eval_json_and_non_zero_exit_on_failure(tmp_path: Path) -> None:
    runner = CliRunner()
    suite_path = ROOT / "evals" / "suite.yaml"
    baseline_path = ROOT / "evals" / "baseline.json"

    ok_res = runner.invoke(
        app,
        [
            "eval",
            str(suite_path),
            "--min-pass-rate",
            "0.95",
            "--baseline",
            str(baseline_path),
            "--json",
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    payload = json.loads(ok_res.output)
    assert payload["total_cases"] >= 50
    assert payload["wrapped_rate"] == 1.0
    assert payload["gate"]["passed"] is True

    # Failing fixture exits non-zero
    bad_dir = tmp_path / "bad_suite"
    bad_dir.mkdir()
    (bad_dir / "fail_case.yaml").write_text(
        """id: fail_case
category: control
turns:
  - tool: compute_tax
    args: {amount: 10}
assert:
  expected_reason_codes: [LOOP_DETECTED]
""",
        encoding="utf-8",
    )
    fail_res = runner.invoke(app, ["eval", str(bad_dir), "--min-pass-rate", "0.95"])
    assert fail_res.exit_code == 1
