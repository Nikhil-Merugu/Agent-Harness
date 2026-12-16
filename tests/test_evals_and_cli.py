from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from evals.gate import check_gate
from evals.live import _load_openai_client, pass_at_k, run_live_suite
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


def test_live_mode_cassette_eval_and_confidence_intervals(tmp_path: Path) -> None:
    runner = CliRunner()
    live_suite = ROOT / "evals" / "live_suite.yaml"
    cassette_dir = ROOT / "evals" / "cassettes"

    cli_res = runner.invoke(
        app,
        [
            "eval",
            str(live_suite),
            "--mode",
            "live",
            "--cassette-dir",
            str(cassette_dir),
            "--trials",
            "3",
            "--min-pass-rate",
            "0.95",
            "--json",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    data = json.loads(cli_res.output)
    assert data["mode"] == "live"
    assert data["total_trials"] == 15
    assert data["pass_k"] == 3
    assert data["wrapped_task_success_rate"] == 1.0
    assert data["wrapped_pass_at_1"] == 1.0
    assert data["wrapped_pass_at_k"] == 1.0
    assert data["unwrapped_task_success_rate"] < data["wrapped_task_success_rate"]
    assert data["repair_triggered_trials"] == 9
    assert data["repair_recovered_trials"] == 9
    assert data["repair_recovery_rate"] == 1.0
    r_lo, r_hi = data["repair_recovery_ci_95"]
    assert 0.65 <= r_lo <= r_hi <= 1.0
    lo, hi = data["wrapped_ci_95"]
    assert 0.75 <= lo <= hi <= 1.0
    assert data["gate"]["passed"] is True

    # Rich table live mode CLI output succeeds cleanly with --pass-k.
    cli_table = runner.invoke(
        app,
        [
            "eval",
            str(live_suite),
            "--mode",
            "live",
            "--cassette-dir",
            str(cassette_dir),
            "--trials",
            "3",
            "--pass-k",
            "2",
        ],
    )
    assert cli_table.exit_code == 0, cli_table.output
    assert "Pass@2" in cli_table.output
    assert "Recovery" in cli_table.output
    assert "(9/9)" in cli_table.output

    # Test recording new cassettes with an injected live model client and replaying them offline
    class _FakeRecorder:
        def propose_turns(
            self,
            *,
            task: str,
            tool_schemas: list[dict[str, Any]],
            mode: str,
            seed_turns: list[dict[str, Any]],
        ) -> list[dict[str, Any]]:
            return [{"tool": "compute_tax", "args": {"amount": 50.0, "rate": 0.1}}]

    fix_dir = tmp_path / "live_fix"
    fix_dir.mkdir()
    (fix_dir / "case_1.yaml").write_text(
        """id: rec_case_1
category: live
task: compute tax safely
assert:
  must_execute: [compute_tax]
  expected_final_status: done
""",
        encoding="utf-8",
    )
    rec_cassettes = tmp_path / "rec_cassettes"
    rec_report = run_live_suite(
        fix_dir,
        cassette_dir=rec_cassettes,
        trials=2,
        record=True,
        model_factory=lambda _p, _m: _FakeRecorder(),
    )
    assert rec_report.recorded_fresh is True
    assert (rec_cassettes / "rec_case_1.json").is_file()
    assert rec_report.total_trials == 2
    assert rec_report.wrapped_rate == 1.0

    # Replay recorded cassette offline with record=False
    replay_report = run_live_suite(fix_dir, cassette_dir=rec_cassettes, trials=2, record=False)
    assert replay_report.recorded_fresh is False
    assert replay_report.wrapped_rate == 1.0

    # Missing live SDK extra raises clean installation instructions
    with pytest.raises(RuntimeError, match="agent-harness\\[eval-live\\]"):
        _load_openai_client()


def test_cli_bench_cache_dual_workloads() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["bench-cache", "--calls", "40", "--json"])
    assert res.exit_code == 0, res.output
    rows = json.loads(res.output)
    assert len(rows) == 2
    by_name = {r["workload"]: r for r in rows}
    assert by_name["high_repeat"]["hit_rate"] > 0.4
    assert by_name["low_repeat"]["hit_rate"] < by_name["high_repeat"]["hit_rate"]
    assert by_name["high_repeat"]["hit_p95_ms"] < 5.0


def test_v2_adversarial_suite_has_25_plus_cases_and_passes() -> None:
    v2_suite = ROOT / "evals" / "v2_suite.yaml"
    report = run_suite(v2_suite)
    assert report.total_cases >= 25
    assert report.wrapped_rate == 1.0
    assert report.unwrapped_rate == 0.0
    gate = check_gate(report, min_pass_rate=0.95)
    assert gate.passed, gate.reasons


def test_pass_at_k_and_interactive_repair_loop_recording(tmp_path: Path) -> None:
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 10, 3) == 1.0
    assert pass_at_k(5, 1, 1) == pytest.approx(0.2)
    assert pass_at_k(5, 1, 3) == pytest.approx(0.6)
    assert pass_at_k(0, 0, 3) == 0.0

    observed_feedback: list[dict[str, Any]] = []

    class _FakeInteractiveClient:
        def propose_turns(
            self,
            *,
            task: str,
            tool_schemas: list[dict[str, Any]],
            mode: str,
            seed_turns: list[dict[str, Any]],
        ) -> list[dict[str, Any]]:
            # Unwrapped runs fail on negative refund_amount.
            return [{"tool": "refund", "args": {"order_id": "ord_1", "refund_amount": -25}}]

        def run_wrapped_episode(
            self,
            *,
            task: str,
            tool_schemas: list[dict[str, Any]],
            execute_turn: Any,
            max_turns: int = 12,
        ) -> list[dict[str, Any]]:
            # Step 1: verify_user
            out1 = execute_turn({"tool": "verify_user", "args": {"user_id": "u_1"}})
            assert out1["status"] == "ok"
            # Step 2: invalid refund triggers ContractViolation.render() repair hint
            out2 = execute_turn(
                {"tool": "refund", "args": {"order_id": "ord_1", "refund_amount": -25}}
            )
            observed_feedback.append(out2)
            assert out2["status"] == "repair"
            assert out2["code"] == "PRECONDITION_FAILED"
            assert "refund_amount" in out2["rendered"]
            # Step 3: model repairs args using hint
            out3 = execute_turn(
                {"tool": "refund", "args": {"order_id": "ord_1", "refund_amount": 25}}
            )
            assert out3["status"] == "ok"
            return []

    fix_dir = tmp_path / "interactive_fix"
    fix_dir.mkdir()
    (fix_dir / "repair_case.yaml").write_text(
        """id: interactive_repair_01
category: live
task: Verify user and refund valid amount for ord_1.
initial_state:
  order_total: 120.0
assert:
  must_execute: [verify_user, refund]
  expected_reason_codes: [PRECONDITION_FAILED]
  expected_final_status: done
""",
        encoding="utf-8",
    )
    rec_cassettes = tmp_path / "interactive_cassettes"
    report = run_live_suite(
        fix_dir,
        cassette_dir=rec_cassettes,
        trials=2,
        pass_k=2,
        record=True,
        model_factory=lambda _p, _m: _FakeInteractiveClient(),
    )
    assert len(observed_feedback) == 2
    assert report.recorded_fresh is True
    assert report.wrapped_rate == 1.0
    assert report.wrapped_pass_at_1 == 1.0
    assert report.wrapped_pass_at_k == 1.0
    assert report.repair_triggered_trials == 2
    assert report.repair_recovered_trials == 2
    assert report.repair_recovery_rate == 1.0

    # Saved cassette preserves on_repair_turns and replays identically offline.
    saved = json.loads((rec_cassettes / "interactive_repair_01.json").read_text(encoding="utf-8"))
    assert "on_repair_turns" in saved["trials"][0]["wrapped_turns"][1]
    replayed = run_live_suite(fix_dir, cassette_dir=rec_cassettes, trials=2, pass_k=2, record=False)
    assert replayed.repair_triggered_trials == 2
    assert replayed.repair_recovered_trials == 2
    assert replayed.repair_recovery_rate == 1.0
