"""Typer CLI entry point for `harness`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from evals.gate import check_gate, write_baseline
from evals.metrics import SuiteReport
from evals.runner import run_suite
from rich.console import Console
from rich.table import Table

from harness.trace.replay import ReplayResult, TraceReplayEngine
from harness.trace.writer import read_trace

app = typer.Typer(
    name="harness",
    help="Deterministic agent execution runtime and evaluation CLI.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def _root() -> None:
    """Deterministic execution runtime and adversarial evaluation CLI."""


def _render_report(report: SuiteReport, *, min_pass_rate: float, passed: bool, reasons: list[str]) -> None:
    table = Table(title=f"agent-harness eval: {report.suite_name}")
    table.add_column(f"Category ({report.total_cases} cases)", style="cyan")
    table.add_column("Unwrapped", justify="right")
    table.add_column("Harness", justify="right", style="bold green")
    table.add_column("Delta", justify="right")

    for cat in report.categories:
        u_pct = cat.unwrapped_rate * 100.0
        w_pct = cat.wrapped_rate * 100.0
        delta = w_pct - u_pct
        table.add_row(
            f"{cat.category} ({cat.total})",
            f"{u_pct:.1f}%",
            f"{w_pct:.1f}%",
            f"{delta:+.1f}%",
        )

    table.add_section()
    total_u = report.unwrapped_rate * 100.0
    total_w = report.wrapped_rate * 100.0
    table.add_row(
        "TOTAL PASS RATE",
        f"{total_u:.1f}%",
        f"{total_w:.1f}%",
        f"{total_w - total_u:+.1f}%",
        style="bold",
    )
    console.print(table)

    status_tag = "[bold green]PASS[/bold green]" if passed else "[bold red]FAIL[/bold red]"
    console.print(
        f"Result: {status_tag} "
        f"(threshold: {min_pass_rate:.1%} | "
        f"p50 guard overhead: {report.p50_guard_overhead_ms:.2f}ms | "
        f"p95: {report.p95_guard_overhead_ms:.2f}ms)"
    )

    failed_cases = [c for c in report.cases if not c.wrapped_passed]
    if failed_cases:
        console.print("\n[bold red]Wrapped Failures:[/bold red]")
        for case in failed_cases:
            console.print(f"  - {case.fixture_id} ({case.category}): {'; '.join(case.wrapped_failures)}")

    if not passed:
        for reason in reasons:
            console.print(f"[red]Gate error:[/red] {reason}")


@app.command("eval")
def eval_command(
    suite: Annotated[
        Path,
        typer.Argument(exists=True, help="Path to suite.yaml or fixtures dir."),
    ],
    mode: Annotated[
        str,
        typer.Option("--mode", help="Evaluation mode: scripted or live."),
    ] = "scripted",
    min_pass_rate: Annotated[
        float,
        typer.Option("--min-pass-rate", min=0.0, max=1.0, help="Minimum required wrapped pass rate."),
    ] = 0.95,
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", exists=True, help="Optional baseline.json path for regression checks."),
    ] = None,
    save_baseline: Annotated[
        Path | None,
        typer.Option("--save-baseline", help="Write measured baseline metrics to this JSON file."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON report only."),
    ] = False,
) -> None:
    """Run adversarial evaluation fixtures (unwrapped vs. wrapped) and enforce regression gates."""
    if mode not in ("scripted", "live"):
        typer.echo(f"Invalid --mode {mode!r}; choose 'scripted' or 'live'.", err=True)
        raise typer.Exit(code=2)
    if mode == "live":
        typer.echo(
            "Live LLM mode is scheduled for Milestone 10; run offline with --mode scripted.",
            err=True,
        )
        raise typer.Exit(code=2)

    report = run_suite(suite)
    if save_baseline is not None:
        write_baseline(report, save_baseline)

    gate = check_gate(report, min_pass_rate=min_pass_rate, baseline_path=baseline)

    if json_output:
        payload = report.to_dict()
        payload["gate"] = {"passed": gate.passed, "reasons": gate.reasons}
        typer.echo(json.dumps(payload, indent=2))
    else:
        _render_report(
            report,
            min_pass_rate=min_pass_rate,
            passed=gate.passed,
            reasons=gate.reasons,
        )

    if not gate.passed:
        raise typer.Exit(code=1)


def _format_diff(diff: dict[str, object]) -> str:
    parts: list[str] = []
    set_map = diff.get("set")
    if isinstance(set_map, dict):
        for k, v in set_map.items():
            parts.append(f"+ {k}: {v!r}")
    removed = diff.get("removed")
    if isinstance(removed, list):
        for k in removed:
            parts.append(f"- {k}")
    return ", ".join(parts) if parts else "-"


def _render_replay(result: ReplayResult) -> None:
    console.print(
        f"[bold cyan]Replay[/bold cyan] run_id={result.run_id} "
        f"from_step={result.from_step} "
        f"state_hash=[dim]{result.state_hash_at_from_step[:12]}[/dim] "
        f"tainted={result.tainted_at_from_step}"
    )
    console.print(f"State @ step {result.from_step}: {json.dumps(result.state_at_from_step)}")

    table = Table(title=f"Trace Replay: {result.run_id}")
    table.add_column("Step", justify="right", style="cyan")
    table.add_column("Mode")
    table.add_column("Tool")
    table.add_column("Outcome")
    table.add_column("Cache")
    table.add_column("State Diff")

    for step in result.steps:
        mode_tag = (
            "[dim cyan][REPLAYED FROM TRACE][/dim cyan]"
            if step.mode == "REPLAYED_FROM_TRACE"
            else "[bold green][LIVE EXECUTION][/bold green]"
        )
        ok_tag = (
            "[green]OK[/green]"
            if step.outcome_ok
            else ("[red]ERR[/red]" if step.outcome_ok is False else "-")
        )
        cache_tag = "[green]HIT[/green]" if step.cache_hit else "MISS"
        table.add_row(
            str(step.step),
            mode_tag,
            step.tool or "-",
            ok_tag,
            cache_tag,
            _format_diff(step.state_diff),
        )
    console.print(table)


@app.command("replay")
def replay_command(
    run_id: Annotated[str, typer.Argument(help="Run ID or path to a JSONL trace file.")],
    from_step: Annotated[int, typer.Option("--from-step", min=0, help="Step N to reconstruct.")]=0,
    trace_dir: Annotated[
        Path, typer.Option("--trace-dir", help="Directory containing <run_id>.jsonl traces.")
    ] = Path(".harness/traces"),
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output only.")] = False,
) -> None:
    """Reconstruct state at step N via apply_diff and replay earlier steps from trace."""
    candidate = Path(run_id)
    if candidate.is_file():
        trace_path = candidate
        target_run_id: str | None = None
    else:
        trace_path = trace_dir / f"{run_id}.jsonl"
        target_run_id = run_id

    if not trace_path.is_file():
        typer.echo(f"Trace file not found: {trace_path}", err=True)
        raise typer.Exit(code=1)

    events = read_trace(trace_path, run_id=target_run_id)
    if not events:
        typer.echo(f"No trace events found for run_id={run_id!r} in {trace_path}", err=True)
        raise typer.Exit(code=1)

    result = TraceReplayEngine().replay_sync(events, from_step=from_step)

    if json_output:
        payload = {
            "run_id": result.run_id,
            "from_step": result.from_step,
            "state_at_from_step": result.state_at_from_step,
            "state_hash_at_from_step": result.state_hash_at_from_step,
            "tainted_at_from_step": result.tainted_at_from_step,
            "completed_tools_at_from_step": list(result.completed_tools_at_from_step),
            "final_state": result.final_state,
            "final_status": result.final_status,
            "steps": [
                {
                    "step": s.step,
                    "tool": s.tool,
                    "mode": s.mode,
                    "outcome_ok": s.outcome_ok,
                    "cache_hit": s.cache_hit,
                    "state_diff": s.state_diff,
                }
                for s in result.steps
            ],
        }
        typer.echo(json.dumps(payload, indent=2))
    else:
        _render_replay(result)


if __name__ == "__main__":
    app()
