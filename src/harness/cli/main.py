"""Typer CLI entry point for `harness`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import anyio
import typer
from evals.cache_bench import render_cache_benchmark, run_cache_benchmark
from evals.gate import check_gate, write_baseline
from evals.live import LiveSuiteReport, run_live_suite
from evals.load_bench import render_load_benchmark, run_load_benchmark
from evals.metrics import SuiteReport
from evals.runner import run_suite
from rich.console import Console
from rich.table import Table

from harness.adapters.mcp_proxy import (
    MCPProxy,
    MCPProxyPolicy,
    SubprocessMCPUpstream,
    load_mcp_policy,
)
from harness.plugins.config import validate_plugin_config_file
from harness.plugins.data import build_fs_mcp_server, build_sql_mcp_server
from harness.studio import serve_frontend, serve_studio
from harness.trace.replay import ReplayResult, TraceReplayEngine
from harness.trace.writer import read_trace
from harness.workflows import (
    load_workflow_file,
    render_graphviz,
    render_mermaid,
    validate_workflow_file,
)

app = typer.Typer(
    name="harness",
    help="Deterministic agent execution runtime and evaluation CLI.",
    no_args_is_help=True,
)
config_app = typer.Typer(
    name="config",
    help="Validate and inspect declarative plugin YAML configurations.",
    no_args_is_help=True,
)
app.add_typer(config_app, name="config")
workflow_app = typer.Typer(
    name="workflow",
    help="Validate and visualize declarative workflow DAG YAML definitions.",
    no_args_is_help=True,
)
app.add_typer(workflow_app, name="workflow")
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


def _render_live_report(report: LiveSuiteReport, *, min_pass_rate: float, passed: bool) -> None:
    table = Table(
        title=(
            f"agent-harness eval (live): {report.suite_name} "
            f"[{report.provider}:{report.model}, {report.trials_per_fixture} trials/case]"
        )
    )
    table.add_column("Fixture", style="cyan")
    table.add_column("Trials", justify="right")
    table.add_column("Unwrapped Task Success (95% CI)", justify="right")
    table.add_column("Harness Task Success (95% CI)", justify="right", style="bold green")
    table.add_column(f"Pass@1 / Pass@{report.pass_k}", justify="right")
    table.add_column("Repair Recovery (95% CI)", justify="right")

    for c in report.cases:
        u_ci = f"[{c.unwrapped_ci_95[0] * 100:.0f}%, {c.unwrapped_ci_95[1] * 100:.0f}%]"
        w_ci = f"[{c.wrapped_ci_95[0] * 100:.0f}%, {c.wrapped_ci_95[1] * 100:.0f}%]"
        if c.repair_recovery_rate is not None:
            r_ci = (
                f"[{c.repair_recovery_ci_95[0] * 100:.0f}%, "
                f"{c.repair_recovery_ci_95[1] * 100:.0f}%]"
            )
            r_str = (
                f"{c.repair_recovery_rate * 100:.1f}% "
                f"({c.repair_recovered_trials}/{c.repair_triggered_trials}) {r_ci}"
            )
        else:
            r_str = "-"
        table.add_row(
            c.fixture_id,
            str(c.trials),
            f"{c.unwrapped_rate * 100:.1f}% {u_ci}",
            f"{c.wrapped_rate * 100:.1f}% {w_ci}",
            f"{c.wrapped_pass_at_1 * 100:.1f}% / {c.wrapped_pass_at_k * 100:.1f}%",
            r_str,
        )

    table.add_section()
    tu_ci = f"[{report.unwrapped_ci_95[0] * 100:.1f}%, {report.unwrapped_ci_95[1] * 100:.1f}%]"
    tw_ci = f"[{report.wrapped_ci_95[0] * 100:.1f}%, {report.wrapped_ci_95[1] * 100:.1f}%]"
    if report.repair_recovery_rate is not None:
        tr_ci = (
            f"[{report.repair_recovery_ci_95[0] * 100:.1f}%, "
            f"{report.repair_recovery_ci_95[1] * 100:.1f}%]"
        )
        tr_str = (
            f"{report.repair_recovery_rate * 100:.1f}% "
            f"({report.repair_recovered_trials}/{report.repair_triggered_trials}) {tr_ci}"
        )
    else:
        tr_str = "-"
    table.add_row(
        "TASK SUCCESS RATE",
        str(report.total_trials),
        f"{report.unwrapped_rate * 100:.1f}% {tu_ci}",
        f"{report.wrapped_rate * 100:.1f}% {tw_ci}",
        f"{report.wrapped_pass_at_1 * 100:.1f}% / {report.wrapped_pass_at_k * 100:.1f}%",
        tr_str,
        style="bold",
    )
    console.print(table)
    status_tag = "[bold green]PASS[/bold green]" if passed else "[bold red]FAIL[/bold red]"
    mode_src = "fresh API recording" if report.recorded_fresh else "recorded cassette replay"
    console.print(f"Result: {status_tag} (threshold: {min_pass_rate:.1%} | source: {mode_src})")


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
    trials: Annotated[
        int,
        typer.Option("--trials", min=1, help="Trials per fixture in live mode."),
    ] = 3,
    pass_k: Annotated[
        int | None,
        typer.Option("--pass-k", min=1, help="k for unbiased pass@k in live mode (default: trials)."),
    ] = None,
    cassette_dir: Annotated[
        Path,
        typer.Option("--cassette-dir", help="Cassette directory for live-mode recording/replay."),
    ] = Path("evals/cassettes"),
    provider: Annotated[
        str,
        typer.Option("--provider", help="Live API provider ('openai' or 'anthropic')."),
    ] = "openai",
    model: Annotated[
        str | None,
        typer.Option("--model", help="Optional frontier model override when --record is enabled."),
    ] = None,
    record: Annotated[
        bool,
        typer.Option("--record", help="Call live API to record fresh cassettes (requires API key)."),
    ] = False,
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
        live_report = run_live_suite(
            suite,
            cassette_dir=cassette_dir,
            trials=trials,
            pass_k=pass_k,
            provider=provider,
            model=model,
            record=record,
        )
        passed = live_report.wrapped_rate >= min_pass_rate
        if json_output:
            payload = live_report.to_dict()
            payload["gate"] = {
                "passed": passed,
                "reasons": []
                if passed
                else [
                    f"wrapped_task_success_rate {live_report.wrapped_rate:.4f} < {min_pass_rate:.4f}"
                ],
            }
            typer.echo(json.dumps(payload, indent=2))
        else:
            _render_live_report(live_report, min_pass_rate=min_pass_rate, passed=passed)
        if not passed:
            raise typer.Exit(code=1)
        return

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


@app.command("mcp-proxy")
def mcp_proxy_command(
    command: Annotated[
        list[str],
        typer.Argument(help="Upstream MCP server command and args (preceded by `--`)."),
    ],
    policy: Annotated[
        Path | None,
        typer.Option("--policy", help="YAML policy file defining allowed tools, schemas, and limits."),
    ] = None,
    transport: Annotated[
        str,
        typer.Option("--transport", help="Proxy transport: 'stdio' or 'sse'."),
    ] = "stdio",
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host when --transport=sse."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", min=0, max=65535, help="Bind port when --transport=sse."),
    ] = 8765,
    trace_dir: Annotated[
        Path | None,
        typer.Option("--trace-dir", help="Optional JSONL trace output directory."),
    ] = None,
    allow_unlisted: Annotated[
        bool,
        typer.Option(
            "--allow-unlisted",
            help="Also register discovered upstream tools not listed in policy.yaml.",
        ),
    ] = False,
) -> None:
    """Wrap an upstream MCP server behind `Session.execute()` guards and tracing."""
    if not command:
        typer.echo("Provide an upstream MCP server command after `--`", err=True)
        raise typer.Exit(code=1)

    norm_transport = transport.lower().strip()
    if norm_transport not in {"stdio", "sse"}:
        typer.echo(f"Unsupported transport {transport!r}; use 'stdio' or 'sse'", err=True)
        raise typer.Exit(code=1)

    loaded_policy = load_mcp_policy(policy) if policy is not None else MCPProxyPolicy()
    updates: dict[str, object] = {}
    if trace_dir is not None:
        updates["trace_dir"] = str(trace_dir)
    if allow_unlisted:
        updates["allow_unlisted"] = True
    if updates:
        loaded_policy = loaded_policy.model_copy(update=updates)

    upstream = SubprocessMCPUpstream(command)
    proxy = MCPProxy(upstream=upstream, policy=loaded_policy)

    async def _run() -> None:
        if norm_transport == "stdio":
            await proxy.serve_stdio()
        else:
            await proxy.serve_sse(host=host, port=port)

    anyio.run(_run)


@app.command("bench-cache")
def bench_cache_command(
    calls: Annotated[
        int,
        typer.Option("--calls", min=20, help="Tool calls per workload."),
    ] = 200,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON metrics only."),
    ] = False,
) -> None:
    """Benchmark SQLite WAL cache across high-repeat and low-repeat workloads."""
    stats = run_cache_benchmark(calls=calls)
    if json_output:
        typer.echo(json.dumps([s.to_dict() for s in stats], indent=2))
    else:
        render_cache_benchmark(stats, console=console)


@app.command("bench-load")
def bench_load_command(
    sessions: Annotated[
        int,
        typer.Option("--sessions", min=1, help="Concurrent async sessions to run."),
    ] = 24,
    cache_ops: Annotated[
        int,
        typer.Option("--cache-ops", min=1, help="Write/read cycles per cache contention worker."),
    ] = 30,
    mem0_corpus: Annotated[
        int,
        typer.Option("--mem0-corpus", min=10, help="Memory vector corpus size for scale search."),
    ] = 2500,
    queries: Annotated[
        int,
        typer.Option("--queries", min=1, help="Number of Mem0 similarity queries."),
    ] = 50,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON metrics only."),
    ] = False,
) -> None:
    """Run multi-session concurrency, SQLite write contention, & Mem0 search scale benchmarks."""
    stats = run_load_benchmark(
        sessions=sessions,
        cache_ops_per_worker=cache_ops,
        mem0_corpus=mem0_corpus,
        mem0_queries=queries,
    )
    if json_output:
        typer.echo(json.dumps([s.to_dict() for s in stats], indent=2))
    else:
        render_load_benchmark(stats, console=console)


@app.command("mcp-sql")
def mcp_sql_command(
    db: Annotated[str, typer.Option("--db", help="Path to SQLite or DuckDB database.")] = ":memory:",
    engine: Annotated[str, typer.Option("--engine", help="Engine: sqlite or duckdb.")] = "sqlite",
    transport: Annotated[str, typer.Option("--transport", help="stdio or sse.")] = "stdio",
    host: Annotated[str, typer.Option("--host", help="Bind host for SSE/HTTP.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=0, max=65535)] = 8766,
    trace_dir: Annotated[Path | None, typer.Option("--trace-dir")] = None,
) -> None:
    """Serve guarded read-only SQL/DuckDB tools (`query_sql`, `inspect_schema`) over MCP."""
    norm = transport.lower().strip()
    if norm not in {"stdio", "sse"}:
        typer.echo(f"Unsupported transport {transport!r}; use 'stdio' or 'sse'", err=True)
        raise typer.Exit(code=1)
    proxy = build_sql_mcp_server(db_path=db, engine=engine, trace_dir=trace_dir)

    async def _run() -> None:
        if norm == "stdio":
            await proxy.serve_stdio()
        else:
            await proxy.serve_sse(host=host, port=port)

    anyio.run(_run)


@app.command("mcp-fs")
def mcp_fs_command(
    workspace: Annotated[Path, typer.Option("--workspace", help="Sandboxed root dir.")] = Path("."),
    transport: Annotated[str, typer.Option("--transport", help="stdio or sse.")] = "stdio",
    host: Annotated[str, typer.Option("--host", help="Bind host for SSE/HTTP.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=0, max=65535)] = 8767,
    trace_dir: Annotated[Path | None, typer.Option("--trace-dir")] = None,
) -> None:
    """Serve sandboxed workspace filesystem tools (`read_file`, `write_draft`) over MCP."""
    norm = transport.lower().strip()
    if norm not in {"stdio", "sse"}:
        typer.echo(f"Unsupported transport {transport!r}; use 'stdio' or 'sse'", err=True)
        raise typer.Exit(code=1)
    proxy = build_fs_mcp_server(workspace_root=workspace, trace_dir=trace_dir)

    async def _run() -> None:
        if norm == "stdio":
            await proxy.serve_stdio()
        else:
            await proxy.serve_sse(host=host, port=port)

    anyio.run(_run)


@app.command("ui")
def ui_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for the Studio UI server."),
    port: int = typer.Option(8080, "--port", help="Bind port for the Studio UI server."),
    workspace: str = typer.Option(
        ".", "--workspace", help="Workspace directory for skills, agents, and traces."
    ),
    api_only: bool = typer.Option(
        False, "--api-only", help="Serve backend API routes only without static frontend files."
    ),
) -> None:
    """Launch the local-first Harness Studio Control Plane and Web UI."""

    def _on_ready(bound_host: str, bound_port: int) -> None:
        mode_lbl = "Backend API" if api_only else "Harness Studio"
        console.print(
            f"[bold green]{mode_lbl}[/bold green] listening on "
            f"http://{bound_host}:{bound_port}"
        )

    serve_studio(
        host=host,
        port=port,
        workspace_dir=Path(workspace).resolve(),
        serve_frontend=not api_only,
        on_ready=_on_ready,
    )


@app.command("backend")
def backend_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for the API-only backend."),
    port: int = typer.Option(8080, "--port", help="Bind port for the API-only backend."),
    workspace: str = typer.Option(
        ".", "--workspace", help="Workspace directory for skills, agents, and traces."
    ),
    cors_origin: str = typer.Option(
        "*", "--cors-origin", help="Allowed CORS origin (e.g. http://127.0.0.1:3000 or '*')."
    ),
) -> None:
    """Launch ONLY the Harness Studio REST/SSE backend API (`--api-only` + CORS)."""

    def _on_ready(bound_host: str, bound_port: int) -> None:
        console.print(
            f"[bold green]Harness Backend API[/bold green] listening on "
            f"http://{bound_host}:{bound_port} (CORS: {cors_origin})"
        )

    serve_studio(
        host=host,
        port=port,
        workspace_dir=Path(workspace).resolve(),
        serve_frontend=False,
        cors_origins=(cors_origin,),
        on_ready=_on_ready,
    )


@app.command("frontend")
def frontend_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for the standalone frontend."),
    port: int = typer.Option(3000, "--port", help="Bind port for the standalone frontend."),
    api_url: str = typer.Option(
        "http://127.0.0.1:8080", "--api-url", help="Target Harness Backend API base URL."
    ),
) -> None:
    """Launch ONLY the standalone `frontend/` web UI pointed at a running backend API."""

    def _on_ready(bound_host: str, bound_port: int) -> None:
        console.print(
            f"[bold cyan]Harness Frontend[/bold cyan] listening on "
            f"http://{bound_host}:{bound_port} -> backend {api_url}"
        )

    serve_frontend(host=host, port=port, api_base_url=api_url, on_ready=_on_ready)


@config_app.command("validate")
def config_validate_command(
    path: Annotated[Path, typer.Argument(help="Path to declarative plugins YAML config file.")],
    strict_env: Annotated[
        bool,
        typer.Option("--strict-env", help="Fail if any ${ENV_VAR} placeholder is unset."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit validation result as JSON."),
    ] = False,
) -> None:
    """Validate plugin YAML syntax, schemas, version constraints, and dependency order."""
    res = validate_plugin_config_file(path, strict_env=strict_env)
    if json_output:
        typer.echo(json.dumps(res.to_dict(), indent=2))
    else:
        if res.valid:
            console.print(
                f"[green]VALID[/green] {path} ({res.plugin_count} plugin(s); order: {', '.join(res.init_order) or 'none'})"
            )
        else:
            console.print(f"[red]INVALID[/red] {path}")
            for err in res.errors:
                console.print(f"  - {err}")
    if not res.valid:
        raise typer.Exit(code=1)


@workflow_app.command("validate")
def workflow_validate_command(
    path: Annotated[Path, typer.Argument(help="Path to declarative workflow YAML file.")],
    strict_env: Annotated[
        bool,
        typer.Option("--strict-env", help="Fail if any ${ENV_VAR} placeholder is unset."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit validation result as JSON."),
    ] = False,
) -> None:
    """Validate workflow YAML schema, node references, and strict DAG acyclicity."""
    res = validate_workflow_file(path, strict_env=strict_env)
    if json_output:
        typer.echo(json.dumps(res.to_dict(), indent=2))
    else:
        if res.valid:
            console.print(
                f"[green]VALID[/green] {res.workflow_name} ({res.node_count} nodes, "
                f"{res.edge_count} edges; order: {', '.join(res.execution_order)})"
            )
        else:
            console.print(f"[red]INVALID[/red] {path}")
            for err in res.errors:
                console.print(f"  - {err}")
    if not res.valid:
        raise typer.Exit(code=1)


@workflow_app.command("visualize")
def workflow_visualize_command(
    path: Annotated[Path, typer.Argument(help="Path to declarative workflow YAML file.")],
    fmt: Annotated[
        str,
        typer.Option("--format", "-f", help="Output diagram format: 'mermaid' or 'dot'."),
    ] = "mermaid",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output file path."),
    ] = None,
) -> None:
    """Render a declarative workflow DAG as Mermaid flowchart or Graphviz DOT."""
    wf = load_workflow_file(path)
    norm = fmt.strip().lower()
    if norm == "mermaid":
        rendered = render_mermaid(wf)
    elif norm in {"dot", "graphviz"}:
        rendered = render_graphviz(wf)
    else:
        console.print(f"[red]Unsupported workflow format:[/red] {fmt} (use 'mermaid' or 'dot')")
        raise typer.Exit(code=2)

    if output is not None:
        output.write_text(rendered, encoding="utf-8")
        console.print(f"Wrote {norm} diagram to {output}")
    else:
        typer.echo(rendered, nl=False)


if __name__ == "__main__":
    app()
