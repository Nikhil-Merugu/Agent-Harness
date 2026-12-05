"""Layer 7 CI Release Gates: 75+ chaos regression gate, 20-Session WAL concurrency, clean wheel."""
from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import anyio
import pytest
from evals.gate import check_gate
from evals.runner import run_suite

from harness import Budgets, Harness, Ok, SideEffect, SQLiteCache, ToolCall, read_trace

ROOT = Path(__file__).resolve().parent.parent.parent


def test_ci_75_plus_adversarial_regression_gate() -> None:
    report = run_suite(ROOT / "evals" / "suite.yaml")
    assert report.total_cases >= 75
    assert report.wrapped_rate >= 0.95
    gate = check_gate(
        report,
        min_pass_rate=0.95,
        baseline_path=ROOT / "evals" / "baseline.json",
    )
    assert gate.passed, gate.reasons


def test_20_concurrent_sessions_sqlite_wal_stress(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "shared_wal.db")
    trace_dir = tmp_path / "shared_traces"
    h = Harness(budgets=Budgets(max_steps=10), cache=cache, trace_dir=trace_dir)

    @h.tool(side_effect=SideEffect.PURE, allow_repeat=5)
    def shared_pure(k: str) -> dict[str, str]:
        return {"k": k}

    @h.tool(
        side_effect=SideEffect.READ,
        untrusted=False,
        ttl_seconds=60,
        state_updater=lambda _c, out, st: st.update({"seen": out["idx"]}),
    )
    def shared_read(idx: int) -> dict[str, int]:
        return {"idx": idx}

    @h.tool(side_effect=SideEffect.WRITE, allow_when_tainted=True)
    def shared_write(idx: int) -> dict[str, int]:
        return {"written": idx}

    run_ids: list[str] = []
    errors: list[BaseException] = []

    async def _worker(worker_idx: int) -> None:
        try:
            run_id = f"concurrent_{worker_idx}"
            with h.session(task=f"worker {worker_idx}", run_id=run_id) as sess:
                assert isinstance(
                    await sess.execute(
                        ToolCall(call_id="p1", tool="shared_pure", args={"k": f"key_{worker_idx % 4}"})
                    ),
                    Ok,
                )
                assert isinstance(
                    await sess.execute(ToolCall(call_id="r1", tool="shared_read", args={"idx": worker_idx})),
                    Ok,
                )
                assert isinstance(
                    await sess.execute(ToolCall(call_id="w1", tool="shared_write", args={"idx": worker_idx})),
                    Ok,
                )
                sess.finish()
            run_ids.append(run_id)
        except sqlite3.OperationalError as exc:
            errors.append(exc)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    async def _run_all() -> None:
        async with anyio.create_task_group() as tg:
            for idx in range(20):
                tg.start_soon(_worker, idx)

    anyio.run(_run_all)

    async def _close_cache() -> None:
        await cache.close()

    anyio.run(_close_cache)

    assert errors == [], f"Concurrency errors: {errors}"
    assert len(run_ids) == 20
    for rid in run_ids:
        events = read_trace(trace_dir / f"{rid}.jsonl", run_id=rid)
        assert len(events) >= 4


def test_clean_venv_wheel_build_and_install_smoke(tmp_path: Path) -> None:
    uv_exe = shutil.which("uv")
    if uv_exe is None:
        pytest.skip("uv CLI not found on PATH for offline clean-venv wheel smoke test")

    dist_dir = tmp_path / "dist"
    venv_dir = tmp_path / "clean_venv"

    build_res = subprocess.run(
        [uv_exe, "build", "--wheel", "--offline", "--out-dir", str(dist_dir)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert build_res.returncode == 0, build_res.stderr or build_res.stdout
    wheels = list(dist_dir.glob("*.whl"))
    assert len(wheels) == 1
    wheel_path = wheels[0]

    venv_res = subprocess.run(
        [uv_exe, "venv", str(venv_dir), "--python", sys.executable],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert venv_res.returncode == 0, venv_res.stderr or venv_res.stdout

    venv_py = (
        venv_dir / "Scripts" / "python.exe"
        if (venv_dir / "Scripts" / "python.exe").exists()
        else venv_dir / "bin" / "python"
    )

    install_res = subprocess.run(
        [uv_exe, "pip", "install", "--python", str(venv_py), "--offline", str(wheel_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert install_res.returncode == 0, install_res.stderr or install_res.stdout

    venv_harness = (
        venv_dir / "Scripts" / "harness.exe"
        if (venv_dir / "Scripts" / "harness.exe").exists()
        else venv_dir / "bin" / "harness"
    )

    cli_res = subprocess.run(
        [str(venv_harness), "--help"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_res.returncode == 0, cli_res.stderr or cli_res.stdout

    # Confirm zero optional extras installed and core execution works without ImportError
    smoke_code = (
        "import importlib.util, anyio\n"
        "for opt in ('redis', 'mem0', 'mcp', 'fastapi'):\n"
        "    assert importlib.util.find_spec(opt) is None, f'Unexpected optional dep {opt}'\n"
        "from harness import Harness, Ok, SideEffect, ToolCall\n"
        "h = Harness()\n"
        "@h.tool(side_effect=SideEffect.PURE)\n"
        "def add(a: int, b: int) -> dict[str, int]: return {'sum': a + b}\n"
        "async def _go():\n"
        "    with h.session(task='wheel smoke') as s:\n"
        "        r = await s.execute(ToolCall(call_id='1', tool='add', args={'a': 2, 'b': 3}))\n"
        "        assert isinstance(r, Ok) and r.value == {'sum': 5}\n"
        "        s.finish()\n"
        "anyio.run(_go)\n"
        "print('WHEEL_SMOKE_OK')\n"
    )
    py_res = subprocess.run(
        [str(venv_py), "-c", smoke_code],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert py_res.returncode == 0, py_res.stderr or py_res.stdout
    assert "WHEEL_SMOKE_OK" in py_res.stdout
