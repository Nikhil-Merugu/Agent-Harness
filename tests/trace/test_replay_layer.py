"""Layer 3 tests: Paired ToolStarted/ToolFinished invariant & zero-spend deterministic CLI replay."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio
from typer.testing import CliRunner

from harness import (
    Budgets,
    Harness,
    LocalMem0Adapter,
    MemoryType,
    Ok,
    SideEffect,
    ToolCall,
    read_trace,
)
from harness.cli.main import app
from harness.trace.events import MemoryRetrieved, ToolFinished, ToolStarted


def test_paired_trace_events_and_zero_spend_mem0_cli_replay(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    h = Harness(budgets=Budgets(max_steps=15), trace_dir=trace_dir)
    live_calls = 0

    class _FakeMem:
        def add(
            self,
            messages: str | list[dict[str, Any]],
            *,
            user_id: str,
            metadata: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            return {"results": [{"id": "1"}]}

        def search(
            self,
            query: str,
            *,
            user_id: str,
            limit: int = 5,
            filters: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            return {
                "results": [
                    {
                        "id": "m_1",
                        "memory": "Customer tier is enterprise",
                        "score": 0.91,
                        "metadata": {"memory_type": MemoryType.DOMAIN_FACT.value},
                    }
                ]
            }

    qdrant_called = False

    def _boom_factory(_cfg: Any) -> Any:
        nonlocal qdrant_called
        qdrant_called = True
        return _FakeMem()

    adapter = LocalMem0Adapter(
        qdrant_path=tmp_path / "qdrant",
        history_db_path=tmp_path / "hist.db",
        memory_factory=_boom_factory,
    )

    @h.tool(
        side_effect=SideEffect.WRITE,
        state_updater=lambda _c, out, st: st.update({"step_val": out["v"]}),
    )
    def step_op(v: str) -> dict[str, Any]:
        nonlocal live_calls
        live_calls += 1
        if v == "boom":
            raise RuntimeError("downstream failure")
        return {"v": v}

    async def _run() -> str:
        with h.session(task="replay layer", initial_state={"init": True}) as s:
            assert isinstance(await s.execute(ToolCall(call_id="r1", tool="step_op", args={"v": "a"})), Ok)
            recs = adapter.search("tier", session=s)
            assert len(recs) == 1
            await s.execute(ToolCall(call_id="r2", tool="step_op", args={"v": "boom"}))
            assert isinstance(await s.execute(ToolCall(call_id="r3", tool="step_op", args={"v": "b"})), Ok)
            s.finish()
            return s.run_id

    run_id = anyio.run(_run)
    events = read_trace(trace_dir / f"{run_id}.jsonl", run_id=run_id)
    assert [e.call.call_id for e in events if isinstance(e, ToolStarted)] == ["r1", "r2", "r3"]
    assert [e.call_id for e in events if isinstance(e, ToolFinished)] == ["r1", "r2", "r3"]
    assert any(isinstance(e, MemoryRetrieved) for e in events)

    # Zero-spend replay: reconstructs Mem0 snapshots & state without invoking step_op or Qdrant
    before_calls = live_calls
    qdrant_called = False
    replayed_mem = LocalMem0Adapter.replay_from_trace(events, query="tier")
    assert len(replayed_mem) == 1
    assert replayed_mem[0].content == "Customer tier is enterprise"
    assert qdrant_called is False

    cli_res = CliRunner().invoke(
        app,
        ["replay", run_id, "--from-step", "1", "--trace-dir", str(trace_dir), "--json"],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert live_calls == before_calls


def test_async_jsonl_sink_batched_nonblocking_and_replay(tmp_path: Path) -> None:
    """Verify `AsyncJsonlSink`, `async_trace=True`, `read_trace_async`, and high-burst replay."""
    from harness import AsyncJsonlSink, Budgets, read_trace_async
    from harness.trace import RunFinished, RunStarted, TraceReplayEngine

    trace_dir = tmp_path / "async_traces"
    h = Harness(trace_dir=trace_dir, budgets=Budgets(max_steps=100, max_tool_calls=100))

    @h.tool(side_effect=SideEffect.PURE, allow_repeat=100)
    def fast_step(i: int) -> dict[str, int]:
        return {"i": i}

    async def _exercise() -> str:
        async with h.session(task="burst async trace", async_trace=True) as sess:
            assert isinstance(sess._tracer._sink, AsyncJsonlSink)
            for idx in range(50):
                res = await sess.execute(
                    ToolCall(call_id=f"c_{idx}", tool="fast_step", args={"i": idx})
                )
                assert isinstance(res, Ok)
            rid = sess.run_id
        # Exiting `async with` drained and closed AsyncJsonlSink without dropping events.
        events = await read_trace_async(trace_dir / f"{rid}.jsonl", run_id=rid)
        assert isinstance(events[0], RunStarted)
        assert isinstance(events[-1], RunFinished)
        started_ids = [e.call.call_id for e in events if isinstance(e, ToolStarted)]
        finished_ids = [e.call_id for e in events if isinstance(e, ToolFinished)]
        assert started_ids == [f"c_{i}" for i in range(50)]
        assert finished_ids == [f"c_{i}" for i in range(50)]

        rep = await TraceReplayEngine().replay(events, from_step=25)
        assert rep.final_status == "done"
        assert len(rep.steps) == 50
        return rid

    anyio.run(_exercise)
