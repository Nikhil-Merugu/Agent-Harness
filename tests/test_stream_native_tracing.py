"""Tests for Section 1.2 Stream-Native Tracing Architecture."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import anyio
import pytest

from harness import (
    Budgets,
    Harness,
    HarnessMetrics,
    MultiplexTraceWriter,
    PluginRegistry,
    SideEffect,
    ToolCall,
    TraceSpanCompleted,
    TraceWriterPlugin,
    read_trace,
)
from harness.plugins import JsonlTraceWriterPlugin
from harness.trace.events import RunStarted
from harness.trace.writer import TraceDeadLetterQueue


class _MemoryDelayWriter(TraceWriterPlugin):
    """Configurable test writer simulating fast, slow, hanging, or backpressure sinks."""

    def __init__(
        self,
        *,
        name: str = "mem_delay",
        delay_s: float = 0.0,
        backpressure: bool = False,
        fail: bool = False,
    ) -> None:
        super().__init__(name=name, backpressure=backpressure)
        self.delay_s = delay_s
        self.fail = fail
        self.emitted: list[Any] = []
        self.flush_calls = 0

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        return None

    async def emit(self, event: Any) -> None:
        self.emitted.append(event)

    async def flush(self) -> None:
        self.flush_calls += 1
        if self.delay_s > 0:
            await anyio.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("simulated sink failure")

    async def shutdown(self) -> None:
        return None

    async def health_check(self) -> dict[str, Any]:
        return {"status": "healthy" if not self.fail else "unhealthy"}


def test_stream_native_periodic_flush_and_non_blocking_tool_loop(tmp_path: Path) -> None:
    """Periodic background flushes decouple slow/timed-out sinks from agent loop latency."""

    async def _run() -> None:
        metrics = HarnessMetrics()
        dlq = TraceDeadLetterQueue(tmp_path / "dlq" / "stream.dlq.jsonl")
        fast_jsonl = JsonlTraceWriterPlugin(trace_dir=tmp_path / "traces", dlq=dlq)
        slow_sink = _MemoryDelayWriter(name="slow_cloud", delay_s=0.5)

        mx = MultiplexTraceWriter(
            writers=[fast_jsonl, slow_sink],
            batch_size=100,
            flush_interval_ms=40.0,
            writer_timeout_ms=60.0,
            dlq=dlq,
            metrics=metrics,
        )
        reg = PluginRegistry()
        reg.register(mx)
        await mx.initialize()

        h = Harness(plugin_registry=reg)
        # Override flush interval at session start cleanly
        mx.set_flush_interval(35.0)

        @h.tool(side_effect=SideEffect.PURE, allow_repeat=10)
        def fast_tool(x: int) -> dict[str, int]:
            return {"x": x}

        try:
            t0 = time.perf_counter()
            async with h.session(
                task="stream non-blocking",
                run_id="stream_run_1",
                sink=mx.as_trace_sink(),
                _owns_sink=False,
            ) as s:
                for i in range(5):
                    await s.execute(ToolCall(call_id=f"c{i}", tool="fast_tool", args={"x": i}))
            # Enqueueing trace events must NEVER wait for 500ms slow sink
            exec_ms = (time.perf_counter() - t0) * 1000.0
            assert exec_ms < 250.0

            # Allow periodic background flusher to wake and flush fast + timeout slow sink
            await asyncio.sleep(0.14)

            snap = mx.metrics_snapshot()
            assert snap["events_buffered"] >= 5
            assert snap["flush_count"] >= 1
            assert snap["writer_failures"] >= 1
            assert "slow_cloud" in mx.writer_errors

            # Fast JSONL sink persisted all run events despite slow_cloud timing out!
            persisted = read_trace(tmp_path / "traces" / "stream_run_1.jsonl")
            assert len(persisted) >= 5

            prom = metrics.render_prometheus()
            assert "harness_trace_events_buffered" in prom
            assert "harness_trace_flush_count" in prom
            assert "harness_trace_writer_failures" in prom
        finally:
            await mx.shutdown(timeout_ms=150.0)

    anyio.run(_run)


def test_stream_native_bounded_queue_best_effort_and_backpressure(tmp_path: Path) -> None:
    """Bounded max_queue_size protects memory; writers opt into backpressure vs best-effort."""

    async def _run() -> None:
        # 1. Best-effort writer drops overflow cleanly without blocking caller or OOM
        be_writer = _MemoryDelayWriter(name="best_effort", delay_s=0.0, backpressure=False)
        mx_be = MultiplexTraceWriter(
            writers=[be_writer],
            batch_size=100,
            flush_interval_ms=5000.0,
            max_queue_size=4,
            dlq=TraceDeadLetterQueue(tmp_path / "be.dlq.jsonl"),
        )
        # Emit directly without starting background task first to deterministically exercise queue bound
        for seq in range(9):
            mx_be._stopping = True  # keep background flusher paused while filling queue manually
            await mx_be.emit(
                RunStarted(run_id="q_be", seq=seq, ts=1.0, task="overflow", budgets=Budgets())
            )
        mx_be._stopping = False
        snap_be = mx_be.metrics_snapshot()
        assert snap_be["pending_buffer_size"] == 4
        assert snap_be["dropped_events"] == 5

        # 2. Backpressure-enabled writer yields/waits for space before dropping
        bp_writer = _MemoryDelayWriter(name="bp_sink", delay_s=0.02, backpressure=True)
        mx_bp = MultiplexTraceWriter(
            writers=[bp_writer],
            batch_size=3,
            flush_interval_ms=25.0,
            max_queue_size=3,
            backpressure_timeout_ms=150.0,
        )
        await mx_bp.initialize()
        for seq in range(6):
            await mx_bp.emit(
                RunStarted(run_id="q_bp", seq=seq, ts=1.0, task="bp", budgets=Budgets())
            )
        await mx_bp.shutdown(timeout_ms=500.0)
        assert mx_bp.backpressure_events >= 1
        assert len(bp_writer.emitted) == 6
        assert mx_bp.dropped_events == 0

    anyio.run(_run)


def test_graceful_shutdown_timeout_never_hangs(tmp_path: Path) -> None:
    """Slow/hung writer on shutdown honors timeout_ms and logs dropped pending events."""

    async def _run() -> None:
        dlq = TraceDeadLetterQueue(tmp_path / "hung_dlq.jsonl")
        hung = _MemoryDelayWriter(name="hung_s3", delay_s=5.0)
        mx = MultiplexTraceWriter(
            writers=[hung],
            batch_size=50,
            flush_interval_ms=5000.0,
            writer_timeout_ms=5000.0,  # let shutdown timeout govern
            shutdown_timeout_ms=80.0,
            dlq=dlq,
        )
        for seq in range(4):
            await mx.emit(
                RunStarted(run_id="hung_run", seq=seq, ts=1.0, task="hung", budgets=Budgets())
            )
        t0 = time.perf_counter()
        await mx.shutdown(timeout_ms=80.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 1000.0
        assert mx.dropped_events >= 4
        assert dlq.pending_count() >= 4

    anyio.run(_run)


def test_trace_span_context_manager_ok_error_and_standalone(tmp_path: Path) -> None:
    """`async with harness.trace_span(...)` captures latency, attributes, & outcome cleanly."""

    async def _run() -> None:
        trace_dir = tmp_path / "span_traces"
        mx_writer = _MemoryDelayWriter(name="span_sink")
        h = Harness(trace_dir=trace_dir)

        async with h.session(task="span test", run_id="span_run_1") as s:
            async with h.trace_span("tool.fetch_data", attributes={"source": "duckdb"}) as sp:
                await anyio.sleep(0.015)
                sp.set_attribute("rows", 42)

            assert sp.outcome == "ok"
            assert sp.latency_ms >= 5.0
            assert sp.event is not None and sp.event.attributes == {"source": "duckdb", "rows": 42}

            with pytest.raises(ValueError, match="boom"):
                async with s.trace_span("tool.fail_op", attributes={"retryable": False}) as err_sp:
                    raise ValueError("boom")

            assert err_sp.outcome == "error"
            assert err_sp.error == "ValueError: boom"

        events = read_trace(trace_dir / "span_run_1.jsonl")
        spans = [e for e in events if isinstance(e, TraceSpanCompleted)]
        assert len(spans) == 2
        assert spans[0].span_name == "tool.fetch_data" and spans[0].outcome == "ok"
        assert spans[0].attributes["rows"] == 42
        assert spans[1].span_name == "tool.fail_op" and spans[1].outcome == "error"
        assert spans[1].status if hasattr(spans[1], "status") else True
        assert spans[1].error == "ValueError: boom"

        # Standalone harness.trace_span() outside session records spans onto harness & multiplexer
        mx = MultiplexTraceWriter(writers=[mx_writer], batch_size=1, flush_interval_ms=20.0)
        from harness.plugins.config import HarnessPluginsYAMLConfig, PluginManager

        pm = PluginManager(HarnessPluginsYAMLConfig())
        pm.trace_multiplexer = mx
        h2 = Harness(plugin_manager=pm, trace_flush_interval_ms=20.0)
        async with h2.trace_span("bg.sync", attributes={"shard": 1}):
            await anyio.sleep(0.005)
        await mx.shutdown()
        assert len(h2.recorded_spans) == 1
        assert h2.recorded_spans[0].span_name == "bg.sync"
        assert len(mx_writer.emitted) == 1

    anyio.run(_run)
