"""Tests for Section 9 resilience: TraceDeadLetterQueue, MCPProxy graceful degradation, & /health."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import anyio

from harness import (
    Budgets,
    Harness,
    MCPProxy,
    MCPProxyPolicy,
    MCPToolDescriptor,
    MCPToolRule,
    MemorySink,
    ReasonCode,
    RunStatus,
    SideEffect,
    SQLiteCache,
    StudioController,
    StudioServer,
    TraceDeadLetterQueue,
    Tracer,
)
from harness.trace.events import RunFinished, RunStarted


async def _http_get_raw(port: int, path: str) -> tuple[int, dict[str, Any]]:
    async with await anyio.connect_tcp("127.0.0.1", port) as stream:
        req = f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
        await stream.send(req.encode("ascii"))
        buf = bytearray()
        while True:
            try:
                chunk = await stream.receive(4096)
            except anyio.EndOfStream:
                break
            if not chunk:
                break
            buf.extend(chunk)
    raw = bytes(buf)
    head, _, body = raw.partition(b"\r\n\r\n")
    status_line = head.decode("latin-1").splitlines()[0]
    code = int(status_line.split(" ", 2)[1])
    return code, dict(json.loads(body.decode("utf-8")))


def test_trace_dlq_preserves_and_replays_failed_events(tmp_path: Path) -> None:
    """Failed primary trace writes (sync/async/diskless) never lose events and replay cleanly."""
    dlq_path = tmp_path / "dlq" / "failed.jsonl"
    dlq = TraceDeadLetterQueue(dlq_path)

    class _FailingSink:
        def write(self, event: Any) -> None:
            raise OSError("simulated disk full")

        def close(self) -> None:
            pass

    tracer = Tracer("run_dlq_1", _FailingSink(), clock=lambda: 10.0, dlq=dlq)
    ev0 = tracer.emit(RunStarted, task="dlq test", budgets=Budgets())
    ev1 = tracer.emit(RunFinished, status=RunStatus.DONE, steps=1, total_tokens=0)

    assert ev0.seq == 0 and ev1.seq == 1
    assert dlq.failed_count == 2
    assert dlq.pending_count() == 2

    recovered = MemorySink()
    replayed = dlq.replay_to_sink(recovered)
    assert replayed == 2
    assert [e.seq for e in recovered.events] == [0, 1]
    assert dlq.pending_count() == 0
    assert not dlq_path.exists()

    # In-memory fallback even when DLQ path points to an unwritable directory
    unwritable = tmp_path / "dir_collision"
    unwritable.mkdir()
    mem_dlq = TraceDeadLetterQueue(unwritable)
    mem_dlq.record(ev0, error=OSError("primary & dlq path unavailable"))
    assert mem_dlq.pending_count() == 1
    assert mem_dlq.entries()[0]["run_id"] == "run_dlq_1"


def test_async_jsonl_sink_drains_failed_batch_to_dlq(tmp_path: Path) -> None:
    """AsyncJsonlSink routes batched & follow-up events to DLQ when background write fails."""
    from harness.trace.writer import AsyncJsonlSink

    dlq_path = tmp_path / "async_dlq.jsonl"
    dlq = TraceDeadLetterQueue(dlq_path)
    trace_file = tmp_path / "async_run.jsonl"

    sink = AsyncJsonlSink(trace_file, batch_size=8, dlq=dlq)

    class _BrokenFile:
        closed = False

        def writelines(self, _lines: list[str]) -> None:
            raise OSError("EIO during background flush")

        def flush(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    sink._fh.close()
    sink._fh = _BrokenFile()  # type: ignore[assignment]

    tracer = Tracer("run_async_dlq", sink, clock=lambda: 1.0)
    tracer.emit(RunStarted, task="async dlq", budgets=Budgets())
    sink.flush()
    tracer.emit(RunFinished, status=RunStatus.DONE, steps=0, total_tokens=0)
    sink.close()

    entries = dlq.entries()
    assert len(entries) == 2
    assert [e["seq"] for e in entries] == [0, 1]


def test_mcp_proxy_graceful_degradation_and_recovery(tmp_path: Path) -> None:
    """Unavailable upstream MCP falls back to registered local handlers & recovers cleanly."""

    class _FlakyUpstream:
        def __init__(self) -> None:
            self.online = False

        async def list_tools(self) -> list[MCPToolDescriptor]:
            if not self.online:
                raise ConnectionRefusedError("upstream MCP offline")
            return [
                MCPToolDescriptor(
                    name="lookup_price",
                    description="Lookup SKU price",
                    input_schema={
                        "type": "object",
                        "properties": {"sku": {"type": "string"}},
                        "required": ["sku"],
                        "additionalProperties": False,
                    },
                ),
                MCPToolDescriptor(
                    name="charge_card",
                    description="Remote only write tool",
                    input_schema={
                        "type": "object",
                        "properties": {"amount": {"type": "number"}},
                        "required": ["amount"],
                        "additionalProperties": False,
                    },
                ),
            ]

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            if not self.online:
                raise ConnectionRefusedError("upstream MCP offline")
            if name == "lookup_price":
                return {"sku": arguments["sku"], "price": 42.0, "source": "live"}
            return {"charged": arguments["amount"]}

        async def close(self) -> None:
            return None

    async def _run() -> None:
        upstream = _FlakyUpstream()
        policy = MCPProxyPolicy(
            tools={
                "lookup_price": MCPToolRule(
                    side_effect=SideEffect.READ,
                    untrusted=False,
                    input_schema={
                        "type": "object",
                        "properties": {"sku": {"type": "string"}},
                        "required": ["sku"],
                        "additionalProperties": False,
                    },
                ),
                "charge_card": MCPToolRule(
                    side_effect=SideEffect.WRITE,
                    input_schema={
                        "type": "object",
                        "properties": {"amount": {"type": "number"}},
                        "required": ["amount"],
                        "additionalProperties": False,
                    },
                ),
            }
        )
        proxy = MCPProxy(
            upstream=upstream,
            policy=policy,
            fallbacks={"lookup_price": lambda sku: {"sku": sku, "price": 0.0, "source": "fallback"}},
            sync_timeout_s=1.0,
        )
        try:
            listed = await proxy.handle_tools_list(req_id=1)
            assert listed["_meta"]["harness"]["degraded"] is True
            assert listed["_meta"]["harness"]["upstream_status"] == "degraded"

            # Fallback tool works cleanly inside Session guards when upstream is offline
            fb_res = await proxy.handle_tools_call("lookup_price", {"sku": "SKU-9"})
            assert fb_res["isError"] is False
            assert fb_res["structuredContent"]["source"] == "fallback"
            assert proxy.fallback_invocations == 1

            # Tool without fallback surfaces structured TOOL_ERROR without crashing
            no_fb = await proxy.handle_tools_call("charge_card", {"amount": 10.0})
            assert no_fb["isError"] is True
            assert no_fb["_meta"]["harness"]["reason_code"] == ReasonCode.TOOL_ERROR.value
            assert no_fb["_meta"]["harness"]["degraded"] is True

            degraded_health = await proxy.health_check()
            assert degraded_health["status"] == "degraded"
            assert degraded_health["degraded"] is True

            # Upstream comes back online -> health_check + sync recover live route
            upstream.online = True
            recovered_health = await proxy.health_check()
            assert recovered_health["status"] == "healthy"
            assert recovered_health["upstream_status"] == "connected"

            live_res = await proxy.handle_tools_call("lookup_price", {"sku": "SKU-10"})
            assert live_res["isError"] is False
            assert live_res["structuredContent"]["source"] == "live"
        finally:
            await proxy.aclose()

    anyio.run(_run)


def test_studio_health_endpoint_subsystems(tmp_path: Path) -> None:
    """GET /health checks cache, mem0, mcp_proxy, & trace_dlq and returns 200 vs 503."""

    class _DownUpstream:
        async def list_tools(self) -> list[MCPToolDescriptor]:
            raise TimeoutError("mcp probe timed out")

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            raise TimeoutError("mcp offline")

        async def close(self) -> None:
            return None

    async def _run() -> None:
        cache = SQLiteCache(tmp_path / "health_cache.db")
        proxy = MCPProxy(upstream=_DownUpstream(), sync_timeout_s=0.2)
        h = Harness(cache=cache, trace_dir=tmp_path / "traces")
        ctrl = StudioController(
            workspace_dir=tmp_path,
            harness=h,
            mcp_proxy=None,
        )
        server = StudioServer(ctrl, serve_frontend=False)

        async def _check() -> None:
            async with anyio.create_task_group() as tg:
                ready_port: int | None = None
                ready_ev = anyio.Event()

                def _on_ready(_host: str, port: int) -> None:
                    nonlocal ready_port
                    ready_port = port
                    ready_ev.set()

                tg.start_soon(lambda: server.serve(host="127.0.0.1", port=0, on_ready=_on_ready))
                await ready_ev.wait()
                assert ready_port is not None

                # 1. Healthy subsystem probe -> HTTP 200 & status="healthy"
                code, body = await _http_get_raw(ready_port, "/health")
                assert code == 200
                assert body["status"] == "healthy"
                assert body["cache"]["status"] == "healthy"
                assert body["mem0"]["status"] == "healthy"
                assert body["mcp_proxy"]["status"] == "healthy"
                assert body["trace_dlq"]["status"] == "healthy"

                # 2. Inject DLQ failure -> status="degraded" (still 200)
                ctrl.trace_dlq.record(
                    '{"run_id":"r1","seq":0}',
                    error=OSError("disk error"),
                )
                code_deg, body_deg = await _http_get_raw(ready_port, "/health")
                assert code_deg == 200
                assert body_deg["status"] == "degraded"
                assert body_deg["trace_dlq"]["pending_entries"] == 1

                # 3. Unhealthy closed SQLiteCache or unreachable unbacked MCPProxy -> HTTP 503
                ctrl.mcp_proxy = proxy
                await cache.close()
                code_bad, body_bad = await _http_get_raw(ready_port, "/health")
                assert code_bad == 503
                assert body_bad["status"] == "unhealthy"
                assert body_bad["cache"]["status"] == "unhealthy"
                assert body_bad["mcp_proxy"]["status"] == "unhealthy"

                tg.cancel_scope.cancel()

        try:
            await _check()
        finally:
            await proxy.aclose()
            await ctrl.aclose()

    anyio.run(_run)
    assert time.time() > 0
