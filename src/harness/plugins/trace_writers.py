"""Multiplexing Trace Writer Plugins (`jsonl`, `s3`, `datadog`, `cloudflare_logpush`, `loki`, `kafka`, `webhook`)."""
from __future__ import annotations

import asyncio
import contextlib
import functools
import gzip
import importlib
import inspect
import json
import logging
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio

from harness.plugins.base import Plugin, PluginType
from harness.providers.registry import HttpJsonClient, StdlibHttpJsonClient
from harness.trace.events import Event
from harness.trace.writer import AsyncJsonlSink, TraceDeadLetterQueue, TraceSink, _safe_json_line

if TYPE_CHECKING:
    from harness.studio.observability import HarnessMetrics

_TRACE_LOG = logging.getLogger("harness.trace.stream")


def _sample_percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 3)


class TraceWriterPlugin(Plugin, ABC):
    """Abstract base class for trace event writer plugins."""

    plugin_type: PluginType = PluginType.TRACE_WRITER
    name: str = "trace_writer"
    backpressure: bool = False
    write_timeout_ms: float | None = None

    def __init__(
        self,
        *,
        name: str | None = None,
        version: str | None = None,
        dependencies: Sequence[str] | None = None,
        enabled: bool = True,
        priority: int | None = None,
        backpressure: bool = False,
        write_timeout_ms: float | None = None,
    ) -> None:
        super().__init__(
            name=name,
            version=version,
            dependencies=dependencies,
            enabled=enabled,
            priority=priority,
        )
        self.backpressure = backpressure
        self.write_timeout_ms = write_timeout_ms

    @abstractmethod
    async def emit(self, event: Event) -> None:
        """Buffer or write a single trace `Event`."""

    @abstractmethod
    async def flush(self) -> None:
        """Flush buffered events to the backing destination."""


class JsonlTraceWriterPlugin(TraceWriterPlugin):
    """Default local JSONL writer preserving per-run traces + dead letter fallback."""

    name: str = "jsonl"

    def __init__(
        self,
        *,
        trace_dir: str | Path = ".harness/traces",
        fsync: bool = False,
        dlq: TraceDeadLetterQueue | Path | str | None = None,
        name: str = "jsonl",
        enabled: bool = True,
        priority: int = 10,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.trace_dir = Path(trace_dir)
        self.fsync = fsync
        self.dlq = (
            dlq
            if isinstance(dlq, TraceDeadLetterQueue)
            else (
                TraceDeadLetterQueue(dlq)
                if dlq is not None
                else TraceDeadLetterQueue(self.trace_dir / "dlq" / "failed_traces.jsonl")
            )
        )
        self._sinks: dict[str, AsyncJsonlSink] = {}
        self._lock = threading.Lock()

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "trace_dir" in cfg:
            self.trace_dir = Path(str(cfg["trace_dir"]))
        if "fsync" in cfg:
            self.fsync = bool(cfg["fsync"])
        self.trace_dir.mkdir(parents=True, exist_ok=True)

    async def emit(self, event: Event) -> None:
        with self._lock:
            sink = self._sinks.get(event.run_id)
            if sink is None:
                sink = AsyncJsonlSink.for_run(
                    self.trace_dir,
                    event.run_id,
                    fsync=self.fsync,
                    dlq=self.dlq,
                )
                self._sinks[event.run_id] = sink
        sink.write(event)

    async def flush(self) -> None:
        with self._lock:
            sinks = list(self._sinks.values())
        for sink in sinks:
            await sink.aflush()

    async def shutdown(self) -> None:
        with self._lock:
            sinks = list(self._sinks.values())
            self._sinks.clear()
        for sink in sinks:
            await sink.aclose()

    async def health_check(self) -> dict[str, Any]:
        return {
            "status": "healthy" if self.dlq.pending_count() == 0 else "degraded",
            "writer": self.name,
            "trace_dir": str(self.trace_dir),
            "dlq_pending": self.dlq.pending_count(),
        }


S3PutFn = Callable[[str, str, bytes], Any]


class S3TraceWriterPlugin(TraceWriterPlugin):
    """Date-partitioned compressed JSONL trace archival writer for S3-compatible buckets."""

    name: str = "s3"

    def __init__(
        self,
        *,
        bucket: str = "harness-traces",
        prefix: str = "traces",
        compress: bool = True,
        put_object_fn: S3PutFn | None = None,
        name: str = "s3",
        enabled: bool = True,
        priority: int = 20,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.compress = compress
        self._put_fn = put_object_fn
        self._boto_client: Any = None
        self._buffer: list[Event] = []
        self.uploaded_keys: list[str] = []

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "bucket" in cfg:
            self.bucket = str(cfg["bucket"])
        if "prefix" in cfg:
            self.prefix = str(cfg["prefix"]).strip("/")
        if "compress" in cfg:
            self.compress = bool(cfg["compress"])
        if self._put_fn is None:
            try:
                boto3 = importlib.import_module("boto3")
                self._boto_client = boto3.client("s3")
            except ImportError:
                self._boto_client = None

    async def emit(self, event: Event) -> None:
        self._buffer.append(event)

    async def flush(self) -> None:
        if not self._buffer:
            return
        batch = list(self._buffer)
        self._buffer.clear()
        date_part = datetime.now(UTC).strftime("%Y/%m/%d")
        ext = "jsonl.gz" if self.compress else "jsonl"
        key = f"{self.prefix}/{date_part}/{batch[0].run_id}_{uuid.uuid4().hex[:8]}.{ext}"
        raw_bytes = ("\n".join(_safe_json_line(ev) for ev in batch) + "\n").encode("utf-8")
        payload = gzip.compress(raw_bytes) if self.compress else raw_bytes

        if self._put_fn is not None:
            res = self._put_fn(self.bucket, key, payload)
            if inspect.isawaitable(res):
                await res
        elif self._boto_client is not None:
            await anyio.to_thread.run_sync(
                functools.partial(
                    self._boto_client.put_object,
                    Bucket=self.bucket,
                    Key=key,
                    Body=payload,
                )
            )
        else:
            raise RuntimeError("S3TraceWriterPlugin requires boto3 or put_object_fn")
        self.uploaded_keys.append(key)

    async def shutdown(self) -> None:
        await self.flush()
        self._boto_client = None

    async def health_check(self) -> dict[str, Any]:
        ready = self._put_fn is not None or self._boto_client is not None
        return {
            "status": "healthy" if ready else "degraded",
            "writer": self.name,
            "bucket": self.bucket,
            "buffered": len(self._buffer),
        }


class _HttpBatchTraceWriterPlugin(TraceWriterPlugin):
    """Shared async HTTP batching trace writer base (Datadog, Cloudflare, Loki, Webhook)."""

    def __init__(
        self,
        *,
        name: str,
        endpoint: str,
        headers: dict[str, str] | None = None,
        http_client: HttpJsonClient | None = None,
        timeout_s: float = 5.0,
        enabled: bool = True,
        priority: int = 30,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.endpoint = endpoint
        self.headers: dict[str, str] = dict(headers or {})
        self.timeout_s = timeout_s
        self._http_client: HttpJsonClient = http_client or StdlibHttpJsonClient()
        self._buffer: list[Event] = []
        self.delivered_batches: int = 0

    def _build_payload(self, batch: list[Event]) -> dict[str, Any]:
        return {"events": [json.loads(_safe_json_line(ev)) for ev in batch]}

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        await self.reconfigure(config)

    async def reconfigure(self, config: dict[str, Any] | None = None) -> bool:
        cfg = config or {}
        if "endpoint" in cfg:
            self.endpoint = str(cfg["endpoint"])
        if "headers" in cfg and isinstance(cfg["headers"], dict):
            self.headers = {str(k): str(v) for k, v in cfg["headers"].items()}
        if "timeout_s" in cfg:
            self.timeout_s = max(0.1, float(cfg["timeout_s"]))
        self._config = dict(cfg)
        return True

    async def emit(self, event: Event) -> None:
        self._buffer.append(event)

    async def flush(self) -> None:
        if not self._buffer:
            return
        if not self.endpoint:
            raise RuntimeError(f"{self.name} writer requires non-empty endpoint URL")
        batch = list(self._buffer)
        self._buffer.clear()
        payload = self._build_payload(batch)
        await self._http_client.post_json(
            self.endpoint,
            headers=self.headers,
            payload=payload,
            timeout_s=self.timeout_s,
        )
        self.delivered_batches += 1

    async def shutdown(self) -> None:
        await self.flush()

    async def health_check(self) -> dict[str, Any]:
        return {
            "status": "healthy" if bool(self.endpoint) else "degraded",
            "writer": self.name,
            "endpoint": self.endpoint,
            "delivered_batches": self.delivered_batches,
        }


class DatadogTraceWriterPlugin(_HttpBatchTraceWriterPlugin):
    """Ships harness trace events to Datadog HTTP logs/APM intake."""

    def __init__(
        self,
        *,
        endpoint: str = "https://http-intake.logs.datadoghq.com/api/v2/logs",
        api_key: str = "",
        service: str = "agent-harness",
        http_client: HttpJsonClient | None = None,
        name: str = "datadog",
        enabled: bool = True,
        priority: int = 30,
    ) -> None:
        headers = {"DD-API-KEY": api_key} if api_key else {}
        super().__init__(
            name=name,
            endpoint=endpoint,
            headers=headers,
            http_client=http_client,
            enabled=enabled,
            priority=priority,
        )
        self.service = service

    async def reconfigure(self, config: dict[str, Any] | None = None) -> bool:
        await super().reconfigure(config)
        cfg = config or {}
        if "api_key" in cfg:
            self.headers["DD-API-KEY"] = str(cfg["api_key"])
        if "service" in cfg:
            self.service = str(cfg["service"])
        return True

    def _build_payload(self, batch: list[Event]) -> dict[str, Any]:
        return {
            "ddsource": "agent-harness",
            "service": self.service,
            "logs": [json.loads(_safe_json_line(ev)) for ev in batch],
        }


class CloudflareLogpushTraceWriterPlugin(_HttpBatchTraceWriterPlugin):
    """Ships harness trace batches to Cloudflare Logpush / Workers log ingest endpoint."""

    def __init__(
        self,
        *,
        endpoint: str = "",
        bearer_token: str = "",
        http_client: HttpJsonClient | None = None,
        name: str = "cloudflare_logpush",
        enabled: bool = True,
        priority: int = 35,
    ) -> None:
        headers = {"Authorization": f"Bearer {bearer_token}"} if bearer_token else {}
        super().__init__(
            name=name,
            endpoint=endpoint,
            headers=headers,
            http_client=http_client,
            enabled=enabled,
            priority=priority,
        )


class LokiTraceWriterPlugin(_HttpBatchTraceWriterPlugin):
    """Ships harness trace streams to Grafana Loki (`/loki/api/v1/push`)."""

    def __init__(
        self,
        *,
        endpoint: str = "http://localhost:3100/loki/api/v1/push",
        labels: dict[str, str] | None = None,
        http_client: HttpJsonClient | None = None,
        name: str = "loki",
        enabled: bool = True,
        priority: int = 40,
    ) -> None:
        super().__init__(
            name=name,
            endpoint=endpoint,
            http_client=http_client,
            enabled=enabled,
            priority=priority,
        )
        self.labels = dict(labels or {"app": "agent-harness"})

    def _build_payload(self, batch: list[Event]) -> dict[str, Any]:
        values = [[str(int(ev.ts * 1_000_000_000)), _safe_json_line(ev)] for ev in batch]
        return {"streams": [{"stream": self.labels, "values": values}]}


class WebhookTraceWriterPlugin(_HttpBatchTraceWriterPlugin):
    """Ships harness trace batches to any custom HTTP webhook endpoint."""

    def __init__(
        self,
        *,
        endpoint: str = "",
        headers: dict[str, str] | None = None,
        http_client: HttpJsonClient | None = None,
        name: str = "webhook",
        enabled: bool = True,
        priority: int = 50,
    ) -> None:
        super().__init__(
            name=name,
            endpoint=endpoint,
            headers=headers,
            http_client=http_client,
            enabled=enabled,
            priority=priority,
        )


KafkaSendFn = Callable[[str, bytes], Any]


class KafkaTraceWriterPlugin(TraceWriterPlugin):
    """Publishes harness trace events onto a Kafka topic."""

    name: str = "kafka"

    def __init__(
        self,
        *,
        topic: str = "agent-harness-traces",
        bootstrap_servers: str = "localhost:9092",
        send_fn: KafkaSendFn | None = None,
        name: str = "kafka",
        enabled: bool = True,
        priority: int = 45,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.topic = topic
        self.bootstrap_servers = bootstrap_servers
        self._send_fn = send_fn
        self._producer: Any = None
        self._buffer: list[Event] = []
        self.published_count: int = 0

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "topic" in cfg:
            self.topic = str(cfg["topic"])
        if "bootstrap_servers" in cfg:
            self.bootstrap_servers = str(cfg["bootstrap_servers"])
        if self._send_fn is None:
            try:
                kafka_mod = importlib.import_module("kafka")
                self._producer = kafka_mod.KafkaProducer(
                    bootstrap_servers=self.bootstrap_servers.split(",")
                )
            except ImportError:
                self._producer = None

    async def emit(self, event: Event) -> None:
        self._buffer.append(event)

    async def flush(self) -> None:
        if not self._buffer:
            return
        batch = list(self._buffer)
        self._buffer.clear()
        for ev in batch:
            raw = _safe_json_line(ev).encode("utf-8")
            if self._send_fn is not None:
                res = self._send_fn(self.topic, raw)
                if inspect.isawaitable(res):
                    await res
            elif self._producer is not None:
                self._producer.send(self.topic, raw)
            else:
                raise RuntimeError("KafkaTraceWriterPlugin requires kafka-python or send_fn")
            self.published_count += 1
        if self._producer is not None:
            await anyio.to_thread.run_sync(self._producer.flush)

    async def shutdown(self) -> None:
        await self.flush()
        if self._producer is not None:
            close_fn = getattr(self._producer, "close", None)
            if callable(close_fn):
                close_fn()
            self._producer = None

    async def health_check(self) -> dict[str, Any]:
        ready = self._send_fn is not None or self._producer is not None
        return {
            "status": "healthy" if ready else "degraded",
            "writer": self.name,
            "topic": self.topic,
            "published_count": self.published_count,
        }


class _MultiplexTraceSinkBridge:
    """Thread/async adapter implementing `TraceSink` backed by `MultiplexTraceWriter`."""

    def __init__(self, multiplex: MultiplexTraceWriter) -> None:
        self._multiplex = multiplex

    def write(self, event: Event) -> None:
        self._multiplex.enqueue_sync(event)

    def close(self) -> None:
        self._multiplex.flush_and_close_sync()

    async def aclose(self) -> None:
        await self._multiplex.shutdown()


class MultiplexTraceWriter(TraceWriterPlugin):
    """Stream-native async buffered multiplexer across parallel child `TraceWriterPlugin`s."""

    name: str = "multiplex"

    def __init__(
        self,
        writers: Sequence[TraceWriterPlugin] = (),
        *,
        batch_size: int = 100,
        flush_interval_ms: float = 500.0,
        max_queue_size: int = 1000,
        writer_timeout_ms: float = 2000.0,
        shutdown_timeout_ms: float = 2000.0,
        backpressure_timeout_ms: float = 250.0,
        dlq: TraceDeadLetterQueue | None = None,
        metrics: HarnessMetrics | None = None,
        name: str = "multiplex",
        enabled: bool = True,
        priority: int = 1,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.writers: list[TraceWriterPlugin] = list(writers)
        self.batch_size = max(1, int(batch_size))
        self.flush_interval_ms = max(10.0, float(flush_interval_ms))
        self.max_queue_size = max(1, int(max_queue_size))
        self.writer_timeout_ms = max(10.0, float(writer_timeout_ms))
        self.shutdown_timeout_ms = max(10.0, float(shutdown_timeout_ms))
        self.backpressure_timeout_ms = max(1.0, float(backpressure_timeout_ms))
        self.dlq = dlq
        self._metrics = metrics
        self._buffer: deque[Event] = deque()
        self._lock = threading.Lock()
        self._last_flush_monotonic = time.monotonic()
        self.writer_errors: dict[str, str] = {}

        # Stream metrics
        self.events_buffered: int = 0
        self.flush_count: int = 0
        self.writer_failures: int = 0
        self.dropped_events: int = 0
        self.backpressure_events: int = 0
        self._flush_latencies_ms: deque[float] = deque(maxlen=256)
        self._last_flush_latency_ms: float = 0.0

        # Background periodic flusher state (lazily attached to running asyncio loop)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._space_event: asyncio.Event | None = None
        self._flush_task: asyncio.Task[None] | None = None
        self._stopping = False
        self._shutdown_timed_out = False

    def add_writer(self, writer: TraceWriterPlugin) -> None:
        self.writers.append(writer)

    def set_flush_interval(self, flush_interval_ms: float) -> None:
        """Tune periodic background flush cadence (e.g., tighter in prod, looser in dev)."""
        self.flush_interval_ms = max(10.0, float(flush_interval_ms))
        self._signal_wake()

    def as_trace_sink(self) -> TraceSink:
        """Return a non-blocking `TraceSink` bridge for `Session` / `Tracer`."""
        return _MultiplexTraceSinkBridge(self)

    def metrics_snapshot(self) -> dict[str, Any]:
        """Return buffered, flush, latency, failure, & dropped event telemetry."""
        with self._lock:
            samples = list(self._flush_latencies_ms)
            pending = len(self._buffer)
        return {
            "events_buffered": self.events_buffered,
            "flush_count": self.flush_count,
            "flush_latency_ms": {
                "last": round(self._last_flush_latency_ms, 3),
                "p50": _sample_percentile(samples, 50.0),
                "p95": _sample_percentile(samples, 95.0),
                "max": round(max(samples), 3) if samples else 0.0,
            },
            "writer_failures": self.writer_failures,
            "dropped_events": self.dropped_events,
            "backpressure_events": self.backpressure_events,
            "pending_buffer_size": pending,
        }

    def _has_backpressure_writer(self) -> bool:
        return any(w.enabled and w.backpressure for w in self.writers)

    def _ensure_background_flusher(self) -> bool:
        if self._stopping:
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        if self._flush_task is not None and not self._flush_task.done() and self._loop is loop:
            return True
        self._loop = loop
        self._wake_event = asyncio.Event()
        self._space_event = asyncio.Event()
        self._space_event.set()
        self._flush_task = loop.create_task(self._periodic_flush_loop())
        return True

    def _signal_wake(self) -> None:
        loop = self._loop
        wake = self._wake_event
        if loop is None or wake is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            if threading.current_thread() is threading.main_thread():
                wake.set()
            else:
                loop.call_soon_threadsafe(wake.set)

    async def _periodic_flush_loop(self) -> None:
        while not self._stopping:
            wake = self._wake_event
            if wake is not None:
                try:
                    await asyncio.wait_for(
                        wake.wait(), timeout=self.flush_interval_ms / 1000.0
                    )
                    wake.clear()
                except TimeoutError:
                    pass
            else:
                await anyio.sleep(self.flush_interval_ms / 1000.0)
            if self._stopping:
                break
            await self.flush()
            if self._space_event is not None:
                with self._lock:
                    if len(self._buffer) < self.max_queue_size:
                        self._space_event.set()
        if not self._shutdown_timed_out:
            await self.flush()

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "batch_size" in cfg:
            self.batch_size = max(1, int(cfg["batch_size"]))
        if "flush_interval_ms" in cfg:
            self.flush_interval_ms = max(10.0, float(cfg["flush_interval_ms"]))
        if "max_queue_size" in cfg:
            self.max_queue_size = max(1, int(cfg["max_queue_size"]))
        if "writer_timeout_ms" in cfg:
            self.writer_timeout_ms = max(10.0, float(cfg["writer_timeout_ms"]))
        if "shutdown_timeout_ms" in cfg:
            self.shutdown_timeout_ms = max(10.0, float(cfg["shutdown_timeout_ms"]))
        self._stopping = False
        for writer in self.writers:
            if writer.enabled:
                await writer.initialize(writer._config)
        self._ensure_background_flusher()

    def _buffer_append_locked(self, event: Event) -> tuple[bool, int, bool]:
        """Append under `self._lock`, enforcing `max_queue_size`; returns `(should_wake, pending, dropped)`."""
        dropped = False
        if len(self._buffer) >= self.max_queue_size:
            victim = self._buffer.popleft()
            self.dropped_events += 1
            dropped = True
            _TRACE_LOG.warning(
                "Trace buffer overflow (max_queue_size=%d); dropped run_id=%s seq=%s",
                self.max_queue_size,
                victim.run_id,
                victim.seq,
            )
            if self.dlq is not None:
                self.dlq.record(victim, error="trace buffer overflow (dropped)")
        self._buffer.append(event.model_copy(deep=True))
        self.events_buffered += 1
        pending = len(self._buffer)
        should_wake = (
            pending >= self.batch_size
            or (time.monotonic() - self._last_flush_monotonic) * 1000.0 >= self.flush_interval_ms
        )
        return should_wake, pending, dropped

    def enqueue_sync(self, event: Event) -> None:
        """Non-blocking enqueue used inside active event loops; sync fallback outside loops."""
        has_loop = self._ensure_background_flusher()
        with self._lock:
            should_wake, pending, dropped = self._buffer_append_locked(event)
        if self._metrics is not None:
            self._metrics.record_trace_buffer(events=1, pending=pending, dropped=1 if dropped else 0)
        if has_loop:
            if should_wake:
                self._signal_wake()
            return
        if should_wake:
            asyncio.run(self.flush())

    def flush_and_close_sync(self) -> None:
        try:
            asyncio.get_running_loop()
            self._signal_wake()
        except RuntimeError:
            asyncio.run(self.shutdown())

    async def emit(self, event: Event) -> None:
        """Enqueue a trace event asynchronously without blocking on slow sinks."""
        self._ensure_background_flusher()
        if len(self._buffer) >= self.max_queue_size and self._has_backpressure_writer():
            self.backpressure_events += 1
            self._signal_wake()
            if self._space_event is not None:
                self._space_event.clear()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        self._space_event.wait(),
                        timeout=self.backpressure_timeout_ms / 1000.0,
                    )

        with self._lock:
            should_wake, pending, dropped = self._buffer_append_locked(event)
            if pending >= self.max_queue_size and self._space_event is not None:
                self._space_event.clear()
        if self._metrics is not None:
            self._metrics.record_trace_buffer(events=1, pending=pending, dropped=1 if dropped else 0)
        if should_wake:
            if self._flush_task is not None and not self._flush_task.done():
                self._signal_wake()
            else:
                await self.flush()

    async def flush(self) -> None:
        with self._lock:
            if not self._buffer:
                if self._space_event is not None:
                    self._space_event.set()
                return
            batch = list(self._buffer)
            self._buffer.clear()
            self._last_flush_monotonic = time.monotonic()

        active_writers = [w for w in self.writers if w.enabled]
        if not active_writers:
            return

        t0 = time.monotonic()
        cycle_failures = 0

        async def _dispatch_one(writer: TraceWriterPlugin) -> None:
            nonlocal cycle_failures
            w_timeout_s = max(
                0.01, (writer.write_timeout_ms or self.writer_timeout_ms) / 1000.0
            )
            try:
                with anyio.fail_after(w_timeout_s):
                    for ev in batch:
                        await writer.emit(ev)
                    await writer.flush()
                self.writer_errors.pop(writer.name, None)
            except Exception as exc:  # noqa: BLE001 - slow or failed writers never block loop
                cycle_failures += 1
                self.writer_failures += 1
                self.writer_errors[writer.name] = f"{type(exc).__name__}: {exc}"
                if self.dlq is not None:
                    for ev in batch:
                        self.dlq.record(ev, error=f"{writer.name}: {exc}")

        try:
            async with anyio.create_task_group() as tg:
                for writer in active_writers:
                    tg.start_soon(_dispatch_one, writer)
        except anyio.get_cancelled_exc_class():
            if self._stopping or self._shutdown_timed_out:
                self.dropped_events += len(batch)
                if self.dlq is not None:
                    for ev in batch:
                        self.dlq.record(ev, error="flush cancelled on shutdown timeout")
            raise
        finally:
            if self._space_event is not None:
                with self._lock:
                    if len(self._buffer) < self.max_queue_size:
                        self._space_event.set()

        dt_ms = max(0.0, (time.monotonic() - t0) * 1000.0)
        self.flush_count += 1
        self._last_flush_latency_ms = dt_ms
        self._flush_latencies_ms.append(dt_ms)
        if self._metrics is not None:
            with self._lock:
                pending_after = len(self._buffer)
            self._metrics.record_trace_flush(
                duration_ms=dt_ms,
                writer_failures=cycle_failures,
                dropped=0,
                pending=pending_after,
            )

    async def shutdown(self, *, timeout_ms: float | None = None) -> None:
        """Stop background periodic flusher cleanly and run final flush within timeout budget."""
        eff_timeout_s = max(
            0.05,
            (timeout_ms if timeout_ms is not None else self.shutdown_timeout_ms) / 1000.0,
        )
        self._stopping = True
        self._shutdown_timed_out = False
        self._signal_wake()
        task = self._flush_task
        self._flush_task = None
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(task, timeout=eff_timeout_s)
            except TimeoutError:
                self._shutdown_timed_out = True
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

        timed_out = self._shutdown_timed_out
        if not timed_out:
            self._shutdown_timed_out = True
            try:
                with anyio.fail_after(eff_timeout_s):
                    await self.flush()
                self._shutdown_timed_out = False
            except TimeoutError:
                timed_out = True

        if timed_out:
            with self._lock:
                pending = len(self._buffer)
                leftover = list(self._buffer)
                self._buffer.clear()
            if pending:
                self.dropped_events += pending
            _TRACE_LOG.warning(
                "Trace shutdown flush timed out after %.1fms (total dropped=%d)",
                eff_timeout_s * 1000.0,
                self.dropped_events,
            )
            if self.dlq is not None:
                for ev in leftover:
                    self.dlq.record(ev, error="shutdown flush timeout")
            if self._metrics is not None:
                self._metrics.record_trace_flush(
                    duration_ms=eff_timeout_s * 1000.0,
                    writer_failures=1,
                    dropped=pending,
                    pending=0,
                )

        if not timed_out:
            with self._lock:
                rem = list(self._buffer)
                self._buffer.clear()
            if rem:
                self.dropped_events += len(rem)

        for writer in self.writers:
            with anyio.move_on_after(eff_timeout_s):
                with contextlib.suppress(Exception):
                    await writer.shutdown()

    async def health_check(self) -> dict[str, Any]:
        sub: dict[str, Any] = {}
        overall = "healthy"
        for writer in self.writers:
            res = await writer.health_check()
            sub[writer.name] = res
            if writer.name in self.writer_errors or res.get("status") != "healthy":
                overall = "degraded"
        return {
            "status": overall,
            "writer": self.name,
            "buffered": len(self._buffer),
            "writer_errors": dict(self.writer_errors),
            "metrics": self.metrics_snapshot(),
            "writers": sub,
        }


__all__ = [
    "CloudflareLogpushTraceWriterPlugin",
    "DatadogTraceWriterPlugin",
    "JsonlTraceWriterPlugin",
    "KafkaSendFn",
    "KafkaTraceWriterPlugin",
    "LokiTraceWriterPlugin",
    "MultiplexTraceWriter",
    "S3PutFn",
    "S3TraceWriterPlugin",
    "TraceWriterPlugin",
    "WebhookTraceWriterPlugin",
]
