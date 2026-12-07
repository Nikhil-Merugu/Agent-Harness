"""Prometheus metrics & optional OpenTelemetry instrumentation for `agent-harness`."""
from __future__ import annotations

import importlib
import math
import threading
from collections import deque
from collections.abc import Sequence
from typing import Any

from harness.core.models import Frozen

SESSION_DURATION_BUCKETS_MS: tuple[float, ...] = (
    1.0,
    2.5,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
)


def _escape_prom_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _compute_percentiles(samples: Sequence[float]) -> dict[str, float | int]:
    if not samples:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    ordered = sorted(samples)
    n = len(ordered)

    def _pct(p: float) -> float:
        idx = max(0, min(n - 1, math.ceil(p * n) - 1))
        return round(float(ordered[idx]), 3)

    return {
        "count": n,
        "p50": _pct(0.50),
        "p95": _pct(0.95),
        "p99": _pct(0.99),
    }


def _render_histogram(
    lines: list[str],
    *,
    name: str,
    help_text: str,
    buckets: tuple[float, ...],
    bucket_counts: list[int],
    total_count: int,
    total_sum: float,
    percentiles: dict[str, float | int],
) -> None:
    lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} histogram")
    for bound, cnt in zip(buckets, bucket_counts, strict=True):
        le = int(bound) if float(bound).is_integer() else bound
        lines.append(f'{name}_bucket{{le="{le}"}} {cnt}')
    lines.append(f'{name}_bucket{{le="+Inf"}} {total_count}')
    lines.append(f"{name}_sum {total_sum:.3f}")
    lines.append(f"{name}_count {total_count}")
    for q in ("p50", "p95", "p99"):
        q_name = f"{name.removesuffix('_ms')}_{q}_ms"
        lines.append(f"# TYPE {q_name} gauge")
        lines.append(f"{q_name} {float(percentiles[q]):.3f}")


class HarnessMetrics:
    """Thread-safe zero-dependency Prometheus & percentile telemetry collector."""

    def __init__(self, *, max_samples: int = 2048) -> None:
        self._lock = threading.Lock()
        self._session_buckets = [0] * len(SESSION_DURATION_BUCKETS_MS)
        self._session_count = 0
        self._session_sum_ms = 0.0
        self._session_samples: deque[float] = deque(maxlen=max_samples)

        self._http_buckets = [0] * len(SESSION_DURATION_BUCKETS_MS)
        self._http_count = 0
        self._http_sum_ms = 0.0
        self._http_samples: deque[float] = deque(maxlen=max_samples)
        self._http_requests: dict[tuple[str, str], int] = {}

        self._tool_calls: dict[tuple[str, str], int] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._breaker_trips: dict[str, int] = {}
        self._taint_blocks = 0

    def record_session_duration(self, duration_ms: float) -> None:
        val = max(0.0, float(duration_ms))
        with self._lock:
            self._session_count += 1
            self._session_sum_ms += val
            self._session_samples.append(val)
            for idx, bound in enumerate(SESSION_DURATION_BUCKETS_MS):
                if val <= bound:
                    self._session_buckets[idx] += 1

    def record_tool_call(self, *, tool: str, outcome: str) -> None:
        key = (tool, outcome)
        with self._lock:
            self._tool_calls[key] = self._tool_calls.get(key, 0) + 1

    def record_cache_lookup(self, *, hit: bool) -> None:
        with self._lock:
            if hit:
                self._cache_hits += 1
            else:
                self._cache_misses += 1

    def record_breaker_trip(self, tool: str) -> None:
        with self._lock:
            self._breaker_trips[tool] = self._breaker_trips.get(tool, 0) + 1

    def record_taint_block(self) -> None:
        with self._lock:
            self._taint_blocks += 1

    def record_http_request(self, *, route: str, status_code: int, duration_ms: float) -> None:
        val = max(0.0, float(duration_ms))
        key = (route, str(status_code))
        with self._lock:
            self._http_requests[key] = self._http_requests.get(key, 0) + 1
            self._http_count += 1
            self._http_sum_ms += val
            self._http_samples.append(val)
            for idx, bound in enumerate(SESSION_DURATION_BUCKETS_MS):
                if val <= bound:
                    self._http_buckets[idx] += 1

    def cache_hit_rate(self) -> float:
        with self._lock:
            total = self._cache_hits + self._cache_misses
            return round(self._cache_hits / total, 6) if total > 0 else 0.0

    def snapshot(self) -> dict[str, Any]:
        """Return JSON telemetry summary including percentile latencies & error rates."""
        with self._lock:
            sess_pct = _compute_percentiles(list(self._session_samples))
            http_pct = _compute_percentiles(list(self._http_samples))
            cache_total = self._cache_hits + self._cache_misses
            hit_rate = round(self._cache_hits / cache_total, 6) if cache_total > 0 else 0.0
            http_errors = sum(
                cnt for (_route, code), cnt in self._http_requests.items() if int(code) >= 400
            )
            error_rate = round(http_errors / self._http_count, 6) if self._http_count > 0 else 0.0
            return {
                "harness_session_duration_ms": {
                    **sess_pct,
                    "sum_ms": round(self._session_sum_ms, 3),
                },
                "harness_tool_calls_total": [
                    {"tool": tool, "outcome": outcome, "count": cnt}
                    for (tool, outcome), cnt in sorted(self._tool_calls.items())
                ],
                "harness_cache_hit_rate": hit_rate,
                "harness_cache_lookups": {
                    "hits": self._cache_hits,
                    "misses": self._cache_misses,
                },
                "harness_circuit_breaker_trips": dict(sorted(self._breaker_trips.items())),
                "harness_taint_blocks": self._taint_blocks,
                "http": {
                    **http_pct,
                    "error_count": http_errors,
                    "error_rate": error_rate,
                },
            }

    def render_prometheus(self) -> str:
        """Render Prometheus exposition text (`text/plain; version=0.0.4`)."""
        lines: list[str] = []
        with self._lock:
            sess_pct = _compute_percentiles(list(self._session_samples))
            _render_histogram(
                lines,
                name="harness_session_duration_ms",
                help_text="Session execution duration in milliseconds.",
                buckets=SESSION_DURATION_BUCKETS_MS,
                bucket_counts=list(self._session_buckets),
                total_count=self._session_count,
                total_sum=self._session_sum_ms,
                percentiles=sess_pct,
            )

            lines.append("# HELP harness_tool_calls_total Total guarded tool calls by tool and outcome.")
            lines.append("# TYPE harness_tool_calls_total counter")
            for (tool, outcome), cnt in sorted(self._tool_calls.items()):
                t_lbl = _escape_prom_label(tool)
                o_lbl = _escape_prom_label(outcome)
                lines.append(
                    f'harness_tool_calls_total{{tool="{t_lbl}",outcome="{o_lbl}"}} {cnt}'
                )

            total_cache = self._cache_hits + self._cache_misses
            hit_rate = self._cache_hits / total_cache if total_cache > 0 else 0.0
            lines.append("# HELP harness_cache_hit_rate Cache hit ratio across cacheable tool lookups.")
            lines.append("# TYPE harness_cache_hit_rate gauge")
            lines.append(f"harness_cache_hit_rate {hit_rate:.6f}")

            lines.append("# HELP harness_circuit_breaker_trips Circuit breaker transitions to OPEN by tool.")
            lines.append("# TYPE harness_circuit_breaker_trips counter")
            for tool, cnt in sorted(self._breaker_trips.items()):
                t_lbl = _escape_prom_label(tool)
                lines.append(f'harness_circuit_breaker_trips{{tool="{t_lbl}"}} {cnt}')

            lines.append("# HELP harness_taint_blocks Total privileged writes blocked by taint firewall.")
            lines.append("# TYPE harness_taint_blocks counter")
            lines.append(f"harness_taint_blocks {self._taint_blocks}")

            lines.append("# HELP harness_http_requests_total Studio HTTP requests by route and status code.")
            lines.append("# TYPE harness_http_requests_total counter")
            for (route, code), cnt in sorted(self._http_requests.items()):
                r_lbl = _escape_prom_label(route)
                c_lbl = _escape_prom_label(code)
                lines.append(
                    f'harness_http_requests_total{{route="{r_lbl}",status="{c_lbl}"}} {cnt}'
                )

            http_pct = _compute_percentiles(list(self._http_samples))
            _render_histogram(
                lines,
                name="harness_http_request_duration_ms",
                help_text="Studio API HTTP request duration in milliseconds.",
                buckets=SESSION_DURATION_BUCKETS_MS,
                bucket_counts=list(self._http_buckets),
                total_count=self._http_count,
                total_sum=self._http_sum_ms,
                percentiles=http_pct,
            )

        return "\n".join(lines) + "\n"


class OpenTelemetryConfig(Frozen):
    """Configuration for optional OpenTelemetry tracing & FastAPI/Redis instrumentation."""

    service_name: str = "agent-harness-studio"
    otlp_endpoint: str | None = None
    jaeger_host: str | None = None
    jaeger_port: int = 6831
    instrument_fastapi: bool = True
    instrument_redis: bool = True


class OpenTelemetryStatus(Frozen):
    """Result summary describing active OpenTelemetry instrumentation hooks."""

    enabled: bool
    service_name: str
    fastapi_instrumented: bool = False
    redis_instrumented: bool = False
    exporter: str = "none"
    reason: str = ""


def configure_opentelemetry(
    *,
    app: Any | None = None,
    config: OpenTelemetryConfig | None = None,
) -> OpenTelemetryStatus:
    """Wire OpenTelemetry SDK, optional Jaeger/OTLP exporter, and FastAPI/Redis instrumentors."""
    cfg = config or OpenTelemetryConfig()
    try:
        otel_trace = importlib.import_module("opentelemetry.trace")
        sdk_trace = importlib.import_module("opentelemetry.sdk.trace")
        sdk_export = importlib.import_module("opentelemetry.sdk.trace.export")
        sdk_resources = importlib.import_module("opentelemetry.sdk.resources")
    except ImportError:
        return OpenTelemetryStatus(
            enabled=False,
            service_name=cfg.service_name,
            reason="Install optional extra: pip install 'agent-harness[observability]'",
        )

    resource = sdk_resources.Resource.create({"service.name": cfg.service_name})
    provider = sdk_trace.TracerProvider(resource=resource)
    exporter_name = "none"

    if cfg.jaeger_host:
        try:
            jaeger_mod = importlib.import_module("opentelemetry.exporter.jaeger.thrift")
            exporter = jaeger_mod.JaegerExporter(
                agent_host_name=cfg.jaeger_host,
                agent_port=cfg.jaeger_port,
            )
            provider.add_span_processor(sdk_export.BatchSpanProcessor(exporter))
            exporter_name = f"jaeger://{cfg.jaeger_host}:{cfg.jaeger_port}"
        except ImportError:
            exporter_name = "jaeger_unavailable"
    elif cfg.otlp_endpoint:
        try:
            otlp_mod = importlib.import_module("opentelemetry.exporter.otlp.proto.http.trace_exporter")
            exporter = otlp_mod.OTLPSpanExporter(endpoint=cfg.otlp_endpoint)
            provider.add_span_processor(sdk_export.BatchSpanProcessor(exporter))
            exporter_name = f"otlp://{cfg.otlp_endpoint}"
        except ImportError:
            exporter_name = "otlp_unavailable"

    otel_trace.set_tracer_provider(provider)

    fastapi_ok = False
    if cfg.instrument_fastapi and app is not None:
        try:
            fastapi_inst = importlib.import_module("opentelemetry.instrumentation.fastapi")
            fastapi_inst.FastAPIInstrumentor.instrument_app(app)
            fastapi_ok = True
        except ImportError:
            fastapi_ok = False

    redis_ok = False
    if cfg.instrument_redis:
        try:
            redis_inst = importlib.import_module("opentelemetry.instrumentation.redis")
            redis_inst.RedisInstrumentor().instrument()
            redis_ok = True
        except ImportError:
            redis_ok = False

    return OpenTelemetryStatus(
        enabled=True,
        service_name=cfg.service_name,
        fastapi_instrumented=fastapi_ok,
        redis_instrumented=redis_ok,
        exporter=exporter_name,
    )


__all__ = [
    "SESSION_DURATION_BUCKETS_MS",
    "HarnessMetrics",
    "OpenTelemetryConfig",
    "OpenTelemetryStatus",
    "configure_opentelemetry",
]
