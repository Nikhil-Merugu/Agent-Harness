"""Prometheus metrics & optional OpenTelemetry instrumentation for `agent-harness`."""
from __future__ import annotations

import importlib
import math
import os
import threading
from collections import defaultdict, deque
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from harness.core.models import Frozen
from harness.telemetry import get_telemetry_collector

COMPONENT_METERS: tuple[str, ...] = (
    "session",
    "tools",
    "guards",
    "cache",
    "providers",
    "taint",
    "cost",
    "trace",
)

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
        self._tool_latencies: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=max_samples)
        )
        self._tool_errors: dict[str, int] = defaultdict(int)
        self._error_types: dict[str, int] = defaultdict(int)
        self._calls_by_outcome: dict[str, int] = defaultdict(int)

        self._guard_checked: dict[str, int] = defaultdict(int)
        self._guard_rejected: dict[str, int] = defaultdict(int)
        self._guard_reasons: dict[tuple[str, str], int] = defaultdict(int)
        self._guard_latencies: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=max_samples)
        )

        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_evictions = 0
        self._cache_hit_latencies: deque[float] = deque(maxlen=max_samples)
        self._cache_miss_latencies: deque[float] = deque(maxlen=max_samples)
        self._cache_backend_latencies: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=max_samples)
        )

        self._provider_model_calls: dict[tuple[str, str, str], int] = defaultdict(int)
        self._total_tokens = 0
        self._cost_by_model: dict[str, float] = defaultdict(float)
        self._cost_by_provider: dict[str, float] = defaultdict(float)
        self._cost_per_session: dict[str, float] = defaultdict(float)

        self._breaker_trips: dict[str, int] = {}
        self._taint_events = 0
        self._taint_blocks = 0
        self._taint_cascades = 0

        self._trace_events_buffered = 0
        self._trace_flush_count = 0
        self._trace_flush_samples: deque[float] = deque(maxlen=max_samples)
        self._trace_flush_sum_ms = 0.0
        self._trace_writer_failures = 0
        self._trace_dropped_events = 0
        self._trace_pending_buffer = 0

        # Register component meters early for OTel SDK bridges when installed
        collector = get_telemetry_collector()
        self._component_meters: dict[str, Any] = {
            comp: collector.get_otel_meter(comp) for comp in COMPONENT_METERS
        }

    def record_session_duration(self, duration_ms: float) -> None:
        val = max(0.0, float(duration_ms))
        with self._lock:
            self._session_count += 1
            self._session_sum_ms += val
            self._session_samples.append(val)
            for idx, bound in enumerate(SESSION_DURATION_BUCKETS_MS):
                if val <= bound:
                    self._session_buckets[idx] += 1

    def record_tool_call(
        self,
        *,
        tool: str,
        outcome: str,
        duration_ms: float | None = None,
        error_type: str | None = None,
    ) -> None:
        key = (tool, outcome)
        norm_outcome = outcome.upper()
        with self._lock:
            self._tool_calls[key] = self._tool_calls.get(key, 0) + 1
            self._calls_by_outcome[norm_outcome] += 1
            if duration_ms is not None:
                self._tool_latencies[tool].append(max(0.0, float(duration_ms)))
            if outcome in {"error", "REJECT", "HALT", "REPAIR", "TAINTED_WRITE_BLOCKED"} or error_type:
                if outcome in {"error", "REJECT", "HALT", "TAINTED_WRITE_BLOCKED"} or norm_outcome == "ERROR":
                    self._tool_errors[tool] += 1
                if error_type:
                    self._error_types[error_type] += 1

    def record_guard_verdict(
        self,
        *,
        guard: str,
        verdict_kind: str,
        reason_code: str | None = None,
        duration_ms: float | None = None,
    ) -> None:
        norm_kind = verdict_kind.upper()
        with self._lock:
            self._guard_checked[guard] += 1
            if duration_ms is not None:
                self._guard_latencies[guard].append(max(0.0, float(duration_ms)))
            if norm_kind != "ALLOW":
                self._guard_rejected[guard] += 1
                if reason_code:
                    self._guard_reasons[(guard, reason_code)] += 1
                    self._error_types[reason_code] += 1

    def record_cache_lookup(
        self,
        *,
        hit: bool,
        backend: str = "default",
        latency_ms: float | None = None,
    ) -> None:
        with self._lock:
            if hit:
                self._cache_hits += 1
                if latency_ms is not None:
                    self._cache_hit_latencies.append(max(0.0, float(latency_ms)))
            else:
                self._cache_misses += 1
                if latency_ms is not None:
                    self._cache_miss_latencies.append(max(0.0, float(latency_ms)))
            if latency_ms is not None:
                self._cache_backend_latencies[backend].append(max(0.0, float(latency_ms)))

    def record_cache_eviction(self, *, count: int = 1, backend: str = "default") -> None:
        del backend
        with self._lock:
            self._cache_evictions += max(0, count)

    def record_model_usage(
        self,
        *,
        provider: str,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float | None = None,
        run_id: str | None = None,
        outcome: str = "ok",
    ) -> None:
        total_tok = max(0, int(input_tokens)) + max(0, int(output_tokens))
        # Deterministic fallback token estimate ($0.002 / 1k tokens) when caller omits explicit cost
        resolved_cost = (
            max(0.0, float(cost_usd))
            if cost_usd is not None
            else (total_tok / 1000.0) * 0.002
        )
        with self._lock:
            self._provider_model_calls[(provider, model, outcome.upper())] += 1
            self._total_tokens += total_tok
            self._cost_by_provider[provider] += resolved_cost
            self._cost_by_model[model] += resolved_cost
            if run_id:
                self._cost_per_session[run_id] += resolved_cost

    def record_breaker_trip(self, tool: str) -> None:
        with self._lock:
            self._breaker_trips[tool] = self._breaker_trips.get(tool, 0) + 1

    def record_taint_event(self) -> None:
        with self._lock:
            self._taint_events += 1

    def record_taint_block(self) -> None:
        with self._lock:
            self._taint_blocks += 1

    def record_taint_cascade(self, *, count: int = 1) -> None:
        with self._lock:
            self._taint_cascades += max(0, count)

    def record_trace_buffer(self, *, events: int = 1, pending: int = 0, dropped: int = 0) -> None:
        with self._lock:
            self._trace_events_buffered += events
            self._trace_pending_buffer = max(0, pending)
            self._trace_dropped_events += max(0, dropped)

    def record_trace_flush(
        self,
        *,
        duration_ms: float,
        writer_failures: int = 0,
        dropped: int = 0,
        pending: int = 0,
    ) -> None:
        val = max(0.0, float(duration_ms))
        with self._lock:
            self._trace_flush_count += 1
            self._trace_flush_sum_ms += val
            self._trace_flush_samples.append(val)
            self._trace_writer_failures += max(0, writer_failures)
            self._trace_dropped_events += max(0, dropped)
            self._trace_pending_buffer = max(0, pending)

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
            eviction_rate = round(self._cache_evictions / cache_total, 6) if cache_total > 0 else 0.0
            avg_hit_ms = (
                round(sum(self._cache_hit_latencies) / len(self._cache_hit_latencies), 3)
                if self._cache_hit_latencies
                else 0.0
            )
            avg_miss_ms = (
                round(sum(self._cache_miss_latencies) / len(self._cache_miss_latencies), 3)
                if self._cache_miss_latencies
                else 0.0
            )
            http_errors = sum(
                cnt for (_route, code), cnt in self._http_requests.items() if int(code) >= 400
            )
            error_rate = round(http_errors / self._http_count, 6) if self._http_count > 0 else 0.0

            tool_totals: dict[str, int] = defaultdict(int)
            for (t_name, _out), cnt in self._tool_calls.items():
                tool_totals[t_name] += cnt
            tool_error_rates = {
                t_name: round(self._tool_errors.get(t_name, 0) / tot, 6)
                for t_name, tot in sorted(tool_totals.items())
                if tot > 0
            }
            guard_summary = {
                g_name: {
                    "checked": checked,
                    "rejected": self._guard_rejected.get(g_name, 0),
                    "rejection_rate": round(self._guard_rejected.get(g_name, 0) / checked, 6)
                    if checked > 0
                    else 0.0,
                    "latency_ms": _compute_percentiles(list(self._guard_latencies.get(g_name, ()))),
                }
                for g_name, checked in sorted(self._guard_checked.items())
            }
            return {
                "harness_session_duration_ms": {
                    **sess_pct,
                    "sum_ms": round(self._session_sum_ms, 3),
                },
                "harness_tool_calls_total": [
                    {"tool": tool, "outcome": outcome, "count": cnt}
                    for (tool, outcome), cnt in sorted(self._tool_calls.items())
                ],
                "calls_by_outcome": dict(sorted(self._calls_by_outcome.items())),
                "tool_latency_ms": {
                    t_name: _compute_percentiles(list(vals))
                    for t_name, vals in sorted(self._tool_latencies.items())
                },
                "calls_by_provider_model": [
                    {"provider": prov, "model": mod, "outcome": out, "count": cnt}
                    for (prov, mod, out), cnt in sorted(self._provider_model_calls.items())
                ],
                "harness_cache_hit_rate": hit_rate,
                "harness_cache_lookups": {
                    "hits": self._cache_hits,
                    "misses": self._cache_misses,
                    "evictions": self._cache_evictions,
                    "eviction_rate": eviction_rate,
                    "avg_hit_latency_ms": avg_hit_ms,
                    "avg_miss_latency_ms": avg_miss_ms,
                },
                "cache_latency_ms": {
                    b_name: _compute_percentiles(list(vals))
                    for b_name, vals in sorted(self._cache_backend_latencies.items())
                },
                "guards": guard_summary,
                "guard_rejections_by_reason": [
                    {"guard": g, "reason_code": r, "count": c}
                    for (g, r), c in sorted(self._guard_reasons.items())
                ],
                "cost": {
                    "total_tokens": self._total_tokens,
                    "by_model": {k: round(v, 6) for k, v in sorted(self._cost_by_model.items())},
                    "by_provider": {k: round(v, 6) for k, v in sorted(self._cost_by_provider.items())},
                    "per_session": {k: round(v, 6) for k, v in sorted(self._cost_per_session.items())},
                },
                "harness_circuit_breaker_trips": dict(sorted(self._breaker_trips.items())),
                "harness_taint_blocks": self._taint_blocks,
                "taint": {
                    "taint_events": self._taint_events,
                    "tainted_writes_blocked": self._taint_blocks,
                    "cascade_count": self._taint_cascades,
                },
                "error_rates": {
                    "by_tool": tool_error_rates,
                    "by_error_type": dict(sorted(self._error_types.items())),
                    "by_guard": {
                        g: info["rejection_rate"] for g, info in guard_summary.items()
                    },
                },
                "trace_stream": {
                    "events_buffered": self._trace_events_buffered,
                    "flush_count": self._trace_flush_count,
                    "flush_latency_ms": _compute_percentiles(list(self._trace_flush_samples)),
                    "writer_failures": self._trace_writer_failures,
                    "dropped_events": self._trace_dropped_events,
                    "pending_buffer_size": self._trace_pending_buffer,
                },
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

            lines.append("# HELP harness_taint_events_total Total untrusted reads tainting sessions.")
            lines.append("# TYPE harness_taint_events_total counter")
            lines.append(f"harness_taint_events_total {self._taint_events}")

            lines.append("# HELP harness_taint_cascades_total Taint cascades propagated into sub-agents.")
            lines.append("# TYPE harness_taint_cascades_total counter")
            lines.append(f"harness_taint_cascades_total {self._taint_cascades}")

            lines.append("# HELP harness_tokens_total Total LLM input and output tokens processed.")
            lines.append("# TYPE harness_tokens_total counter")
            lines.append(f"harness_tokens_total {self._total_tokens}")

            lines.append("# HELP harness_guard_checks_total Guard checks and rejections by guard.")
            lines.append("# TYPE harness_guard_checks_total counter")
            for guard, checked in sorted(self._guard_checked.items()):
                g_lbl = _escape_prom_label(guard)
                rej = self._guard_rejected.get(guard, 0)
                lines.append(f'harness_guard_checks_total{{guard="{g_lbl}",outcome="checked"}} {checked}')
                lines.append(f'harness_guard_checks_total{{guard="{g_lbl}",outcome="rejected"}} {rej}')

            lines.append("# HELP harness_cost_usd_total Accumulated USD spend by provider.")
            lines.append("# TYPE harness_cost_usd_total counter")
            for prov, cost in sorted(self._cost_by_provider.items()):
                p_lbl = _escape_prom_label(prov)
                lines.append(f'harness_cost_usd_total{{provider="{p_lbl}"}} {cost:.6f}')

            lines.append("# HELP harness_trace_events_buffered Total trace events buffered for async streaming.")
            lines.append("# TYPE harness_trace_events_buffered counter")
            lines.append(f"harness_trace_events_buffered {self._trace_events_buffered}")

            lines.append("# HELP harness_trace_flush_count Total async trace multiplexer flushes completed.")
            lines.append("# TYPE harness_trace_flush_count counter")
            lines.append(f"harness_trace_flush_count {self._trace_flush_count}")

            lines.append("# HELP harness_trace_writer_failures Total trace sink write/timeout failures.")
            lines.append("# TYPE harness_trace_writer_failures counter")
            lines.append(f"harness_trace_writer_failures {self._trace_writer_failures}")

            lines.append("# HELP harness_trace_dropped_events Total trace events dropped on overflow or shutdown timeout.")
            lines.append("# TYPE harness_trace_dropped_events counter")
            lines.append(f"harness_trace_dropped_events {self._trace_dropped_events}")

            lines.append("# HELP harness_trace_buffer_size Current pending trace events in multiplexer buffer.")
            lines.append("# TYPE harness_trace_buffer_size gauge")
            lines.append(f"harness_trace_buffer_size {self._trace_pending_buffer}")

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
    """Configuration for vendor-neutral OpenTelemetry tracing, baggage, & exporters."""

    service_name: str = "agent-harness-studio"
    exporter: str = "auto"  # "auto" | "otlp" | "jaeger" | "datadog" | "honeycomb" | "newrelic" | "console" | "none"
    otlp_endpoint: str | None = None
    otlp_headers: dict[str, str] = Field(default_factory=dict)
    jaeger_host: str | None = None
    jaeger_port: int = 6831
    console_stderr: bool = False
    instrument_fastapi: bool = True
    instrument_redis: bool = True

    @classmethod
    def from_env(cls, *, service_name: str | None = None) -> OpenTelemetryConfig:
        """Resolve exporter & endpoint settings from standard `OTEL_*` environment variables."""
        svc = service_name or os.environ.get("OTEL_SERVICE_NAME") or "agent-harness-studio"
        otlp_ep = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or None
        jaeger_host = os.environ.get("OTEL_EXPORTER_JAEGER_AGENT_HOST") or None
        jaeger_port = int(os.environ.get("OTEL_EXPORTER_JAEGER_AGENT_PORT") or "6831")
        raw_exp = (os.environ.get("OTEL_TRACES_EXPORTER") or "auto").strip().lower()
        raw_headers = os.environ.get("OTEL_EXPORTER_OTLP_HEADERS", "")
        headers: dict[str, str] = {}
        for part in raw_headers.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                if k.strip():
                    headers[k.strip()] = v.strip()
        return cls(
            service_name=svc,
            exporter=raw_exp,
            otlp_endpoint=otlp_ep,
            otlp_headers=headers,
            jaeger_host=jaeger_host,
            jaeger_port=jaeger_port,
            console_stderr=raw_exp in {"console", "stderr"},
        )


class OpenTelemetryStatus(Frozen):
    """Result summary describing active OpenTelemetry instrumentation hooks."""

    enabled: bool
    service_name: str
    fastapi_instrumented: bool = False
    redis_instrumented: bool = False
    exporter: str = "none"
    mode: str = "development"
    reason: str = ""


def configure_opentelemetry(
    *,
    app: Any | None = None,
    config: OpenTelemetryConfig | None = None,
) -> OpenTelemetryStatus:
    """Wire OpenTelemetry SDK, optional Jaeger/OTLP/vendor exporters, or dev-mode stderr."""
    cfg = config or OpenTelemetryConfig.from_env()
    collector = get_telemetry_collector()
    collector.service_name = cfg.service_name
    collector.export_to_stderr = bool(
        cfg.console_stderr
        or (cfg.exporter == "auto" and not cfg.otlp_endpoint and not cfg.jaeger_host)
    )

    resolved_otlp = cfg.otlp_endpoint
    if resolved_otlp is None and cfg.exporter == "honeycomb":
        resolved_otlp = "https://api.honeycomb.io/v1/traces"
    elif resolved_otlp is None and cfg.exporter == "newrelic":
        resolved_otlp = "https://otlp.nr-data.net:4318/v1/traces"
    elif resolved_otlp is None and cfg.exporter == "datadog":
        resolved_otlp = "http://localhost:4318/v1/traces"

    try:
        otel_trace = importlib.import_module("opentelemetry.trace")
        sdk_trace = importlib.import_module("opentelemetry.sdk.trace")
        sdk_export = importlib.import_module("opentelemetry.sdk.trace.export")
        sdk_resources = importlib.import_module("opentelemetry.sdk.resources")
    except ImportError:
        dev_exp = "stderr" if collector.export_to_stderr else "in_memory"
        return OpenTelemetryStatus(
            enabled=False,
            service_name=cfg.service_name,
            exporter=dev_exp,
            mode="development",
            reason="Zero-dependency W3C telemetry active; install 'agent-harness[observability]' for OTel SDK export",
        )

    resource = sdk_resources.Resource.create({"service.name": cfg.service_name})
    provider = sdk_trace.TracerProvider(resource=resource)
    exporter_name = "stderr"

    if cfg.jaeger_host or cfg.exporter == "jaeger":
        host = cfg.jaeger_host or "localhost"
        try:
            jaeger_mod = importlib.import_module("opentelemetry.exporter.jaeger.thrift")
            exporter = jaeger_mod.JaegerExporter(
                agent_host_name=host,
                agent_port=cfg.jaeger_port,
            )
            provider.add_span_processor(sdk_export.BatchSpanProcessor(exporter))
            exporter_name = f"jaeger://{host}:{cfg.jaeger_port}"
        except ImportError:
            exporter_name = "jaeger_unavailable"
    elif resolved_otlp:
        try:
            otlp_mod = importlib.import_module("opentelemetry.exporter.otlp.proto.http.trace_exporter")
            exporter = otlp_mod.OTLPSpanExporter(
                endpoint=resolved_otlp,
                headers=cfg.otlp_headers or None,
            )
            provider.add_span_processor(sdk_export.BatchSpanProcessor(exporter))
            exporter_name = f"otlp://{resolved_otlp}"
        except ImportError:
            exporter_name = "otlp_unavailable"
    elif cfg.exporter in {"console", "stderr", "auto"}:
        provider.add_span_processor(
            sdk_export.SimpleSpanProcessor(sdk_export.ConsoleSpanExporter())
        )
        exporter_name = "console"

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
        mode="opentelemetry_sdk",
    )


__all__ = [
    "COMPONENT_METERS",
    "SESSION_DURATION_BUCKETS_MS",
    "HarnessMetrics",
    "OpenTelemetryConfig",
    "OpenTelemetryStatus",
    "configure_opentelemetry",
]
