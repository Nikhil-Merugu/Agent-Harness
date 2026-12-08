"""Vendor-neutral OpenTelemetry-first W3C Trace Context, Baggage, Spans, and Meters."""
from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
import json
import os
import re
import secrets
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from types import TracebackType
from typing import Any, Literal, Self, TextIO
from urllib.parse import quote, unquote

from pydantic import Field

from harness.core.models import Frozen

_TRACEPARENT_RE = re.compile(
    r"^\s*([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})\s*$"
)


class SpanContext(Frozen):
    """W3C Trace Context identifier (`traceparent`: `00-<trace_id>-<span_id>-<flags>`)."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    trace_flags: str = "01"
    trace_state: str = ""

    def to_traceparent(self) -> str:
        return f"00-{self.trace_id}-{self.span_id}-{self.trace_flags}"


def new_trace_id() -> str:
    return secrets.token_hex(16)


def new_span_id() -> str:
    return secrets.token_hex(8)


def parse_traceparent(header: str) -> SpanContext | None:
    """Parse a W3C `traceparent` header into `SpanContext`, returning `None` if invalid."""
    m = _TRACEPARENT_RE.match(header.lower())
    if m is None:
        return None
    version, trace_id, span_id, flags = m.groups()
    if version == "ff" or trace_id == "0" * 32 or span_id == "0" * 16:
        return None
    return SpanContext(trace_id=trace_id, span_id=span_id, trace_flags=flags)


def format_baggage(items: Mapping[str, Any]) -> str:
    """Serialize key-value baggage items into a W3C `baggage` header string."""
    parts: list[str] = []
    for key, val in sorted(items.items()):
        if val is None:
            continue
        k = quote(str(key).strip(), safe="")
        v = quote(str(val).strip(), safe="")
        if k:
            parts.append(f"{k}={v}")
    return ",".join(parts)


def parse_baggage(header: str) -> dict[str, str]:
    """Parse a W3C `baggage` header string into `{key: value}` pairs."""
    out: dict[str, str] = {}
    for entry in header.split(","):
        cleaned = entry.strip()
        if not cleaned or "=" not in cleaned:
            continue
        k_v = cleaned.split(";", 1)[0]
        k, v = k_v.split("=", 1)
        key = unquote(k.strip())
        val = unquote(v.strip())
        if key:
            out[key] = val
    return out


_current_span_ctx: ContextVar[SpanContext | None] = ContextVar(
    "harness_otel_span_ctx", default=None
)
_current_baggage: ContextVar[dict[str, str] | None] = ContextVar(
    "harness_otel_baggage", default=None
)


def get_current_span_context() -> SpanContext | None:
    """Return the active W3C `SpanContext` in the current async/sync task."""
    return _current_span_ctx.get()


def get_current_baggage() -> dict[str, str]:
    """Return a copy of the active W3C baggage dictionary."""
    cur = _current_baggage.get()
    return dict(cur) if cur else {}


@contextlib.contextmanager
def baggage_scope(**items: Any) -> Iterator[dict[str, str]]:
    """Bind additional W3C baggage keys (`user_id`, `session_id`, `trace_id`) across child spans."""
    merged = get_current_baggage()
    for k, v in items.items():
        if v is not None:
            merged[str(k)] = str(v)
    token = _current_baggage.set(merged)
    try:
        yield merged
    finally:
        with contextlib.suppress(ValueError):
            _current_baggage.reset(token)


def inject_w3c_headers(headers: dict[str, str] | None = None) -> dict[str, str]:
    """Inject active `traceparent`, `tracestate`, and `baggage` into an outbound dict/env (mutates in-place)."""
    out = headers if headers is not None else {}
    ctx = get_current_span_context()
    if ctx is not None:
        out["traceparent"] = ctx.to_traceparent()
        if ctx.trace_state:
            out["tracestate"] = ctx.trace_state
    bag = get_current_baggage()
    if bag:
        encoded = format_baggage(bag)
        if encoded:
            out["baggage"] = encoded
    try:
        propagate = importlib.import_module("opentelemetry.propagate")
        propagate.inject(out)
    except ImportError:
        pass
    return out


def extract_w3c_headers(headers: Mapping[str, Any]) -> tuple[SpanContext | None, dict[str, str]]:
    """Extract W3C `traceparent` and `baggage` case-insensitively from HTTP/RPC/env maps."""
    lowered = {str(k).lower(): str(v) for k, v in headers.items() if v is not None}
    ctx = parse_traceparent(lowered["traceparent"]) if "traceparent" in lowered else None
    bag = parse_baggage(lowered["baggage"]) if "baggage" in lowered else {}
    return ctx, bag


@contextlib.contextmanager
def extracted_context_scope(headers: Mapping[str, Any]) -> Iterator[SpanContext | None]:
    """Activate extracted parent W3C trace context & baggage within a `with` block."""
    parent_ctx, bag = extract_w3c_headers(headers)
    span_tok = _current_span_ctx.set(parent_ctx) if parent_ctx is not None else None
    merged_bag = get_current_baggage()
    merged_bag.update(bag)
    bag_tok = _current_baggage.set(merged_bag) if merged_bag else None
    try:
        yield parent_ctx
    finally:
        if bag_tok is not None:
            with contextlib.suppress(ValueError):
                _current_baggage.reset(bag_tok)
        if span_tok is not None:
            with contextlib.suppress(ValueError):
                _current_span_ctx.reset(span_tok)


class SpanRecord(Frozen):
    """Completed OTel-compatible span envelope captured cleanly without vendor lock-in."""

    component: str
    name: str
    kind: Literal["internal", "client", "server", "producer", "consumer"] = "internal"
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    start_ts: float
    end_ts: float
    duration_ms: float
    status: Literal["OK", "ERROR"] = "OK"
    attributes: dict[str, Any] = Field(default_factory=dict)
    baggage: dict[str, str] = Field(default_factory=dict)
    error: str | None = None


class HarnessTelemetryCollector:
    """Zero-dependency thread-safe span store with optional dev-mode stderr & OTel SDK export."""

    def __init__(
        self,
        *,
        service_name: str = "agent-harness",
        max_spans: int = 2048,
        export_to_stderr: bool = False,
        stderr_stream: TextIO | None = None,
    ) -> None:
        self.service_name = service_name
        self.export_to_stderr = export_to_stderr
        self._stderr = stderr_stream
        self._lock = threading.Lock()
        self._spans: deque[SpanRecord] = deque(maxlen=max(1, max_spans))
        self._otel_tracer_cache: dict[str, Any] = {}
        self._otel_meter_cache: dict[str, Any] = {}

    def record_span(self, span: SpanRecord) -> None:
        with self._lock:
            self._spans.append(span)
        if self.export_to_stderr:
            stream = self._stderr or sys.stderr
            line = json.dumps(
                {
                    "service": self.service_name,
                    "component": span.component,
                    "span": span.name,
                    "trace_id": span.trace_id,
                    "span_id": span.span_id,
                    "parent_span_id": span.parent_span_id,
                    "duration_ms": round(span.duration_ms, 3),
                    "status": span.status,
                    "attributes": span.attributes,
                    "baggage": span.baggage,
                },
                separators=(",", ":"),
                default=str,
            )
            with contextlib.suppress(OSError):
                stream.write(f"[otel-dev] {line}\n")
                stream.flush()

    def spans(self, *, trace_id: str | None = None, component: str | None = None) -> list[SpanRecord]:
        with self._lock:
            items = list(self._spans)
        if trace_id is not None:
            items = [s for s in items if s.trace_id == trace_id]
        if component is not None:
            items = [s for s in items if s.component == component]
        return items

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()

    def get_otel_tracer(self, component: str) -> Any | None:
        if component in self._otel_tracer_cache:
            return self._otel_tracer_cache[component]
        try:
            otel_trace = importlib.import_module("opentelemetry.trace")
            tracer = otel_trace.get_tracer(f"harness.{component}")
            self._otel_tracer_cache[component] = tracer
            return tracer
        except ImportError:
            self._otel_tracer_cache[component] = None
            return None

    def get_otel_meter(self, component: str) -> Any | None:
        if component in self._otel_meter_cache:
            return self._otel_meter_cache[component]
        try:
            otel_metrics = importlib.import_module("opentelemetry.metrics")
            meter = otel_metrics.get_meter(f"harness.{component}")
            self._otel_meter_cache[component] = meter
            return meter
        except ImportError:
            self._otel_meter_cache[component] = None
            return None


_DEFAULT_COLLECTOR = HarnessTelemetryCollector(
    export_to_stderr=os.environ.get("OTEL_TRACES_EXPORTER", "").strip().lower()
    in {"console", "stderr"}
)


def get_telemetry_collector() -> HarnessTelemetryCollector:
    return _DEFAULT_COLLECTOR


class HarnessSpan:
    """Sync & async context manager creating parent-child W3C spans + optional OTel SDK spans."""

    def __init__(
        self,
        name: str,
        *,
        component: str = "core",
        kind: Literal["internal", "client", "server", "producer", "consumer"] = "internal",
        attributes: dict[str, Any] | None = None,
        parent: SpanContext | None = None,
        collector: HarnessTelemetryCollector | None = None,
    ) -> None:
        self.name = name
        self.component = component
        self.kind: Literal["internal", "client", "server", "producer", "consumer"] = kind
        self.attributes: dict[str, Any] = dict(attributes or {})
        self._explicit_parent = parent
        self._collector = collector or _DEFAULT_COLLECTOR
        self._ctx_token: Any = None
        self._bag_token: Any = None
        self._otel_cm: Any = None
        self._otel_span: Any = None
        self._start_ts = 0.0
        self._start_mono = 0.0
        self._explicit_status: Literal["OK", "ERROR"] | None = None
        self._explicit_error: str | None = None
        self._ended = False
        self.context: SpanContext | None = None
        self.record: SpanRecord | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value
        if self._otel_span is not None and hasattr(self._otel_span, "set_attribute"):
            with contextlib.suppress(Exception):
                self._otel_span.set_attribute(key, value)

    def set_attributes(self, **attrs: Any) -> None:
        """Attach multiple structured attributes onto the span."""
        for k, v in attrs.items():
            if v is not None:
                self.set_attribute(k, v)

    def set_status(self, status: Literal["OK", "ERROR"], error: str | None = None) -> None:
        """Explicitly mark span outcome (`OK` or `ERROR`) prior to completion."""
        self._explicit_status = status
        if error is not None:
            self._explicit_error = error
        if self._otel_span is not None and status == "ERROR":
            with contextlib.suppress(Exception):
                otel_trace = importlib.import_module("opentelemetry.trace")
                self._otel_span.set_status(
                    otel_trace.Status(otel_trace.StatusCode.ERROR, error or "error")
                )

    def begin(self) -> Self:
        return self._begin()

    def end(self) -> None:
        self._end(None, None, None)

    def _begin(self) -> Self:
        parent_ctx = self._explicit_parent or _current_span_ctx.get()
        trace_id = parent_ctx.trace_id if parent_ctx is not None else new_trace_id()
        parent_span_id = parent_ctx.span_id if parent_ctx is not None else None
        ctx = SpanContext(
            trace_id=trace_id,
            span_id=new_span_id(),
            parent_span_id=parent_span_id,
        )
        self.context = ctx
        self._ctx_token = _current_span_ctx.set(ctx)

        bag = get_current_baggage()
        bag.setdefault("trace_id", trace_id)
        self._bag_token = _current_baggage.set(bag)

        self._start_ts = time.time()
        self._start_mono = time.monotonic()

        otel_tracer = self._collector.get_otel_tracer(self.component)
        if otel_tracer is not None:
            with contextlib.suppress(Exception):
                self._otel_cm = otel_tracer.start_as_current_span(self.name)
                self._otel_span = self._otel_cm.__enter__()
                for k, v in self.attributes.items():
                    self._otel_span.set_attribute(k, v)
        return self

    def _end(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._ended:
            return
        self._ended = True
        duration_ms = max(0.0, (time.monotonic() - self._start_mono) * 1000.0)
        end_ts = time.time()
        status: Literal["OK", "ERROR"] = (
            "ERROR" if exc_type is not None else (self._explicit_status or "OK")
        )
        err_msg = (
            f"{exc_type.__name__}: {exc_val}"
            if exc_type is not None
            else self._explicit_error
        )

        if self._otel_cm is not None:
            with contextlib.suppress(Exception):
                if exc_val is not None and self._otel_span is not None:
                    self._otel_span.record_exception(exc_val)
                self._otel_cm.__exit__(exc_type, exc_val, exc_tb)

        if self._bag_token is not None:
            with contextlib.suppress(ValueError):
                _current_baggage.reset(self._bag_token)
            self._bag_token = None
        if self._ctx_token is not None:
            with contextlib.suppress(ValueError):
                _current_span_ctx.reset(self._ctx_token)
            self._ctx_token = None

        if self.context is not None:
            rec = SpanRecord(
                component=self.component,
                name=self.name,
                kind=self.kind,
                trace_id=self.context.trace_id,
                span_id=self.context.span_id,
                parent_span_id=self.context.parent_span_id,
                start_ts=self._start_ts,
                end_ts=end_ts,
                duration_ms=duration_ms,
                status=status,
                attributes=dict(self.attributes),
                baggage=get_current_baggage(),
                error=err_msg,
            )
            self.record = rec
            self._collector.record_span(rec)

    def __enter__(self) -> Self:
        return self._begin()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._end(exc_type, exc_val, exc_tb)

    async def __aenter__(self) -> Self:
        return self._begin()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._end(exc_type, exc_val, exc_tb)


def start_span(
    name: str,
    *,
    component: str = "core",
    kind: Literal["internal", "client", "server", "producer", "consumer"] = "internal",
    attributes: dict[str, Any] | None = None,
    parent: SpanContext | None = None,
    collector: HarnessTelemetryCollector | None = None,
) -> HarnessSpan:
    """Create a sync/async W3C trace span (`with start_span(...):` or `async with ...:`)."""
    return HarnessSpan(
        name,
        component=component,
        kind=kind,
        attributes=attributes,
        parent=parent,
        collector=collector,
    )


def traced(
    span_name: str | None = None,
    *,
    component: str = "custom",
    collector: HarnessTelemetryCollector | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator automatically wrapping sync or async functions inside a `HarnessSpan`."""

    def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        resolved = span_name or fn.__name__
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def _async_inner(*args: Any, **kwargs: Any) -> Any:
                async with start_span(resolved, component=component, collector=collector):
                    return await fn(*args, **kwargs)

            return _async_inner

        @functools.wraps(fn)
        def _sync_inner(*args: Any, **kwargs: Any) -> Any:
            with start_span(resolved, component=component, collector=collector):
                return fn(*args, **kwargs)

        return _sync_inner

    return _wrap


__all__ = [
    "HarnessSpan",
    "HarnessTelemetryCollector",
    "SpanContext",
    "SpanRecord",
    "baggage_scope",
    "extract_w3c_headers",
    "extracted_context_scope",
    "format_baggage",
    "get_current_baggage",
    "get_current_span_context",
    "get_telemetry_collector",
    "inject_w3c_headers",
    "new_span_id",
    "new_trace_id",
    "parse_baggage",
    "parse_traceparent",
    "start_span",
    "traced",
]
