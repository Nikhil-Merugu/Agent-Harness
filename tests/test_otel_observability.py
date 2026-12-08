"""Comprehensive tests for OpenTelemetry-First Observability (v3.0 Phase 1.3)."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import anyio
import pytest
from pydantic import BaseModel

from harness import (
    COMPONENT_METERS,
    Budgets,
    ChatMessage,
    ContractViolation,
    CredentialVault,
    Harness,
    HarnessMetrics,
    MCPProxy,
    MCPProxyPolicy,
    MemoryCache,
    OpenTelemetryConfig,
    ProviderName,
    ProviderRegistry,
    SideEffect,
    SkillDefinition,
    SkillRegistry,
    SubAgentSpawner,
    SubprocessMCPUpstream,
    baggage_scope,
    configure_opentelemetry,
    extract_w3c_headers,
    extracted_context_scope,
    get_current_baggage,
    get_current_span_context,
    get_telemetry_collector,
    inject_w3c_headers,
    parse_baggage,
    parse_traceparent,
    start_span,
    traced,
)
from harness.core.models import Ok
from harness.providers.vault import ProviderConfig


class _FetchArgs(BaseModel):
    query: str


class _WriteArgs(BaseModel):
    path: str


@pytest.fixture(autouse=True)
def _clean_telemetry() -> Any:
    collector = get_telemetry_collector()
    prev_stderr = collector.export_to_stderr
    prev_stream = collector._stderr
    collector.clear()
    yield collector
    collector.clear()
    collector.export_to_stderr = prev_stderr
    collector._stderr = prev_stream


def test_w3c_traceparent_and_baggage_propagation() -> None:
    collector = get_telemetry_collector()
    with baggage_scope(user_id="usr_1", session_id="sess_99"), start_span(
        "root.op", component="session", attributes={"env": "test"}
    ) as root:
        assert root.context is not None
        headers: dict[str, str] = {}
        returned = inject_w3c_headers(headers)
        assert returned is headers
        assert "traceparent" in headers
        assert "baggage" in headers
        parsed_tp = parse_traceparent(headers["traceparent"])
        assert parsed_tp is not None
        assert parsed_tp.trace_id == root.context.trace_id
        assert parsed_tp.span_id == root.context.span_id
        parsed_bag = parse_baggage(headers["baggage"])
        assert parsed_bag["user_id"] == "usr_1"
        assert parsed_bag["session_id"] == "sess_99"
        assert parsed_bag["trace_id"] == root.context.trace_id

        with extracted_context_scope(headers):
            cur = get_current_span_context()
            assert cur is not None
            assert cur.trace_id == root.context.trace_id
            assert get_current_baggage()["user_id"] == "usr_1"
            with start_span("child.op", component="tools") as child:
                assert child.context is not None
                assert child.context.trace_id == root.context.trace_id
                assert child.context.parent_span_id == root.context.span_id

    spans = collector.spans(trace_id=root.context.trace_id)
    assert [s.name for s in spans] == ["child.op", "root.op"]
    assert spans[0].parent_span_id == spans[1].span_id


def test_traced_decorator_sync_and_async() -> None:
    collector = get_telemetry_collector()

    @traced("calc.sync", component="tools")
    def add_nums(a: int, b: int) -> int:
        return a + b

    @traced(component="tools")
    async def fetch_async(x: str) -> str:
        return f"val:{x}"

    assert add_nums(2, 3) == 5
    assert anyio.run(fetch_async, "ok") == "val:ok"
    names = [s.name for s in collector.spans(component="tools")]
    assert "calc.sync" in names
    assert "fetch_async" in names


def test_otel_config_from_env_and_dev_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_SERVICE_NAME", "my-agent-svc")
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "honeycomb")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-honeycomb-team=secret123,env=prod")
    cfg = OpenTelemetryConfig.from_env()
    assert cfg.service_name == "my-agent-svc"
    assert cfg.exporter == "honeycomb"
    assert cfg.otlp_headers == {"x-honeycomb-team": "secret123", "env": "prod"}

    buf = io.StringIO()
    collector = get_telemetry_collector()
    collector._stderr = buf
    status = configure_opentelemetry(config=OpenTelemetryConfig(service_name="dev-svc", exporter="auto"))
    assert status.mode == "development"
    assert status.exporter == "stderr"

    with start_span("dev.probe", component="session"):
        pass

    lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    assert len(lines) == 1
    assert lines[0].startswith("[otel-dev] ")
    payload = json.loads(lines[0].removeprefix("[otel-dev] "))
    assert payload["service"] == "dev-svc"
    assert payload["span"] == "dev.probe"


def test_session_instrumented_spans_and_all_seven_metric_groups(tmp_path: Path) -> None:
    collector = get_telemetry_collector()
    metrics = HarnessMetrics()
    cache = MemoryCache()
    harness = Harness(cache=cache, metrics=metrics, default_read_ttl_seconds=60)

    @harness.tool(schema=_FetchArgs, side_effect=SideEffect.READ, untrusted=True, allow_repeat=2)
    def fetch_doc(query: str) -> dict[str, Any]:
        return {"doc": query}

    @harness.tool(schema=_WriteArgs, side_effect=SideEffect.WRITE, allow_when_tainted=False)
    def write_file_tool(path: str) -> str:
        return f"wrote:{path}"

    @harness.tool(schema=_WriteArgs, side_effect=SideEffect.WRITE, allow_when_tainted=True)
    def flaky_tool(path: str) -> str:
        raise RuntimeError(f"boom:{path}")

    with harness.session(
        task="otel verification",
        run_id="run_otel_01",
        user_id="user_900",
        budgets=Budgets(max_steps=20, max_tool_calls=20, max_tokens=5000),
    ) as sess:
        # 1. Cache miss + untrusted read (marks taint)
        r1 = sess.execute_sync({"tool": "fetch_doc", "args": {"query": "alpha"}}, call_id="c1")
        assert isinstance(r1, Ok)

        # 2. Cache hit
        r2 = sess.execute_sync({"tool": "fetch_doc", "args": {"query": "alpha"}}, call_id="c2")
        assert isinstance(r2, Ok) and r2.cached

        # 3. Schema repair
        r3 = sess.execute_sync({"tool": "fetch_doc", "args": {"bad_field": 1}}, call_id="c3")
        assert isinstance(r3, ContractViolation)

        # 4. Tainted write blocked
        r4 = sess.execute_sync({"tool": "write_file_tool", "args": {"path": "out.txt"}}, call_id="c4")
        assert isinstance(r4, ContractViolation)

        # 5. Tool error
        r5 = sess.execute_sync({"tool": "flaky_tool", "args": {"path": "err.txt"}}, call_id="c5")
        assert isinstance(r5, ContractViolation)

    # Extra cache eviction + model usage metrics
    metrics.record_cache_eviction(count=1, backend="memorycache")
    metrics.record_model_usage(
        provider="openai",
        model="gpt-4o-mini",
        input_tokens=400,
        output_tokens=100,
        cost_usd=0.005,
        run_id="run_otel_01",
        outcome="ok",
    )

    snap = metrics.snapshot()
    # 1. Latency histograms (tool, guard, cache backend)
    assert "fetch_doc" in snap["tool_latency_ms"]
    assert snap["tool_latency_ms"]["fetch_doc"]["p95"] >= 0.0
    assert "schema" in snap["guards"]
    assert snap["guards"]["schema"]["latency_ms"]["p99"] >= 0.0
    assert "memorycache" in snap["cache_latency_ms"]

    # 2. Call counters (outcome & provider/model)
    assert snap["calls_by_outcome"]["OK"] == 1
    assert snap["calls_by_outcome"]["CACHED"] == 1
    assert snap["calls_by_outcome"]["REPAIR"] == 1
    assert snap["calls_by_outcome"]["ERROR"] == 1
    assert snap["calls_by_outcome"]["TAINTED_WRITE_BLOCKED"] == 1
    assert snap["calls_by_provider_model"][0]["provider"] == "openai"

    # 3. Cache metrics
    assert snap["harness_cache_lookups"]["hits"] == 1
    assert snap["harness_cache_lookups"]["misses"] == 1
    assert snap["harness_cache_lookups"]["evictions"] == 1
    assert snap["harness_cache_lookups"]["eviction_rate"] == 0.5
    assert snap["harness_cache_hit_rate"] == 0.5

    # 4. Guard metrics
    assert snap["guards"]["schema"]["rejected"] == 1
    assert snap["guards"]["schema"]["rejection_rate"] > 0.0
    assert any(r["guard"] == "taint" for r in snap["guard_rejections_by_reason"])

    # 5. Cost metrics
    assert snap["cost"]["total_tokens"] == 500
    assert snap["cost"]["by_provider"]["openai"] == 0.005
    assert snap["cost"]["per_session"]["run_otel_01"] == 0.005

    # 6. Taint tracking
    assert snap["taint"]["taint_events"] >= 1
    assert snap["taint"]["tainted_writes_blocked"] == 1

    # 7. Error rates
    assert snap["error_rates"]["by_tool"]["flaky_tool"] > 0.0
    assert snap["error_rates"]["by_guard"]["taint"] > 0.0

    # Prometheus exposition includes new metrics
    prom = metrics.render_prometheus()
    assert "harness_taint_events_total" in prom
    assert "harness_guard_checks_total" in prom
    assert "harness_cost_usd_total" in prom
    assert "harness_tokens_total" in prom

    # W3C spans linked to same trace_id
    all_spans = collector.spans()
    sess_spans = [s for s in all_spans if s.name == "session.run"]
    assert len(sess_spans) == 1
    trace_id = sess_spans[0].trace_id
    assert sess_spans[0].baggage["user_id"] == "user_900"
    assert sess_spans[0].baggage["session_id"] == "run_otel_01"
    span_names = {s.name for s in collector.spans(trace_id=trace_id)}
    assert {"session.run", "cache.lookup", "tool.fetch_doc", "taint.marked", "taint.blocked"} <= span_names
    assert COMPONENT_METERS == ("session", "tools", "guards", "cache", "providers", "taint", "cost", "trace")


def test_subagent_and_provider_w3c_context_propagation(tmp_path: Path) -> None:
    collector = get_telemetry_collector()
    metrics = HarnessMetrics()
    seen_headers: list[dict[str, str]] = []

    class _FakeHttp:
        async def post_json(
            self,
            url: str,
            *,
            headers: dict[str, str],
            payload: dict[str, Any],
            timeout_s: float = 30.0,
        ) -> dict[str, Any]:
            del url, payload, timeout_s
            seen_headers.append(dict(headers))
            return {
                "id": "resp_1",
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": "hi"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            }

    vault = CredentialVault(tmp_path / "vault.json")
    vault.save(
        ProviderConfig(
            provider=ProviderName.OPENAI,
            api_key="sk-test-12345",
            default_model="gpt-4o-mini",
        )
    )
    reg = ProviderRegistry(vault, http_client=_FakeHttp(), metrics=metrics)

    harness = Harness(metrics=metrics)
    @harness.tool(side_effect=SideEffect.READ)
    def ping() -> str:
        return "pong"

    skill_reg = SkillRegistry()
    skill_reg.register(
        SkillDefinition(
            name="worker_skill",
            description="worker",
            allowed_tools=("ping",),
        )
    )

    async def _worker(child_sess: Any, task_str: str, skill_def: SkillDefinition) -> str:
        del task_str, skill_def
        await child_sess.execute({"tool": "ping", "args": {}}, call_id="child_c1")
        return "done"

    async def _run() -> None:
        with harness.session(run_id="run_parent_77", user_id="u_parent") as parent:
            parent.mark_tainted("untrusted_input")
            await reg.chat([ChatMessage(role="user", content="hello")], run_id=parent.run_id)

            spawner = SubAgentSpawner(skill_registry=skill_reg, runner=_worker)
            await spawner.spawn(
                parent=parent,
                role="worker",
                task="child task",
                skill_name="worker_skill",
            )

    anyio.run(_run)

    # Provider received W3C traceparent + baggage headers matching session trace
    assert len(seen_headers) == 1
    tp, bag = extract_w3c_headers(seen_headers[0])
    assert tp is not None
    assert bag["user_id"] == "u_parent"
    assert bag["session_id"] == "run_parent_77"

    spans = collector.spans(trace_id=tp.trace_id)
    span_names = [s.name for s in spans]
    assert "provider.openai" in span_names
    assert "subagent.worker" in span_names
    assert metrics.snapshot()["taint"]["cascade_count"] == 1
    assert metrics.snapshot()["calls_by_provider_model"][0]["count"] == 1


def test_mcp_proxy_and_subprocess_w3c_propagation() -> None:
    collector = get_telemetry_collector()
    harness = Harness()

    @harness.tool(side_effect=SideEffect.READ)
    def echo_tool(msg: str) -> str:
        return msg

    sess = harness.session(run_id="run_mcp_1")
    proxy = MCPProxy(
        session=sess,
        upstream=None,
        policy=MCPProxyPolicy(default_side_effect=SideEffect.READ),
    )

    async def _run_proxy() -> None:
        with baggage_scope(user_id="mcp_user"), start_span("client.mcp", component="session") as client_span:
            assert client_span.context is not None
            meta = inject_w3c_headers({})
            res = await proxy.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "echo_tool",
                        "arguments": {"msg": "hello"},
                        "_meta": meta,
                    },
                }
            )
            assert res is not None
            assert res["result"]["isError"] is False

            # Also verify SubprocessMCPUpstream injects _meta cleanly
            captured_payloads: list[dict[str, Any]] = []
            up = SubprocessMCPUpstream(["python", "-c", "pass"])

            async def _fake_write(payload: dict[str, Any]) -> None:
                captured_payloads.append(payload)

            async def _fake_read() -> dict[str, Any]:
                return {"jsonrpc": "2.0", "id": 1, "result": {"tools": []}}

            up._write_message = _fake_write  # type: ignore[method-assign]
            up._read_line = _fake_read  # type: ignore[method-assign]
            await up._rpc("tools/list", {})
            assert len(captured_payloads) == 1
            rpc_meta = captured_payloads[0]["params"]["_meta"]
            tp, bag = extract_w3c_headers(rpc_meta)
            assert tp is not None
            assert tp.trace_id == client_span.context.trace_id
            assert bag["user_id"] == "mcp_user"

    try:
        anyio.run(_run_proxy)
    finally:
        sess.finish()

    assert len(collector.spans(component="executor")) == 1
