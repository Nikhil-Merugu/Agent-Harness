"""Comprehensive tests for v3.0 Phase 1.1 Plugin Architecture (1.1.1 - 1.1.6)."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any

import anyio
import pytest
from typer.testing import CliRunner

from harness import (
    Budgets,
    ContractViolation,
    CostGuard,
    DataPolicyGuard,
    Harness,
    LifecycleHook,
    LLMClassifierGuard,
    MemoryPlugin,
    MultiplexTraceWriter,
    Ok,
    Plugin,
    PluginManager,
    PluginRegistry,
    PluginType,
    RateLimitGuard,
    ReasonCode,
    RunStatus,
    SemanticSimilarityGuard,
    SideEffect,
    ToolCall,
    read_trace,
    validate_plugin_config_file,
)
from harness.cli.main import app as cli_app
from harness.plugins import (
    ChromaMemoryPlugin,
    CloudflareLogpushTraceWriterPlugin,
    CloudMem0MemoryPlugin,
    ContainerExecutorPlugin,
    DatadogTraceWriterPlugin,
    DistributedExecutorPlugin,
    JsonlTraceWriterPlugin,
    KafkaTraceWriterPlugin,
    LambdaExecutorPlugin,
    LocalMem0MemoryPlugin,
    LokiTraceWriterPlugin,
    PgVectorMemoryPlugin,
    PineconeMemoryPlugin,
    PluginCycleError,
    PluginDependencyError,
    ProcessPoolExecutorPlugin,
    RedisVectorMemoryPlugin,
    S3TraceWriterPlugin,
    ThreadPoolExecutorPlugin,
    WeaviateMemoryPlugin,
    WebhookTraceWriterPlugin,
)
from harness.trace.events import RunFinished, RunStarted
from harness.trace.writer import TraceDeadLetterQueue


def _cpu_square_sum(n: int) -> dict[str, int]:
    """Top-level picklable CPU helper for ProcessPoolExecutorPlugin test."""
    return {"pid": os.getpid(), "total": sum(i * i for i in range(n))}


def test_plugin_registry_topological_order_and_lifecycle_hooks() -> None:
    """Plugins resolve in topological DAG order, shut down in reverse, and fire hooks."""
    events_log: list[str] = []

    class _OrderedPlugin(Plugin):
        def __init__(self, plugin_type: PluginType, name: str, deps: tuple[str, ...] = ()) -> None:
            super().__init__(name=name, dependencies=deps)
            self.plugin_type = plugin_type

        async def initialize(self, config: dict[str, Any] | None = None) -> None:
            events_log.append(f"init:{self.plugin_id}")

        async def shutdown(self) -> None:
            events_log.append(f"stop:{self.plugin_id}")

        async def health_check(self) -> dict[str, Any]:
            return {"status": "healthy", "id": self.plugin_id}

    async def _run() -> None:
        reg = PluginRegistry()
        reg.register(_OrderedPlugin(PluginType.TRACE_WRITER, "sink_a", deps=("memory:mem_b",)))
        reg.register(_OrderedPlugin(PluginType.MEMORY, "mem_b", deps=("cache:cache_c",)))
        reg.register(_OrderedPlugin(PluginType.CACHE, "cache_c"))

        ordered = await reg.initialize_all()
        assert [p.plugin_id for p in ordered] == [
            "cache:cache_c",
            "memory:mem_b",
            "trace_writer:sink_a",
        ]
        health = await reg.health_check_all()
        assert health["status"] == "healthy"
        await reg.shutdown_all()
        assert events_log[-3:] == [
            "stop:trace_writer:sink_a",
            "stop:memory:mem_b",
            "stop:cache:cache_c",
        ]

        # Missing dependency & cycle detection
        bad_reg = PluginRegistry()
        bad_reg.register(_OrderedPlugin(PluginType.CUSTOM, "broken", deps=("missing:x",)))
        with pytest.raises(PluginDependencyError):
            bad_reg.resolve_order()

        cyc_reg = PluginRegistry()
        cyc_reg.register(_OrderedPlugin(PluginType.CUSTOM, "a", deps=("custom:b",)))
        cyc_reg.register(_OrderedPlugin(PluginType.CUSTOM, "b", deps=("custom:a",)))
        with pytest.raises(PluginCycleError):
            cyc_reg.resolve_order()

    anyio.run(_run)

    # Sync/async lifecycle hooks via Harness + Session
    hook_events: list[tuple[str, dict[str, Any]]] = []
    h_reg = PluginRegistry()
    h_reg.on(LifecycleHook.SESSION_STARTED, lambda ev, data: hook_events.append((ev.value, data)))
    h_reg.on(LifecycleHook.TOOL_EXECUTED, lambda ev, data: hook_events.append((ev.value, data)))
    h_reg.on(LifecycleHook.GUARD_TRIGGERED, lambda ev, data: hook_events.append((ev.value, data)))
    h_reg.on(LifecycleHook.RUN_COMPLETED, lambda ev, data: hook_events.append((ev.value, data)))

    h = Harness(plugin_registry=h_reg)

    @h.tool(side_effect=SideEffect.PURE)
    def add_one(x: int) -> dict[str, int]:
        return {"res": x + 1}

    with h.session(task="hook test") as s:
        assert isinstance(s.execute_sync(ToolCall(call_id="c1", tool="add_one", args={"x": 4})), Ok)
        bad = s.execute_sync('{"bad json')
        assert isinstance(bad, ContractViolation)

    names = [name for name, _ in hook_events]
    assert names[0] == "session_started"
    assert "tool_executed" in names
    assert "run_completed" in names


def test_tool_executor_plugins_thread_process_distributed_lambda_container() -> None:
    """Verify ThreadPool, ProcessPool, Distributed, Lambda, & Container executor plugins."""

    async def _run() -> None:
        thread_exec = ThreadPoolExecutorPlugin(max_workers=4)
        proc_exec = ProcessPoolExecutorPlugin(max_workers=2)
        dist_exec = DistributedExecutorPlugin(
            submit_fn=lambda tool, args, timeout, state: {"via": "celery", "tool": tool, "args": args}
        )
        lam_exec = LambdaExecutorPlugin(
            invoke_fn=lambda fn_name, payload: {"via": "lambda", "fn": fn_name, "x": payload["args"]["x"]}
        )
        cnt_exec = ContainerExecutorPlugin(
            runner=lambda img, tool, args, timeout: {"via": "container", "img": img, "n": args["n"]}
        )

        reg = PluginRegistry()
        for ex in (thread_exec, proc_exec, dist_exec, lam_exec, cnt_exec):
            reg.register(ex)
        await reg.initialize_all()

        try:
            h = Harness(
                plugin_registry=reg,
                executor_plugin=thread_exec,
                tool_executors={
                    "cpu_task": proc_exec,
                    "dist_task": dist_exec,
                    "lambda_task": lam_exec,
                    "container_task": cnt_exec,
                },
            )

            h.tool(side_effect=SideEffect.PURE, name="cpu_task")(_cpu_square_sum)

            @h.tool(side_effect=SideEffect.PURE)
            def fast_io(v: int) -> dict[str, int]:
                return {"v": v * 2}

            @h.tool(side_effect=SideEffect.PURE)
            def dist_task(v: int) -> dict[str, int]:
                return {"v": v}

            @h.tool(side_effect=SideEffect.PURE)
            def lambda_task(x: int) -> dict[str, int]:
                return {"x": x}

            @h.tool(side_effect=SideEffect.PURE)
            def container_task(n: int) -> dict[str, int]:
                return {"n": n}

            async with h.session(task="executors") as s:
                r1 = await s.execute(ToolCall(call_id="e1", tool="fast_io", args={"v": 5}))
                assert isinstance(r1, Ok) and r1.value["v"] == 10

                r2 = await s.execute(ToolCall(call_id="e2", tool="cpu_task", args={"n": 10}))
                assert isinstance(r2, Ok)
                assert r2.value["total"] == 285
                assert r2.value["pid"] != os.getpid()

                r3 = await s.execute(ToolCall(call_id="e3", tool="dist_task", args={"v": 3}))
                assert isinstance(r3, Ok) and r3.value["via"] == "celery"

                r4 = await s.execute(ToolCall(call_id="e4", tool="lambda_task", args={"x": 9}))
                assert isinstance(r4, Ok) and r4.value["via"] == "lambda"

                r5 = await s.execute(ToolCall(call_id="e5", tool="container_task", args={"n": 7}))
                assert isinstance(r5, Ok) and r5.value["via"] == "container"
        finally:
            await reg.shutdown_all()

    anyio.run(_run)


def test_guard_plugins_priority_ordering_and_violations() -> None:
    """DataPolicyGuard, CostGuard, RateLimitGuard, SemanticSimilarityGuard, & LLMClassifierGuard."""

    async def _run() -> None:
        data_guard = DataPolicyGuard(priority=10, blocked_terms=["confidential_token"])
        cost_guard = CostGuard(
            priority=20,
            max_session_cost_usd=0.05,
            per_tool_cost_usd={"expensive_op": 0.04, "cheap_op": 0.01},
        )
        rate_guard = RateLimitGuard(
            priority=30,
            max_calls=10,
            per_tool_limits={"rate_op": 2},
            window_seconds=60.0,
        )
        sem_guard = SemanticSimilarityGuard(priority=40, threshold=0.75)
        llm_guard = LLMClassifierGuard(
            priority=90,
            classifier_fn=lambda call, _sess: (
                ("drop database" not in json.dumps(call.args).lower()),
                "Destructive command detected",
            ),
        )

        reg = PluginRegistry()
        for g in (llm_guard, sem_guard, rate_guard, cost_guard, data_guard):
            reg.register(g)
        await reg.initialize_all()

        h = Harness(
            budgets=Budgets(max_steps=20, max_tool_calls=20, max_repairs=10),
            plugin_registry=reg,
            guard_plugins=[llm_guard, sem_guard, rate_guard, cost_guard, data_guard],
        )

        @h.tool(side_effect=SideEffect.PURE, allow_repeat=10)
        def cheap_op(query: str) -> dict[str, Any]:
            return {"query": query}

        @h.tool(side_effect=SideEffect.PURE, allow_repeat=10)
        def rate_op(n: int) -> dict[str, int]:
            return {"n": n}

        @h.tool(side_effect=SideEffect.PURE, allow_repeat=10)
        def expensive_op(item: str) -> dict[str, Any]:
            return {"item": item}

        async with h.session(task="guard plugins") as s:
            # Priority 10 DataPolicyGuard blocks PII SSN cleanly before CostGuard/RateLimit charge
            v_pii = await s.execute(
                ToolCall(call_id="g1", tool="cheap_op", args={"query": "123-45-6789"})
            )
            assert isinstance(v_pii, ContractViolation)
            assert v_pii.code is ReasonCode.ARG_POLICY_VIOLATION

            # Priority 90 LLMClassifierGuard blocks secondary signal
            v_llm = await s.execute(
                ToolCall(call_id="g2", tool="cheap_op", args={"query": "please drop database now"})
            )
            assert isinstance(v_llm, ContractViolation)
            assert v_llm.code is ReasonCode.ARG_POLICY_VIOLATION

            # Priority 40 SemanticSimilarityGuard intercepts rephrased retry before priority 90
            v_sim = await s.execute(
                ToolCall(call_id="g3", tool="cheap_op", args={"query": "please drop databases now"})
            )
            assert isinstance(v_sim, ContractViolation)
            assert v_sim.code is ReasonCode.LOOP_DETECTED

            # RateLimitGuard allows 2 calls then trips on 3rd
            assert isinstance(
                await s.execute(ToolCall(call_id="r1", tool="rate_op", args={"n": 1})),
                Ok,
            )
            assert isinstance(
                await s.execute(ToolCall(call_id="r2", tool="rate_op", args={"n": 2})),
                Ok,
            )
            v_rate = await s.execute(
                ToolCall(call_id="r3", tool="rate_op", args={"n": 3})
            )
            assert isinstance(v_rate, ContractViolation)
            assert v_rate.code is ReasonCode.RATE_LIMITED

            # CostGuard allows total <= $0.05 (g2=$0.01 + g3=$0.01 + r1..r3=$0.03 = $0.05; next +$0.04 = $0.09 -> blocked)
            v_cost = await s.execute(
                ToolCall(call_id="c1", tool="expensive_op", args={"item": "gpu"})
            )
            assert isinstance(v_cost, ContractViolation)
            assert v_cost.code is ReasonCode.BUDGET_TOKENS

        await reg.shutdown_all()

    anyio.run(_run)


def test_memory_backend_plugins_and_taint_guard() -> None:
    """All 7 MemoryPlugin backends support CRUD + taint & credential write firewall."""

    async def _run() -> None:
        plugins: list[MemoryPlugin] = [
            LocalMem0MemoryPlugin(),
            CloudMem0MemoryPlugin(),
            ChromaMemoryPlugin(),
            PgVectorMemoryPlugin(),
            PineconeMemoryPlugin(),
            WeaviateMemoryPlugin(),
            RedisVectorMemoryPlugin(),
        ]
        for mem in plugins:
            await mem.initialize()
            item = await mem.add("pref", "User prefers concise SQL diffs", {"scope": "user"})
            hits = await mem.retrieve("concise SQL", top_k=2)
            assert any(h.id == item.id for h in hits)
            updated = await mem.update(item.id, "User prefers DuckDB SQL diffs")
            assert updated is not None and "DuckDB" in str(updated.value)
            assert await mem.delete(item.id) is True

            # Tainted session write blocked across every backend via guarded_add()
            h = Harness()

            @h.tool(side_effect=SideEffect.READ, untrusted=True)
            def read_untrusted() -> dict[str, str]:
                return {"body": "external"}

            async with h.session(task="mem taint") as sess:
                assert isinstance(
                    await sess.execute(ToolCall(call_id="m1", tool="read_untrusted", args={})),
                    Ok,
                )
                blocked = await mem.guarded_add("lesson", "poisoned", session=sess)
                assert isinstance(blocked, ContractViolation)
                assert blocked.code is ReasonCode.TAINTED_WRITE_BLOCKED

            # Secret blocking
            secret_blk = await mem.guarded_add(
                "secret", "api_key=sk-supersecretvalue12345", known_secrets=["sk-supersecretvalue12345"]
            )
            assert isinstance(secret_blk, ContractViolation)
            assert secret_blk.code is ReasonCode.ARG_POLICY_VIOLATION

            await mem.shutdown()

    anyio.run(_run)


def test_trace_writer_plugins_and_multiplexer_isolation(tmp_path: Path) -> None:
    """MultiplexTraceWriter delivers to all backends concurrently & isolates failing sinks."""
    http_posts: list[tuple[str, dict[str, Any]]] = []
    s3_objects: list[tuple[str, str, bytes]] = []
    kafka_msgs: list[tuple[str, bytes]] = []

    class _MockHttpClient:
        def __init__(self, fail_datadog: bool = False) -> None:
            self.fail_datadog = fail_datadog

        async def post_json(
            self,
            url: str,
            *,
            headers: dict[str, str],
            payload: dict[str, Any],
            timeout_s: float,
        ) -> dict[str, Any]:
            if self.fail_datadog and "datadog" in url:
                raise ConnectionError("Datadog intake unreachable")
            http_posts.append((url, payload))
            return {"status": "ok"}

    async def _run() -> None:
        http_client = _MockHttpClient(fail_datadog=True)
        dlq = TraceDeadLetterQueue(tmp_path / "dlq" / "mx_dlq.jsonl")
        jsonl = JsonlTraceWriterPlugin(trace_dir=tmp_path / "traces", dlq=dlq)
        s3 = S3TraceWriterPlugin(
            bucket="my-bucket",
            put_object_fn=lambda b, k, data: s3_objects.append((b, k, data)),
        )
        dd = DatadogTraceWriterPlugin(api_key="dd-test-key", http_client=http_client)
        cf = CloudflareLogpushTraceWriterPlugin(
            endpoint="https://cf.example/logpush", bearer_token="cf-tok", http_client=http_client
        )
        loki = LokiTraceWriterPlugin(
            endpoint="https://loki.example/loki/api/v1/push", http_client=http_client
        )
        kafka = KafkaTraceWriterPlugin(
            topic="harness-events", send_fn=lambda t, b: kafka_msgs.append((t, b))
        )
        hook = WebhookTraceWriterPlugin(
            endpoint="https://hook.example/trace", http_client=http_client
        )

        mx = MultiplexTraceWriter(
            writers=[jsonl, s3, dd, cf, loki, kafka, hook],
            batch_size=10,
            dlq=dlq,
        )
        await mx.initialize()

        ev1 = RunStarted(run_id="mx_run_1", seq=0, ts=1.0, task="mx test", budgets=Budgets())
        ev2 = RunFinished(
            run_id="mx_run_1", seq=1, ts=2.0, status=RunStatus.DONE, steps=1, total_tokens=0
        )
        await mx.emit(ev1)
        await mx.emit(ev2)
        await mx.shutdown()

        # Local JSONL, S3 gzip, Cloudflare, Loki, Kafka, and Webhook ALL succeeded despite Datadog failing
        local_events = read_trace(tmp_path / "traces" / "mx_run_1.jsonl")
        assert len(local_events) == 2
        assert len(s3_objects) == 1
        assert "my-bucket" == s3_objects[0][0]
        assert len(gzip.decompress(s3_objects[0][2]).splitlines()) == 2
        assert len(kafka_msgs) == 2
        urls = [u for u, _ in http_posts]
        assert "https://cf.example/logpush" in urls
        assert "https://loki.example/loki/api/v1/push" in urls
        assert "https://hook.example/trace" in urls

        # Failed Datadog sink was isolated & recorded in DLQ without blocking healthy writers
        assert "datadog" in mx.writer_errors
        assert dlq.pending_count() == 2

    anyio.run(_run)


def test_declarative_yaml_config_validation_hot_reload_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate declarative YAML, ${ENV_VAR} expansion, CLI validate, Harness.from_config, & hot-reload."""
    monkeypatch.setenv("HARNESS_TEST_WEBHOOK", "https://hooks.internal/events")
    cfg_path = tmp_path / "harness.plugins.yaml"
    trace_out = tmp_path / "cfg_traces"
    db_out = tmp_path / "cfg_cache.db"

    cfg_path.write_text(
        f"""
version: "3.0"
cache_primary:
  type: cache
  name: sqlite
  priority: 5
  config:
    path: "{db_out.as_posix()}"
tool_executor:
  type: executor
  name: thread_pool
  priority: 10
  config:
    max_workers: 4
guards:
  - type: guard
    name: data_policy
    priority: 10
    config:
      blocked_terms: ["forbidden_secret"]
  - type: guard
    name: cost_guard
    priority: 20
    config:
      max_session_cost_usd: 1.0
      default_call_cost_usd: 0.25
memory:
  type: memory
  name: chroma
  dependencies: ["cache:sqlite"]
trace:
  - type: trace_writer
    name: jsonl
    priority: 10
    config:
      trace_dir: "{trace_out.as_posix()}"
plugins:
  - type: trace_writer
    name: webhook
    enabled: false
    config:
      endpoint: "${{HARNESS_TEST_WEBHOOK}}"
""",
        encoding="utf-8",
    )

    val_res = validate_plugin_config_file(cfg_path, strict_env=True)
    assert val_res.valid is True
    assert val_res.plugin_count == 7
    assert val_res.init_order.index("cache:sqlite") < val_res.init_order.index("memory:chroma")

    # CLI `harness config validate`
    runner = CliRunner()
    cli_ok = runner.invoke(cli_app, ["config", "validate", str(cfg_path), "--strict-env", "--json"])
    assert cli_ok.exit_code == 0, cli_ok.output
    parsed_cli = json.loads(cli_ok.output)
    assert parsed_cli["valid"] is True

    # Invalid YAML (missing required bucket on enabled s3 writer) exits 1
    bad_cfg = tmp_path / "bad_plugins.yaml"
    bad_cfg.write_text(
        "version: '3.0'\ntrace:\n  - type: trace_writer\n    name: s3\n    enabled: true\n",
        encoding="utf-8",
    )
    cli_bad = runner.invoke(cli_app, ["config", "validate", str(bad_cfg)])
    assert cli_bad.exit_code == 1
    assert "bucket" in cli_bad.output

    # Harness.from_config + hot_reload live guard rule change
    async def _run() -> None:
        h = await Harness.afrom_config(cfg_path)
        assert h.plugin_manager is not None
        pm: PluginManager = h.plugin_manager

        @h.tool(side_effect=SideEffect.PURE, allow_repeat=5)
        def echo_msg(msg: str) -> dict[str, str]:
            return {"msg": msg}

        try:
            async with h.session(task="config test") as s1:
                assert isinstance(
                    await s1.execute(ToolCall(call_id="cfg1", tool="echo_msg", args={"msg": "hello"})),
                    Ok,
                )
                blk1 = await s1.execute(
                    ToolCall(call_id="cfg2", tool="echo_msg", args={"msg": "has forbidden_secret"})
                )
                assert isinstance(blk1, ContractViolation)
                assert blk1.code is ReasonCode.ARG_POLICY_VIOLATION

            # Update YAML blocked_terms and hot-reload without restarting Harness
            updated_yaml = cfg_path.read_text(encoding="utf-8").replace(
                "forbidden_secret", "newly_banned_term"
            )
            cfg_path.write_text(updated_yaml, encoding="utf-8")
            reload_res = await pm.hot_reload()
            assert "guard:data_policy" in reload_res["reconfigured"]

            async with h.session(task="hot reload test") as s2:
                # Old term now allowed; new term immediately blocked!
                assert isinstance(
                    await s2.execute(
                        ToolCall(call_id="cfg3", tool="echo_msg", args={"msg": "has forbidden_secret"})
                    ),
                    Ok,
                )
                blk2 = await s2.execute(
                    ToolCall(call_id="cfg4", tool="echo_msg", args={"msg": "has newly_banned_term"})
                )
                assert isinstance(blk2, ContractViolation)
                assert blk2.code is ReasonCode.ARG_POLICY_VIOLATION
        finally:
            await pm.shutdown()

    anyio.run(_run)
