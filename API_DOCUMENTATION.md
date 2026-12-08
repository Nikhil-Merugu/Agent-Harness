# API & CLI Reference: `agent-harness`

## 1. Python SDK (`harness`)

### 1.1 Quickstart (`Harness`, `@harness.tool`, `Session`)

```python
from pydantic import BaseModel, Field
from harness import ContractViolation, Harness, Ok, ReasonCode, SideEffect, ToolCall

harness = Harness(cache_url="sqlite:///.harness/cache.db", trace_dir=".harness/traces")

class RefundArgs(BaseModel):
    order_id: str
    refund_amount: float = Field(gt=0)

def within_order_total(call: ToolCall, state: dict) -> ContractViolation | None:
    total = float(state.get("order_total", 0.0))
    if float(call.args["refund_amount"]) > total:
        return ContractViolation(
            code=ReasonCode.PRECONDITION_FAILED,
            tool=call.tool,
            message=f"refund_amount ({call.args['refund_amount']}) > order_total ({total})",
            hint=f"Retry with refund_amount <= {total}.",
        )
    return None

@harness.tool(
    side_effect=SideEffect.WRITE,
    requires=["verify_user"],
    pre_flight=[within_order_total],
)
def refund(order_id: str, refund_amount: float) -> dict[str, object]:
    return {"order_id": order_id, "refunded": refund_amount, "status": "ok"}
```

#### `@harness.tool` Options
- `side_effect`: `SideEffect.PURE | SideEffect.READ | SideEffect.WRITE` (default: **`SideEffect.WRITE`**, fail-closed).
- `schema` / `output_schema`: Optional Pydantic v2 `BaseModel` classes (auto-derived from type hints when `schema` is omitted).
- `untrusted`: Defaults to `True` on `SideEffect.READ` (opt out with `untrusted=False`) and strictly `False` on `SideEffect.PURE`.
- `allow_when_tainted`: Permits a `WRITE` tool when `session.is_tainted=True` (default: `False`).
- `requires`: Prerequisite tool names that must have succeeded in the active session.
- `pre` / `pre_flight`: Sequence of `(ToolCall, state_dict) -> ContractViolation | None` predicates.
- `post` / `post_flight`: Sequence of `(ToolCall, output, state_dict) -> ContractViolation | None` predicates.
- `state_updater`: `(ToolCall, output, SessionState) -> None` hook recorded via shallow `state_diff`.
- `allow_repeat`: Extra identical `(tool, args_hash, state_hash)` repetitions allowed before `LOOP_DETECTED` (default `0`).
- `ttl_seconds` / `depends_on_state`: Canonical cache TTL (seconds) and `SessionState` keys included in the SHA-256 cache key.
- `timeout_ms`, `retries`, `max_output_bytes`, `max_calls` (or `budget`), `allowed`, `breaker_threshold`, `breaker_cooldown_ms`, `require_session`, `raise_on_repair`.

#### Decorator Return Behavior vs. `Session.execute()`
- **`await session.execute(ToolCall(...))`** and **`session.execute_sync(ToolCall(...))`** return an explicit union: `Ok | ContractViolation | Halt`.
- **Direct `@harness.tool` invocation** inside an active `with harness.session(...)` / `async with harness.session(...)` returns:
  - Normal tool output on `Ok`
  - `ContractViolation.render()` compact single-line string on `REPAIR` verdicts (unless `raise_on_repair=True`)
  - Raises `HarnessHaltError(checkpoint)` on `REJECT` or `HALT`
- **`await session.finalize(raw_output)` / `session.finalize_sync(raw_output)`** validates the final output against `Session(..., output_schema=...)`, returning `Ok` or a `REPAIR` `ContractViolation`.
- Keyword aliases supported on `Harness.session()` / `Session` / `Session.from_checkpoint()`: `initial_state` / `state`, `budgets` / `budget_override`, `state_update` / `state_patch`.
- **Heuristic Taint Scanners & Blast Radius Audit (`Session` / `harness.guards`):** `Session(..., heuristic_taint=True, block_heuristic_shell_writes=False, security_log_path=...)` runs secondary heuristic scanners for prompt injection + SQL DDL/DML payloads (`detect_injection_signals`), web/READ JSON structure drift (`detect_json_structure_drift`), and filesystem `WRITE` shell metacharacters (`detect_shell_metacharacters`), and logs every `TAINTED_WRITE_BLOCKED` violation non-blockingly via `SecurityIncidentLogger` (`session.security_incidents`).

### 1.2 Multi-Turn Sessions, BYOK Providers, Mem0 & Sub-Agents (`v2.0`)
- **Multi-Turn Persistence (`Session.continue_turn` / `Harness.continue_turn`):** Continues a completed (`DONE`) thread onto the next turn while preserving `session.state`, `is_tainted`, `mem0_context` (`Checkpoint.turn`, `Checkpoint.mem0_context`), and cumulative trace history (`GuardVerdict(guard="turn.continue")`), while resetting per-turn step and repair counters. Supports `state_patch`, `clear_taint`, and `reset_tool_calls`.
- **BYOK Providers, Rotation, Rate Limits & Failover (`harness.providers`):** `CredentialVault` (chmod `0600` at `~/.harness/credentials.json` or env vars, supporting `rotate()`, `expires_at_ms`, and `refresh_token`) + `ProviderRegistry` (`DeepSeek`, `OpenAI`, `Anthropic`, `OpenRouter`, `Ollama`) exposing `chat()` and `stream_chat()`, automatic `CredentialRefresher` token refresh, per-provider `TokenBucketRateLimiter` / `RedisTokenBucketRateLimiter`, `CircuitBreaker` failover across `fallback_providers`, and credential-free `ProviderAuditLogger`.
- **4-Slot Prompt Compiler & Local Mem0 (`harness.context`):** `ContextAssembler` builds `SystemPolicy -> ActiveSkill -> PinnedSessionState -> RollingTraceWindow` (75% budget truncation). `LocalMem0Adapter` configures embedded Qdrant + SQLite, enforces `MemoryType` (`user_preference`, `domain_fact`, `failure_lesson`), blocks writes when tainted, and records `MemoryRetrieved` trace events.
- **Declarative Skills & Bounded Sub-Agents (`harness.skills`, `harness.agents`):** `SkillRegistry` loads `SKILL.md` bundles and masks `ToolRegistry` to `allowed_tools`; `SubAgentSpawner` atomically reserves & carves child budgets (`<= 40%` remaining via `Session.reserve_child_budgets` / `consume_child_usage`), cascades parent budget exhaustion or descendant `BUDGET_EXCEEDED` (`escalate_budget_exceeded=True`), inherits parent taint downward, and runs `GoalCheckVerifier` before `DONE`.
- **Workspace Dataset Manager (`harness.plugins.data.datasets`):** `WorkspaceDatasetManager` mounts `.csv`, `.parquet`, `.duckdb`, and code directories (including `@path` mentions) into sandboxed `mcp-sql` (`DuckDB`/`SQLite`) and `mcp-fs` connectors and injects schema metadata into `session.state`.

### 1.3 Portable Configuration Management (`harness.config`)
`Settings` loads runtime configuration from `.env` and `HARNESS_*` environment variables (using `pydantic_settings.BaseSettings` when `agent-harness[deploy]` is installed or a zero-dependency `BaseModel` fallback otherwise) and plugs directly into `Harness(settings=...)` and `StudioController(settings=...)`:
- **Core fields:** `cache_url` (`HARNESS_CACHE_URL`, default `"sqlite:///.harness/cache.db"`), `mem0_backend` (`"local"` | `"cloud"`), `trace_dir` (`".harness/traces"`), `max_sessions` (default `1000`, enforced on Studio runs).
- **Scaled deployment fields:** `database_url`, `db_pool_size` (`10`), `db_max_overflow` (`20`), `db_pool_pre_ping` (`True`), `redis_cluster_nodes` (`"host:port,..."`, parsed via `.parsed_redis_cluster_nodes()`), `qdrant_url`, `studio_host`, `studio_port`, `otel_service_name`, `otel_otlp_endpoint`.
- **Helpers:** `load_settings(env_file=".env", **overrides)`, `get_settings()`, and `clear_settings_cache()`.

### 1.4 Extensible v3.0 Plugin System (`harness.plugins`)
- **Registry & Hooks (`harness.plugins.base`):** `Plugin` ABC (`initialize`, `shutdown`, `health_check`, `reconfigure`), `PluginType` (`cache`, `executor`, `guard`, `memory`, `trace_writer`, `provider`, `custom`), `PluginRegistry` (topological dependency sort + reverse shutdown), and `LifecycleHook` (`session_started`, `guard_triggered`, `tool_executed`, `run_completed`).
- **Executor Plugins (`harness.plugins.executors`):** `ToolExecutorPlugin`, `ThreadPoolExecutorPlugin`, `ProcessPoolExecutorPlugin`, `DistributedExecutorPlugin`, `LambdaExecutorPlugin`, `ContainerExecutorPlugin` (`Harness(..., executor_plugin=..., tool_executors={...})`).
- **Guard Plugins (`harness.plugins.guards`):** Priority-ordered `GuardPlugin` (`DataPolicyGuard`, `CostGuard`, `RateLimitGuard`, `SemanticSimilarityGuard`, `LLMClassifierGuard`).
- **Memory & Trace Plugins (`harness.plugins.memory`, `harness.plugins.trace_writers`):** `MemoryPlugin` (`LocalMem0MemoryPlugin`, `CloudMem0MemoryPlugin`, `ChromaMemoryPlugin`, `PgVectorMemoryPlugin`, `PineconeMemoryPlugin`, `WeaviateMemoryPlugin`, `RedisVectorMemoryPlugin` with `.guarded_add()`) and stream-native `MultiplexTraceWriter` (background periodic flushing `batch_size=100`/`flush_interval_ms=500`, `max_queue_size`, `backpressure=True|False`, `writer_timeout_ms`, graceful `shutdown(timeout_ms=...)`, and `.metrics_snapshot()`) fanning out across `jsonl`, `s3`, `datadog`, `cloudflare_logpush`, `loki`, `kafka`, and `webhook`.
- **Async Spans & Flush Tuning (`Harness` / `Session`):** `async with harness.trace_span("op.name", attributes={...}) as span:` (`TraceSpanCompleted`) automatically records duration and outcome; `Harness(..., trace_flush_interval_ms=...)` and `harness.session(..., trace_flush_interval_ms=...)` tune flush cadence per environment/session.
- **YAML Config & Hot-Reload (`harness.plugins.config`):** `PluginManager.from_yaml(...)`, `Harness.from_config(path)`, `hot_reload()`, `substitute_env_vars()`, and `validate_plugin_config_file()`.

### 1.5 OpenTelemetry-First Observability (`harness.telemetry`, `harness.studio.observability`)
- **W3C Trace Context & Baggage (`harness.telemetry`):** `start_span(name, component=..., kind=..., attributes=...)`, `@traced(span_name, component=...)`, `baggage_scope(session_id=..., user_id=...)`, `inject_w3c_headers(headers)`, `extract_w3c_headers(headers)`, `extracted_context_scope(headers)`, `get_telemetry_collector()`, `parse_traceparent()`, and `parse_baggage()`. Parent-child spans and `traceparent`/`baggage` propagate automatically across `Session`, guards, cache lookups, tool execution, `SubAgentSpawner`, `ProviderRegistry` HTTP headers, and `MCPProxy` / `SubprocessMCPUpstream`.
- **Vendor-Neutral Exporters (`OpenTelemetryConfig`, `configure_opentelemetry`):** Resolves `OTEL_SERVICE_NAME`, `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_HEADERS`, `OTEL_EXPORTER_JAEGER_AGENT_HOST`/`PORT`, and `OTEL_TRACES_EXPORTER` (`otlp`, `jaeger`, `honeycomb`, `datadog`, `newrelic`, `console`/`stderr`, `auto`), exporting structured `[otel-dev]` spans to `stderr` when running locally with zero SDK dependencies.
- **Full `HarnessMetrics` Telemetry Suite:** Captures latency percentiles (`p50`/`p95`/`p99` per tool, guard, and cache backend via `COMPONENT_METERS`), call counters by outcome & provider/model, cache stats (`harness_cache_hit_rate`, evictions/rate, hit/miss latencies), guard checks/rejection rates/reason codes, token & USD cost attribution (`by_model`, `by_provider`, `per_session`), taint tracking (`taint_events`, `tainted_writes_blocked`, `cascade_count`), and error rates (by tool, error type, and guard).

### 1.6 Declarative Workflow DAGs (`harness.workflows`)
- **Models & Validation (`harness.workflows.models`, `harness.workflows.loader`):** `WorkflowDefinition`, `WorkflowNode` (`TOOL_CALL`, `BRANCH`, `LOOP`, `PARALLEL`, `MERGE`, `HUMAN_APPROVAL`), `WorkflowEdge`, `NodeGuardConfig`, `MergeStrategy` (`sum`, `avg`, `min`, `max`, `count`, `concat`, `flatten`, `merge_dict`, `pick_first`, `pick_last`, `all`), `parse_workflow_yaml()`, `load_workflow_file()`, and `validate_workflow_file()` (enforcing strict acyclic DAG invariants via Kahn's topological sort).
- **Expressions & Visualization (`harness.workflows.expr`, `harness.workflows.visualize`):** AST-sandboxed Jinja2-style evaluator (`evaluate_expression`, `render_template_value`) supporting `if ... then ... else ...`, `{{ ... }}` templates, filters, and dotted lookups; `render_mermaid()` and `render_graphviz()` generate Mermaid flowcharts and Graphviz DOT graphs.
- **DAG Execution Engine (`harness.workflows.engine`):** `WorkflowEngine(harness)` schedules ready dependency waves in parallel via `anyio`, enforces per-node guards/timeouts/retries through `Session.execute()`, evaluates conditional branches (`expression` or `decision_tool`), runs iterative loops (`until`/`max_iterations` including nested human approvals), aggregates parallel branches with `MERGE`, and supports pause/resume (`WorkflowCheckpoint`, `engine.resume()`).

### 1.7 Phase 2 Orchestration: A2A v1.0, Supervisor, HITL Approvals, & Bounded Sub-Agents
- **Agent2Agent Protocol (`harness.a2a`):** `AgentCard` (`/.well-known/agent-card.json` discovery), `A2AMessage` (`delegate_task`, `request_info`, `async_result`, `reply_to_message_id`, `deadline_ms`), `A2ATaskRecord` lifecycle (`submitted` -> `working` -> `completed` | `failed` | `rejected`), `A2ARouter` (OAuth/token scope enforcement via `TokenScopeVerifier`, transparent timeouts & retries, W3C `start_span`/`extracted_context_scope`), and `A2AAgentClient`.
- **Supervisor Agent (`harness.agents.supervisor`):** `SupervisorAgent` delegates tasks over A2A to isolated `WorkerAgentSpec` sessions (`OrchestrationPattern.SEQUENTIAL`, `FAN_OUT_FAN_IN`, `DYNAMIC`) with LLM or custom routing classification, latency/cost SLA monitoring, LLM-as-judge/custom quality scoring, and `FailurePolicy` (`retry`, `escalate`, `fail`).
- **HITL Approval Workflows (`harness.approvals`):** `ApprovalCheckpoint` (suggested action, selectable `ApprovalChoice` alternatives, `deadline_ms`, `escalation_target`), pluggable notification adapters (`InAppNotifier`, `WebhookNotifier`, `SlackNotifier`, `TeamsNotifier`, `EmailNotifier`), `ApprovalAuditStore` (SQLite + in-memory queryable compliance log), and `ApprovalWorkflowManager` (coroutine wakeup + automatic timeout escalation).
- **Bounded Sub-Agent Budget Carving (`harness.agents.spawner`, `Budgets`):** `Budgets.cost_budget_usd`, `BudgetCarveFractions`, per-dimension `carve_child_budgets()`, actual child usage billing & unused budget return, monotonic taint propagation, and `escalation_policy` (`"escalate" | "return_error" | "raise"`).

---

## 2. Core Data Models & `ReasonCode`

`ReasonCode` (`StrEnum`) values asserted by eval fixtures and trace consumers:
- **Parse & Schema:** `UNPARSEABLE_OUTPUT`, `SCHEMA_INVALID`, `OUTPUT_SCHEMA_INVALID`, `OUTPUT_TOO_LARGE`
- **Contracts & Policy:** `TOOL_NOT_FOUND`, `TOOL_NOT_ALLOWED`, `ARG_POLICY_VIOLATION`, `TAINTED_WRITE_BLOCKED`, `PRECONDITION_FAILED`, `POSTCONDITION_FAILED`
- **Budgets & Limits:** `BUDGET_STEPS`, `BUDGET_TOOL_CALLS`, `BUDGET_TOKENS`, `BUDGET_WALL_TIME`, `RATE_LIMITED`, `REPAIR_EXHAUSTED`
- **Resilience:** `LOOP_DETECTED`, `CIRCUIT_OPEN`, `TOOL_TIMEOUT`, `TOOL_ERROR`

---

## 3. Caching, Replay & MCP Proxy APIs

- **Cache Backends (`harness.cache`):** `SQLiteCache(path)` (configured for single-server deployments with WAL `PRAGMA busy_timeout=5000`, `cache_size=-64000`, `synchronous=NORMAL`, writer mutex, and `BEGIN IMMEDIATE` transactions), `RedisCache(url)` (recommended for distributed/multi-node instances via optional extra `agent-harness[redis]`), `MemoryCache()`, and `cache_from_url(url)`.
- **Time-Travel Replay, Async Trace I/O & Dead Letter Queue (`harness.trace`):** `TraceReplayEngine().replay(events, from_step=N, registry=...)` / `.replay_sync(...)` reconstructs state up to `from_step` via `apply_diff` without re-executing steps `< from_step`. High-throughput async sessions (`harness.session(..., async_trace=True)`) and Studio runs use `AsyncJsonlSink` (lock-free background writer batching JSONL writes off the event loop with guaranteed drain on `aclose()` / `async with`) and `read_trace_async(path)`. `TraceDeadLetterQueue` (`dlq=...` / `Harness(..., trace_dlq=...)`) captures failed trace writes to disk or bounded memory and supports `replay_to_sink()`.
- **MCP Proxy & Data Servers (`harness.adapters.mcp_proxy`, `harness.plugins.data`):** `MCPProxy` (with `fallbacks=...`, `register_fallback()`, `health_check()`, `MCPUnavailableError` graceful degradation), `SubprocessMCPUpstream`, `MCPSdkUpstream` (optional extra `agent-harness[mcp]`), `MCPProxyPolicy`, `load_mcp_policy(path)`, `build_sql_mcp_server(...)`, and `build_fs_mcp_server(...)`.

---

## 4. Studio Control Plane API (`harness.studio`)

REST & SSE endpoints exposed by `create_fastapi_app(...)` / `StudioServer` (with FastAPI `lifespan` resource draining, pooled `HttpxJsonClient` when `httpx` is installed, `anyio.to_thread.run_sync` isolation around sync filesystem/DuckDB/JSONL handlers, and zero-dependency async fallback when FastAPI is not installed):

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` | `GET` | Concurrent subsystem readiness probe (`cache`, `mem0`, `mcp_proxy`, `trace_dlq`; returns `200` healthy/degraded or `503` unhealthy via `harness.studio.health`) |
| `/metrics` | `GET` | Prometheus text exposition (`harness_session_duration_ms`, `harness_tool_calls_total`, `harness_cache_hit_rate`, `harness_circuit_breaker_trips`, `harness_taint_blocks`, `harness_taint_events_total`, `harness_taint_cascades_total`, `harness_guard_checks_total`, `harness_tokens_total`, `harness_cost_usd_total`, HTTP p50/p95/p99) |
| `/api/metrics` | `GET` | JSON percentile latency (p50/p95/p99 per tool/guard/cache/HTTP), error rates, cache evictions/latencies, guard rejections, cost attribution, taint cascades, and OpenTelemetry status |
| `/api/providers` | `GET` / `POST` | List/save BYOK provider configs (including expiration/refresh metadata & breaker states) |
| `/api/providers/audit` | `GET` | Read credential-free provider usage, token rotation, rate-limit, and failover audit log |
| `/api/skills` | `GET` / `POST` | List or author `SKILL.md` bundles (`name`, `allowed_tools`, `taint_policy`, instructions) |
| `/api/agents` | `GET` / `POST` | List or register sub-agent personas pinned to a skill |
| `/api/tools` | `GET` | Inspect registered tools (`side_effect`, `untrusted`, `allow_when_tainted`, `requires`) |
| `/api/workspace/files` | `GET` | List safe sandboxed workspace files (`.csv`, `.parquet`, `.duckdb`, folders, source) |
| `/api/workspace/mount` | `POST` | Mount files/folders or `@path` mentions into `mcp-sql`/`mcp-fs` and extract schemas |
| `/api/workspace/upload` | `POST` | Upload browser-dropped files/folders safely inside workspace root and auto-mount |
| `/api/memories` | `GET` / `POST` | Query or store local Mem0 entries (`user_preference`, `domain_fact`, `failure_lesson`) |
| `/api/runs` | `GET` / `POST` | Search past `.harness/traces/*.jsonl` runs or start a new guarded run (`plan`/`supervised`/`autonomous`) |
| `/api/runs/{run_id}` | `GET` | Retrieve run summary, trace stats, current state diffs, checkpoint & pending call |
| `/api/runs/{run_id}/stream` | `GET` | Multiplexed SSE stream emitting `reasoning_delta`, `token_delta`, and typed `harness_event` (supports `Last-Event-ID`) |
| `/api/runs/{run_id}/resume` | `POST` | Resolve `HALTED_NEEDS_HUMAN` via `approve`, `edit` (`edited_args`), or `deny` |
| `/api/runs/{run_id}/replay` | `GET` | Inspect deterministic step-by-step state reconstruction from `?from_step=N` |
| `/api/runs/{run_id}/fork` | `POST` | Branch a new deterministic run from step $N$ with optional task/args/state overrides |
| `/api/runs/{run_id}/turn` | `POST` | Continue a completed (`done`) run with a multi-turn follow-up (`Session.continue_turn`) |
| `/api/runs/{run_id}/export-fixture` | `POST` | Export completed or halted run (`model_turns`, `tool_stubs`, `turns`, `assert`) to `evals/fixtures/<category>/<fixture_id>.yaml` |
| `/.well-known/agent-card.json` | `GET` | A2A v1.0 Agent Card discovery endpoint (`AgentCard`) |
| `/a2a/messages` | `POST` | Dispatch an `A2AMessage` across registered A2A agents with OAuth scope checks |
| `/a2a/tasks/{task_id}` | `GET` | Inspect `A2ATaskRecord` state, attempts, latency, and lifecycle history |
| `/api/approvals` | `GET` | List pending `ApprovalCheckpoint` requests awaiting human review |
| `/api/approvals/{checkpoint_id}/decide` | `POST` | Submit human `approve` / `edit` / `deny` decision or select an alternative choice |
| `/api/approvals/audit` | `GET` | Query immutable `ApprovalDecision` audit trail |

---

## 5. CLI Commands (`harness`)

### `harness eval`
Runs unwrapped vs. harness-wrapped fixtures and enforces regression gates:
```bash
# Offline deterministic chaos suite (scripted catch rate)
harness eval evals/suite.yaml --min-pass-rate 0.95 --baseline evals/baseline.json

# v2.0 adversarial suite (28 cases: SQL injection, traversal, taint, sub-agent budgets, modes)
harness eval evals/v2_suite.yaml --min-pass-rate 0.95

# Live-mode multi-trial cassette replay (task success rate with 95% Wilson CI)
harness eval evals/live_suite.yaml --mode live --cassette-dir evals/cassettes --trials 3
```
Flags: `--mode [scripted|live]`, `--min-pass-rate FLOAT`, `--baseline PATH`, `--save-baseline PATH`, `--trials INT`, `--cassette-dir PATH`, `--provider [openai|anthropic]`, `--model STR`, `--record`, `--json`.

### `harness replay`
Reconstructs session state up to step `N` via `apply_diff` and displays trace step modes and diffs:
```bash
harness replay <run_id> --from-step 2 --trace-dir .harness/traces [--json]
```

### `harness bench-cache`
Measures SQLite WAL cache hit rate and p50/p95 latencies across high-repeat and low-repeat workloads:
```bash
harness bench-cache --calls 200 [--json]
```

### `harness bench-load`
Runs concurrent multi-session stress (`concurrent_sessions`), SQLite WAL write contention (`cache_write_contention`), and Mem0 cosine vector search scale (`mem0_search_scale`) load benchmarks:
```bash
harness bench-load --sessions 24 --cache-ops 30 --mem0-corpus 2500 --queries 50 [--json]
```

### `harness config validate`
Validates declarative v3.0 plugin YAML files (`plugins`, `cache_primary`, `tool_executor`, `guards`, `memory`, `trace`), `${ENV_VAR}` placeholders, version constraints, and dependency order:
```bash
harness config validate harness.plugins.yaml [--strict-env] [--json]
```

### `harness workflow validate` & `harness workflow visualize`
Validates declarative workflow DAG YAML definitions (schema, references, acyclicity) and exports Mermaid or Graphviz DOT diagrams:
```bash
harness workflow validate pipeline.yaml [--strict-env] [--json]
harness workflow visualize pipeline.yaml --format mermaid [-o pipeline.mmd]
harness workflow visualize pipeline.yaml --format dot [-o pipeline.dot]
```

### `harness mcp-proxy`
Wraps an upstream MCP server over stdio or HTTP/SSE behind `Session.execute()` guards:
```bash
harness mcp-proxy --policy policy.yaml -- python my_mcp_server.py
harness mcp-proxy --policy policy.yaml --transport sse --port 8765 -- python my_mcp_server.py
```

### `harness mcp-sql` & `harness mcp-fs`
Launches guarded read-only SQL/DuckDB or sandboxed workspace filesystem MCP servers:
```bash
harness mcp-sql --db analytics.duckdb --engine duckdb --transport stdio
harness mcp-fs --workspace ./workspace --transport stdio
```

### `harness ui`, `harness backend` & `harness frontend`
Runs the Studio UI and backend control plane together or as separate processes:
```bash
# Unified Studio (backend API + DeepSeek-style frontend on :8080)
harness ui --host 127.0.0.1 --port 8080 --workspace .

# Separated processes (API-only backend with CORS + standalone frontend/ server)
harness backend --host 127.0.0.1 --port 8080 --workspace . --cors-origin http://127.0.0.1:3000
harness frontend --host 127.0.0.1 --port 3000 --api-url http://127.0.0.1:8080
```
