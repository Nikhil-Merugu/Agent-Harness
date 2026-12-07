# System Architecture: `agent-harness`

## 1. Architectural Thesis

`agent-harness` treats **the LLM as a stochastic compiler** and **the harness as the deterministic CPU**. It decouples **control flow** (owned by your existing LangGraph, OpenAI/Anthropic SDK loop, or MCP client) from **execution governance** (owned by `Session.execute()`). No LLM runs inside the guard path.

```text
+-----------------------------------------------------------------------+
|  Caller's Agent Loop (OpenAI/Anthropic SDK, LangGraph, MCP Client)    |
+-----------------------------------+-----------------------------------+
                                    |  ToolCall(call_id, tool, raw_args)
                                    v
+-----------------------------------------------------------------------+
|  Adapters:  @harness.tool Decorator  |  Session.execute()  | MCPProxy |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+=======================================================================+
|                       Session.execute(tool_call)                      |
|                                                                       |
|  1. Registry Lookup         ---> Unregistered tool -> TOOL_NOT_FOUND  |
|  2. Parse & Schema Guard    ---> Bad JSON / NaN / extra="forbid"      |
|  3. Pre-Flight Contracts    ---> requires=[...] & read-only predicates|
|  4. Policy & Taint Guard    ---> Arg policies & tainted WRITE blocks  |
|  5. Budget & Rate Guard     ---> Steps, tokens, wall-ms, per-tool cap |
|  6. Cycle & Breaker Guard   ---> (tool, args, state) loop / OPEN?     |
|  7. Canonical Cache Lookup  ---> PURE / TTL-valid READ -> Ok(cached)  |
|  8. Isolated Executor       ---> anyio fail_after + thread offload    |
|  9. Post-Flight & Commit    ---> Output schema, taint ratchet, state  |
|                                  diff, cache write, JSONL trace flush |
+=======================================================================+
         |                          |                         |
         v                          v                         v
     Ok(value)              ContractViolation          Halt(checkpoint)
   (to agent loop)      (1-line REPAIR feedback)    (resumable pause gate)
```

In addition, `Session.finalize(raw_output)` validates the model's final text/JSON response against an optional `output_schema: type[BaseModel] | None`, returning a bounded `REPAIR` `ContractViolation` on malformed final deliverables.

---

## 2. Guard Ordering Rationale

Guards run in strict order from **stateless/microsecond checks** to **stateful/I/O operations**:

1. **Tool Lookup & Schema (`guards/schema.py`):** Accepts dict or raw JSON string inputs, rejects duplicate JSON keys, `NaN`, `Infinity`, oversized payloads, type-coercion traps (`ConfigDict(strict=True)`), and undeclared keys (`extra="forbid"`). Failed checks increment `repairs` and transition to `REPAIR_EXHAUSTED` (`Halt`) once `budgets.max_repairs` is reached.
2. **Pre-Flight Contracts (`guards/contracts.py`):** Verifies `requires=[...]` tool dependencies (checking that prerequisite tools actually succeeded in this session) and evaluates custom Python predicates `(call, state_snapshot) -> ContractViolation | None` on an isolated copy of `SessionState`. Exceptions raised inside user contracts are caught and surfaced cleanly rather than leaking raw tracebacks.
3. **Policy & Taint (`guards/policy.py`, `guards/taint.py`):** Enforces arg policies (e.g., `url_domain_allowlist`, SQL keyword filters) and prevents untrusted-data-driven privilege escalation by blocking `WRITE` tools once `session.is_tainted` is `True` unless `allow_when_tainted=True`.
4. **Budgets & Per-Tool Limits (`guards/budget.py`):** Enforces `max_steps`, `max_tool_calls`, `max_tokens`, monotonic `max_wall_time_ms`, and `per_tool_max_calls` / `ToolSpec.max_calls` *before* touching downstream tools.
5. **Cycle Detection & Circuit Breaker (`guards/cycle.py`, `guards/breaker.py`):** Halts deterministic loops (`LOOP_DETECTED`) and short-circuits failing downstream dependencies (`CIRCUIT_OPEN`). Guard rejections never trip the downstream breaker; only execution timeouts/errors do.
6. **Canonical Cache (`cache/base.py`, `cache/sqlite.py`, `cache/redis.py`):** Checked **after** authorization, taint, and budgets so an unauthorized or budget-exceeding call is never served from cache.

---

## 3. Core Subsystems

### 3.1 Canonical Hashing (`core/hashing.py`)
All cache keys, state hashes, and cycle-detector signatures rely on `canonical_json(value)` + `SHA-256`:

1. **Rejects invalid values:** `NaN`, `Infinity`, non-string dictionary keys, duplicate JSON keys (via `strict_json_loads`), circular references, lone UTF-16 surrogates, nesting depth `> 64`, and serialized JSON payloads `> 1 MiB`.
2. **Normalizes edge types deterministically:**
   - `-0.0` is normalized to `0.0`.
   - `Decimal` rejects non-finite values and normalizes exponent/trailing zeros (`Decimal("1.500") == Decimal("1.5")`).
   - `UUID` serializes to canonical lowercase string form.
   - `datetime` with timezone converts to UTC ISO-8601; naive `datetime` and `date` serialize to ISO-8601.
3. **Key formulas:**
   - **Args Hash (`args_hash`):** `sha256(canonical_json({"tool": tool_name, "version": tool_version, "args": normalized_args}))`
   - **Cache Key (`compute_cache_key`):** `sha256(canonical_json({"tool": spec.name, "version": spec.version, "args": args_dict, "state_deps": {k: state.get(k) for k in spec.depends_on_state}}))`
   - **Cycle Key (`CycleDetector`):** `(tool_name, args_hash, state_hash)`

### 3.2 Side-Effect Classification & Fail-Closed Taint Model
`@harness.tool` defaults to `side_effect=SideEffect.WRITE` so unannotated tools get maximum protection:

| `SideEffect` | Default `untrusted` | Cached? | Auto-Retryable? | Behavior When Session Is Tainted |
| :--- | :--- | :--- | :--- | :--- |
| `PURE` | `False` (enforced) | Yes (per version + `depends_on_state`) | Yes (when idempotent) | Allowed |
| `READ` | `True` (opt-out: `untrusted=False`) | Yes (when `ttl_seconds` configured) | Yes (when idempotent) | Allowed; untrusted outputs latch `is_tainted=True` (including errors) |
| `WRITE` | `False` | **Never** | **Never** | Blocked (`TAINTED_WRITE_BLOCKED`) unless `allow_when_tainted=True` |

- Taint is **sticky** across pure/trusted calls once set and **preserved across checkpoints and time-travel replay**.
- **Secondary Heuristic Scanners (`guards/taint.py`):** `detect_injection_signals()` (prompt-injection phrases + SQL injection payloads on `SideEffect.READ`), `detect_json_structure_drift()` (top-level key shifts across web/READ responses), and `detect_shell_metacharacters()` (shell operators inside filesystem/command `WRITE` args) log `guard="taint.scanner"` trace events, automatically taint suspicious `READ` responses (`heuristic_taint=True`), and optionally block shell-metacharacter FS writes (`block_heuristic_shell_writes=True`) without replacing primary source-based taint guarantees.
- **Non-Blocking Blast Radius Logging (`SecurityIncidentLogger`):** Whenever `ReasonCode.TAINTED_WRITE_BLOCKED` fires, `Session` enqueues a structured `TaintIncident` (`args_hash`, `taint_sources`, `heuristic_signals`, `mode`) onto a background daemon writer (`security_incidents.jsonl`) plus `session.security_incidents` with zero event-loop blocking.
- On a cache hit for an untrusted `READ`, taint propagation, `requires` completion tracking, and `state_updater` still execute deterministically.

### 3.3 Per-Tool Circuit Breaker (`guards/breaker.py`)
Each tool maintains an independent monotonic state machine:

```text
  [CLOSED] --- (consecutive_failures >= threshold) ---> [OPEN]
     ^                                                    |
     |                                    (monotonic elapsed >= cooldown_ms)
(probe succeeds)                                          v
     +------------------ [HALF_OPEN] <--------------------+
                              |
                       (probe fails) ---> [OPEN]
```

- **Guard rejections do not increment failures:** `SCHEMA_INVALID`, `PRECONDITION_FAILED`, `TAINTED_WRITE_BLOCKED`, etc. return before execution and leave `consecutive_failures` unchanged.
- **Instant fail-fast when `OPEN`:** Rejects with `CIRCUIT_OPEN` without invoking `ToolExecutor`.

### 3.4 Session Lifecycle & Checkpointing
```text
              +---> [DONE] (normal completion via session.finish())
              |
[RUNNING] ----+---> [HALTED_NEEDS_HUMAN] (LOOP_DETECTED, CIRCUIT_OPEN, REPAIR_EXHAUSTED, policy) --+
   ^          |                                                                                    |
   |          +---> [BUDGET_EXCEEDED] (steps, tool_calls, tokens, wall_time_ms) -------------------+
   |          |                                                                                    |
   |          +---> [ABORTED] / [FAILED] (non-resumable terminal states)                           |
   |                                                                                               |
   +----------------------- Session.from_checkpoint(..., state_patch, budget_override) <-----------+
```

`Session.to_checkpoint()` produces a canonical JSON-validated `Checkpoint` (version 1) capturing status, step/call/token counters, completed prerequisites, taint state & sources, cycle counts, circuit-breaker state, and full domain `SessionState`. Resuming restores exact counters and prevents resuming non-resumable (`DONE`/`ABORTED`/`FAILED`) or tampered checkpoints.

### 3.5 State Diffing, Caching & Time-Travel Replay
- **Domain State Isolation (`core/state.py`):** Internal metrics (`steps`, monotonic elapsed time, sequence numbers) live outside `SessionState` so wall-clock jitter never blinds cycle detection. Every write tool `state_updater` produces a sorted shallow diff (`{"set": {...}, "removed": [...]}`).
- **SQLite WAL Cache (`cache/sqlite.py`):** Stores `tool_cache` (with `expires_at_ms`, `hit_count`) and `checkpoints` in WAL mode (`PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000; PRAGMA cache_size=-64000;`) with `isolation_level=None` and every mutation serialized behind a process-local writer mutex + explicit `BEGIN IMMEDIATE` transactions.
- **Deployment Scope & Distributed Caching (`cache/redis.py`):** SQLite WAL is recommended for **single-server deployments** (file-level single-writer constraint). For multi-worker processes or distributed/multi-region harness deployments, configure `RedisCache` (`pip install "agent-harness[redis]"`) implementing the identical `CacheBackend` protocol.
- **Time-Travel Replay (`trace/replay.py`) & Non-Blocking Trace Writer (`trace/writer.py`):**
  - `JsonlSink` provides synchronous line-by-line writes for CLI/sync scripts; high-throughput async sessions (`harness.session(..., async_trace=True)`) and the Studio backend use `AsyncJsonlSink` + `read_trace_async()`, queuing serialized lines onto a lock-free `queue.SimpleQueue` drained by a dedicated background writer thread in coalesced batches (`batch_size=64`) with clean `flush()` / `aclose()` draining so event-loop turns never block on disk I/O.
  - `TraceReplayEngine` replays events `< from_step` via `apply_diff`, verifying state hashes and restoring `is_tainted` + `completed_tools` with **zero live tool calls**, then either serves remaining trace events or re-executes steps `>= from_step` live against a provided `ToolRegistry`.

### 3.6 MCP Protocol Boundary (`adapters/mcp_proxy.py`)
`MCPProxy` wraps an upstream MCP server (`SubprocessMCPUpstream` stdio JSON-RPC 2.0, `MCPSdkUpstream` via optional `mcp>=1.0`, or HTTP+SSE `/sse` + `/messages` and `/mcp`) or exposes local `@harness.tool` functions directly:
- Filters `tools/list` to registered and policy-allowed tools only.
- Routes every `tools/call` through `Session.execute()`.
- Rejects unregistered tools at the proxy boundary with `ReasonCode.TOOL_NOT_FOUND` without forwarding to upstream.

---

## 4. v2.0 Plugin Architecture & BYOK Security Model (Milestones 11–14)

```text
+-----------------------------------------------------------------------------+
|   harness ui  (FastAPI Control Plane / Zero-Dep HTTP+SSE + 4-Panel SPA)      |
|   BYOK Vault (~/.harness/credentials.json, 0600) | Mode Selector | SSE       |
+--------------------------------------+--------------------------------------+
                                       | ExecutionMode (plan | supervised | autonomous)
                                       v
+-----------------------------------------------------------------------------+
|  4-Slot Context Assembler & Mem0 Guard (src/harness/context/)                |
|  SystemPolicy -> ActiveSkill -> PinnedSessionState -> RollingTraceWindow    |
|  * Truncates tool outputs at 75% max_tokens -> [Truncated: see trace #N]    |
|  * Local Mem0 (embedded Qdrant + SQLite): blocks add() when tainted/secrets |
+--------------------------------------+--------------------------------------+
                                       | Active Skill masks ToolRegistry
                                       v
+-----------------------------------------------------------------------------+
|  MCP Data Connectors & Bounded Sub-Agents                                    |
|  * ReadOnlySqlConnector (sql_server): SELECT/WITH/EXPLAIN only, LIMIT 500   |
|  * WorkspaceFsConnector (fs_server): is_relative_to(root), drafts-only write|
|  * SubAgentSpawner: <=40% parent budget slice, 1-way taint, parent_run_id   |
+-----------------------------------------------------------------------------+
```

### 4.1 BYOK Credential Vault, Rotation, Audit Log & Failover (`src/harness/providers/`)
- **`ProviderRegistry`** unifies OpenAI, DeepSeek, Anthropic, OpenRouter, and local Ollama (`http://localhost:11434/v1`) behind one typed async interface with pooled `HttpxJsonClient` support and zero-leak telemetry:
  - **Automatic Credential Rotation (`CredentialVault.rotate` & `CredentialRefresher`):** `ProviderConfig` tracks optional `expires_at_ms`, redacted `refresh_token`, and `rotation_version`; expiring OAuth/STS tokens refresh automatically before calls and persist cleanly with `0600` POSIX permissions.
  - **Per-Provider Token-Bucket Rate Limiting (`TokenBucketRateLimiter` / `RedisTokenBucketRateLimiter`):** Supports local monotonic token buckets and distributed Redis counters (`INCR` + `PEXPIRE`) per provider.
  - **Per-Provider Circuit Breaker & Failover:** Reuses `CircuitBreaker` (`CLOSED -> OPEN -> HALF_OPEN`) per `ProviderName` and automatically fails over across `fallback_providers` when a primary provider hits quota (`ProviderRateLimitError`), errors, or trips `ProviderCircuitOpenError`.
  - **Credential-Free Audit Log (`ProviderAuditLogger`):** Writes structured JSONL entries (`provider`, `model`, `actor`, `run_id`, `event`, `latency_ms`, `input_tokens`, `output_tokens`) to `~/.harness/provider_audit.jsonl`, scrubbing any secrets before disk append and exposing redacted summaries via `GET /api/providers/audit`.
- **Credential Vault Security (`CredentialVault`):**
  - Stores BYOK keys and refresh tokens exclusively in `~/.harness/credentials.json` with strict `0600` POSIX permissions (`S_IRUSR | S_IWUSR`) or environment variables (`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_BASE_URL`).
  - Keys use Pydantic `SecretStr` in memory (`api_key_masked` / `has_refresh_token` shown in UI/CLI via `mask_secret`).
  - **Zero trace leakage:** `payload_contains_secrets()` guards persistent Mem0 writes, Studio API/trace serialization, and provider audit logs so credentials never land in `SessionState` or `.jsonl` traces.

### 4.2 Deterministic Context Assembler & Local Mem0 (`src/harness/context/`)
- **`ContextAssembler` (`assembler.py`):** Compiles a deterministic 4-slot prompt window (`SystemPolicy -> ActiveSkill -> PinnedSessionState -> RollingTraceWindow`). Once token estimates cross **75%** of `Budgets.max_tokens`, oldest verbose tool outputs are deterministically replaced with trace pointers (`[Truncated: see trace step #N]`).
- **`LocalMem0Adapter` (`mem0_adapter.py`, `agent-harness[mem0]`):** Wires embedded Qdrant (`.harness/mem0_qdrant`) + local SQLite history (`.harness/mem0_history.db`):
  - Enforces the 3 strict `MemoryType` categories (`user_preference`, `domain_fact`, `failure_lesson`).
  - **Taint firewall:** Blocks `add()` whenever `session.is_tainted == True` (`ReasonCode.TAINTED_WRITE_BLOCKED`), preventing indirect prompt injection in untrusted inputs from poisoning persistent memory.
  - **Clean Qdrant lock teardown:** Registers `close()` on session shutdown (`memory.vector_store.client.close()`) so consecutive sessions never hit embedded Qdrant folder lock collisions.
  - **Live-free replay:** Emits `MemoryRetrieved` events into the JSONL trace; `TraceReplayEngine` / `LocalMem0Adapter.replay_from_trace()` reconstructs memory snapshots without querying Qdrant live.

### 4.3 Pluggable MCP Data Connectors (`src/harness/plugins/data/`)
- **`ReadOnlySqlConnector` (`sql_server.py`):** Exposes `query_sql(sql)` and `inspect_schema()` over `stdio` or Streamable HTTP MCP as `SideEffect.READ, untrusted=True`. Pre-flight SQL validation (comment/string stripping + keyword inspection + `sqlglot` AST check when `mcp-data` extra is installed) rejects `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `ATTACH`, and stacked `;` statements with `ReasonCode.PRECONDITION_FAILED`, while `enforce_sql_limit()` appends `LIMIT 500` when absent.
- **`WorkspaceFsConnector` (`fs_server.py`):** Exposes `read_file`, `list_dir`, `search_text` (`SideEffect.READ, untrusted=True`) and `write_draft` (`SideEffect.WRITE, allow_when_tainted=True` confined strictly to `./drafts/`). Pre-flight validation (`resolve_workspace_path`, `resolve_draft_path`) blocks `../`, backslash traversal, null bytes, and absolute paths with `ReasonCode.PRECONDITION_FAILED`.

### 4.4 Declarative `SKILL.md`, Bounded Sub-Agents & Goal-Check (`src/harness/skills/`, `src/harness/agents/`)
- **`SkillRegistry` (`skills/loader.py`):** Parses YAML frontmatter (`name`, `description`, `allowed_tools`, `memory_scopes`, `budget_override`, `taint_policy`) + Markdown instructions. Activating a skill on a `Session` dynamically masks `ToolRegistry` so out-of-scope tools are rejected with `ReasonCode.TOOL_NOT_ALLOWED`.
- **`SubAgentSpawner` (`agents/spawner.py`):** Exposes `spawn_agent(role, task, skill_name)` which spawns an isolated child `Session`:
  - Atomically reserves carved child budgets (`<= 40%` of parent remaining steps/tokens via `carve_child_budgets` + `Session.reserve_child_budgets`) so concurrent sibling/grandchild spawns never over-commit parent capacity, and settles actual usage on completion (`consume_child_usage`).
  - Automatically halts the parent if child settlement breaches parent limits, and supports `escalate_budget_exceeded=True` to cascade any child/grandchild `BUDGET_EXCEEDED` immediately back up to the root session while preserving paired `ToolStarted`/`ToolFinished` trace invariants.
  - Propagates `parent.is_tainted` one-way to the child and links `parent_run_id` across JSONL trace events.
  - Enforces a configurable `max_depth` limit against recursive spawn attacks.
- **`GoalCheckVerifier` (`agents/goal_check.py`):** Validates final deliverables before `DONE` against an optional Pydantic output schema + custom predicate, returning `REPAIR` when incomplete.

### 4.5 Control Plane Execution Modes, Async Discipline & Lifespan (`src/harness/studio/`)
Enforced in `Session.execute()` and selectable live in `harness ui` / `harness backend`:
- **`PLAN`:** Rejects every `SideEffect.WRITE` call with `ReasonCode.TOOL_NOT_ALLOWED`.
- **`SUPERVISED`:** Pauses on any `SideEffect.WRITE` or tainted call into `RunStatus.HALTED_NEEDS_HUMAN` (persisting `pending_call` in `Checkpoint`) until the operator **Approves**, **Edits Arguments**, or **Denies** via `/api/runs/{run_id}/resume`.
- **`AUTONOMOUS`:** Executes end-to-end within configured `Budgets`, circuit breakers, and taint rules.
- **Non-Blocking Async Discipline, Observability & FastAPI `lifespan`:**
  - Sync tools wrapped by `Session.execute()` offload via `anyio.to_thread.run_sync`, while FastAPI/Studio routes offload all sync filesystem, YAML, DuckDB, and JSONL operations via `anyio.to_thread.run_sync` so the asyncio event loop never blocks.
  - `ProviderRegistry` prefers pooled `HttpxJsonClient` (`httpx.AsyncClient` with bounded connection/keep-alive limits) when `httpx` is installed, falling back to threaded `StdlibHttpJsonClient`.
  - `create_fastapi_app()` binds a FastAPI `lifespan` context manager (matching `StudioServer`'s shutdown `finally:` block) that initializes `app.state.http_client`, `app.state.cache`, and `app.state.metrics`, wires optional OpenTelemetry (`configure_opentelemetry` for FastAPI/Redis + Jaeger/OTLP via `agent-harness[observability]`), and awaits `StudioController.aclose()` cleanly on shutdown.
  - `HarnessMetrics` exposes live Prometheus metrics at `GET /metrics` (`harness_session_duration_ms` histogram + p50/p95/p99, `harness_tool_calls_total`, `harness_cache_hit_rate`, `harness_circuit_breaker_trips`, `harness_taint_blocks`, and HTTP request latencies/error rates) and JSON summaries at `GET /api/metrics`.

### 4.6 Portable Configuration & Scaled Deployment (`src/harness/config.py`, `examples/`)
- **Single-Server vs. Scaled Topology:**
  - **Single-Server (<10K DAU):** Zero external infrastructure — `SQLiteCache` in WAL mode (`PRAGMA busy_timeout=5000`, `cache_size=-64000`, `synchronous=NORMAL`, `BEGIN IMMEDIATE` writer serialization) paired with local embedded Qdrant/SQLite Mem0 and continuous WAL replication via [examples/deploy/litestream.yml](examples/deploy/litestream.yml).
  - **Multi-Replica Scaled Deployment:** Switch via [Settings](src/harness/config.py) (`HARNESS_*` environment variables and optional `.env` file, backed by `pydantic-settings` when `[deploy]` is installed or a zero-dependency `BaseModel` loader otherwise) to external PostgreSQL `async_sessionmaker` pooling (`database_url`, `db_pool_size`, `db_max_overflow`, `db_pool_pre_ping`), distributed Redis Cluster, remote Qdrant (`qdrant_url`, `mem0_backend="cloud"`), and capacity limits (`max_sessions`).
- **Deployment Assets & Migration Path:** [examples/scaled_deployment.py](examples/scaled_deployment.py) provides `build_postgres_pool_config` / `create_postgres_async_pool`, `build_redis_cluster_config` / `create_redis_cluster_client`, `render_kubernetes_manifest`, and offline `migrate_sqlite_to_postgres()` to export `tool_cache` and `checkpoints` rows from a Litestream-restored SQLite database into idempotent PostgreSQL DDL/UPSERT SQL alongside [examples/deploy/k8s-harness-studio.yaml](examples/deploy/k8s-harness-studio.yaml).

### 4.7 Resilience: Trace Dead Letter Queue, MCP Graceful Degradation & Health Checks
- **Trace Dead Letter Queue (`TraceDeadLetterQueue` in `src/harness/trace/writer.py`):** Failed writes on `JsonlSink`, `AsyncJsonlSink` background batches, or `Tracer.emit()` route serialized events to disk (`dlq_path`, e.g., `.harness/traces/dlq/failed_traces.jsonl`) with a bounded in-memory fallback buffer (`max_in_memory=1000`) when local storage is unavailable, and support `replay_to_sink()` recovery without losing events or breaking sequence numbering.
- **MCP Upstream Graceful Degradation (`MCPProxy` in `src/harness/adapters/mcp_proxy.py`):** When upstream MCP servers time out or disconnect (`MCPUnavailableError`), `MCPProxy` transitions cleanly to `degraded` mode without aborting `tools/list` or `tools/call`, serves registered local fallback handlers (`fallbacks=...` / `register_fallback()`) through the same `Session` guards, converts unbacked offline calls into structured `ContractViolation[TOOL_ERROR]` responses, and automatically recovers live bindings on reconnect.
- **Production Orchestrator Health Checks (`src/harness/studio/health.py`):** `GET /health` concurrently probes `check_cache()`, `check_mem0()`, `check_mcp_proxy()`, and `check_trace_dlq()` via `evaluate_health()`, returning HTTP `200` (`"healthy"` / `"degraded"`) or `503` (`"unhealthy"`) for Kubernetes readiness/liveness probes.
- **Load & End-to-End Validation (`evals/load_bench.py`, `tests/test_production_load_and_integration.py`):** `harness bench-load` exercises concurrent multi-session stress (`AsyncJsonlSink` + `SQLiteCache`), high-write cache contention under `BEGIN IMMEDIATE`, and large-corpus Mem0 similarity lookup latency alongside full end-to-end provider -> harness -> trace, live subprocess MCP proxy, and 3-turn disk checkpoint persistence integration suites.

---

## 5. Threat Model & Failure Modes

| Attack / Failure Vector | Architectural Mitigation | Residual Boundary / Non-Claim |
| :--- | :--- | :--- |
| **Indirect Prompt Injection** (instructions inside fetched emails/pages/DB/files) | Sticky `is_tainted=True` on untrusted `READ` blocks all external `WRITE` tools and persistent Mem0 `add()` writes (`TAINTED_WRITE_BLOCKED`), and propagates into child sub-agents. | Does not block data encoded in allowed `READ` query params unless constrained by `url_domain_allowlist` / arg policies. |
| **SQL Injection & DDL/DML** (`DROP`, `DELETE`, `ATTACH`, `;` stacking) | Pre-flight statement splitter, keyword guard, and `sqlglot` AST check reject destructive queries with `PRECONDITION_FAILED` before connecting to DuckDB/SQLite. | Does not rewrite schema permissions inside external DBs configured with write credentials outside the connector. |
| **Path Traversal & Sandbox Escape** (`../../.env`, `/etc/passwd`, `..\\`) | `resolve_workspace_path()` / `resolve_draft_path()` enforce `Path.resolve().is_relative_to(root)` and restrict tainted writes to `./drafts/`. | Protects calls routed through `WorkspaceFsConnector` / `@harness.tool`; unwrapped file I/O is outside the boundary. |
| **Recursive Sub-Agent & Budget Drain** | `SubAgentSpawner` carves `<= 40%` remaining budget per child, deducts actual usage from parent, and enforces `max_depth`. | Sub-agents must execute through `SubAgentSpawner` / `Session.execute()` rather than raw `subprocess` spawns. |
| **PLAN Mode Privilege Escalation** | `ExecutionMode.PLAN` and `SkillDefinition.allowed_tools` enforce fail-closed `TOOL_NOT_ALLOWED` inside `Session.execute()`. | Relies on callers launching read-only sessions in `ExecutionMode.PLAN` rather than trusting prompt instructions alone. |
| **BYOK Credential Leakage** | `0600` vault file permissions, Pydantic `SecretStr`, UI masking, and `payload_contains_secrets()` checks on traces and Mem0. | Host process environment variables remain readable to code running inside the same Python process. |
| **Parameter Hallucination / Injection** | Pydantic v2 `extra="forbid"` + `strict=True` + strict JSON parsing rejects extra keys, type coercion, `NaN`, and duplicate keys. | Valid-typed malicious values must be constrained by domain pre-flight contracts. |
| **Infinite Retry / Ping-Pong Loops** | `(tool, args_hash, state_hash)` cycle detector halts on repeat identical calls (with `allow_repeat=N` for polling). | Argument perturbations (`limit=10`, `11`, `12`...) are bounded by `max_tool_calls` and `max_steps`. |
| **Runaway Cost & Hung Tools** | Pre-call budget enforcement (`max_steps`, `max_tokens`, `max_tool_calls`, monotonic `max_wall_time_ms`) + `anyio.fail_after` timeouts. | Token caps depend on caller calling `session.record_model_turn()` (or using `evals` reference loops). |
| **Stale Cache Poisoning** | `tool_version`, canonical args, and `depends_on_state` keys are embedded directly in the SHA-256 cache key; `WRITE` tools never cache. | External mutations invisible to `SessionState` rely on per-tool `ttl_seconds`. |
| **Tool Coverage Bypass** | `@harness.tool(require_session=True)` blocks out-of-session calls; `MCPProxy` rejects unregistered tools (`TOOL_NOT_FOUND`). | Unwrapped Python functions called directly without `MCPProxy` or `@harness.tool` are outside the harness boundary. |
