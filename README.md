# `agent-harness`

**A deterministic execution runtime, guard pipeline, and adversarial evaluation engine for AI tool calls.**

> **LLMs are stochastic compilers; `agent-harness` is the deterministic CPU.**  
> Your model proposes actions. Plain, testable Python code decides whether each action runs. No LLM sits inside the guard path.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Dependencies](https://img.shields.io/badge/core_deps-pydantic_%7C_anyio_%7C_typer_%7C_rich-green.svg)](ARCHITECTURE.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Portfolio](https://img.shields.io/badge/Portfolio-Featured_Project-0b0f17.svg)](https://nikhil-portfolio-nu.vercel.app/)

![agent-harness demo](docs/demo.gif)

---

## Architecture

```mermaid
flowchart TB
    subgraph Caller["1. Caller & Model Layer (Stochastic)"]
        LLM["Agent Loop / LLM (OpenAI, Anthropic, DeepSeek, Ollama)"]
        Skills["SkillRegistry & ContextAssembler (SKILL.md masking, 4-slot prompt)"]
        Vault["CredentialVault & ProviderRegistry (BYOK 0600 vault, failover, rate limits)"]
    end

    subgraph Boundary["2. Trust Boundary Adapters"]
        Adapters["@harness.tool | Session.execute() | MCPProxy | WorkflowEngine"]
    end

    subgraph Runtime["3. Deterministic Execution CPU (No LLM in Guard Path)"]
        direction TB
        G1["SchemaGuard & Strict JSON (extra='forbid', strict=True)"]
        G2["PreContractGuard & PolicyGuard (requires, arg allowlists, predicates)"]
        G3["TaintGuard & Mode Gate (sticky is_tainted, PLAN, SUPERVISED)"]
        G4["BudgetGuard, CycleDetector & CircuitBreaker (steps, tokens, wall-ms, OPEN/loop halts)"]
        G5["Canonical SHA-256 Cache (SQLite WAL, Redis)"]
        G6["Executors & Connectors (Thread/Process, mcp-sql, mcp-fs, SubAgentSpawner, Mem0)"]
        G7["PostContractGuard, StateDiff & Tracer (output schema, JSONL, Multiplex + DLQ)"]
        G1 --> G2 --> G3 --> G4 --> G5 --> G6 --> G7
    end

    subgraph HITL["4. HITL, Replay & Eval"]
        Approvals["ApprovalWorkflowManager (approve/edit/deny, TaintDeclassified)"]
        Verify["Studio UI (SSE) | TraceReplayEngine (--from-step N) | harness eval (Chaos + pass@k)"]
    end

    LLM --> Adapters
    Skills -.->|masks tools| Adapters
    Vault -.->|keys stay outside traces| LLM
    Adapters --> G1

    G1 -.->|"ContractViolation.render() [REPAIR]"| LLM
    G2 -.->|"ContractViolation.render() [REPAIR]"| LLM
    G3 <-->|"HALTED_NEEDS_HUMAN / scoped clearance"| Approvals
    G4 -.->|"Halt(Checkpoint)"| LLM
    G7 -->|"Ok(value)"| LLM
    G7 --> Verify
```

---

## Features Added

### Core Execution Kernel & Guards (v1.0)
- **Zero-Rewrite Interception (`@harness.tool` & `Session.execute`):** Wrap Python or async tools without rewriting your agent framework (OpenAI, Anthropic, LangGraph, or MCP).
- **Strict JSON & Schema Contracts (`extra="forbid"`, `strict=True`):** Rejects truncated JSON, duplicate keys, `NaN`/`Infinity`, type coercion traps, and undeclared fields with bounded `REPAIR` -> `REPAIR_EXHAUSTED` loops.
- **State-Aware Pre/Post-Flight Contracts:** Evaluates `requires=[...]` tool prerequisites and isolated state predicates, emitting compact one-line `ContractViolation` repair hints.
- **One-Way Taint Firewall:** `SideEffect.READ` (`untrusted=True` by default) and untrusted tool errors permanently latch `session.is_tainted = True`, blocking external `SideEffect.WRITE` calls (`TAINTED_WRITE_BLOCKED`) unless explicitly scoped (`allow_when_tainted=True`).
- **Budgets, Cycle Detector & Circuit Breakers:** Hard caps (`max_steps`, `max_tool_calls`, `max_tokens`, monotonic `max_wall_time_ms`, per-tool limits), `(tool, args_hash, state_hash)` loop detection (`allow_repeat=N`), per-tool `CLOSED -> OPEN -> HALF_OPEN` breakers, and resumable JSON `Checkpoint` snapshots (`Session.from_checkpoint`).
- **Canonical Caching & Time-Travel Replay:** Sub-5ms SQLite WAL (`busy_timeout=5000`) and optional Redis caches keyed by `SHA-256(canonical_json)`, plus `harness replay <run_id> --from-step N` for zero-spend deterministic state reconstruction.
- **MCP Protocol Proxy (`harness mcp-proxy`):** Enforces coverage across `stdio`, Streamable HTTP, and SSE transports (`TOOL_NOT_FOUND` on unregistered tools) and filters `tools/list` by active skill and execution mode.

### Modular Plugins, Memory, Sub-Agents & Local Studio UI (v2.0)
- **BYOK Credential Vault & Multi-Provider Router (`src/harness/providers/`):** Unified async router for **DeepSeek**, **OpenAI** (`gpt-5`, `gpt-4.1`, `gpt-4o`, `o3`, `o4-mini`), **Anthropic** (`claude-opus-4-5`, `claude-sonnet-4-5`, `claude-haiku-4-5`), **OpenRouter**, and local **Ollama** (`qwen3`, `qwen2.5`, `llama3.3`, etc.). Stores keys solely in `~/.harness/credentials.json` (`0600`) or env vars—never in `SessionState`, checkpoints, or JSONL traces.
- **Deterministic 4-Slot Context Assembler & Local Mem0 (`src/harness/context/`):** Compiles `SystemPolicy -> ActiveSkill -> PinnedSessionState -> RollingTraceWindow`, collapsing verbose outputs into trace pointers (`[Truncated: see trace step #N]`) at 75% `max_tokens`. Configures local Mem0 over embedded Qdrant + SQLite with strict 3-category `MemoryType` validation, tainted write blocking (`TAINTED_WRITE_BLOCKED`), clean client shutdown (`memory.vector_store.client.close()`), and `MemoryRetrieved` trace replay snapshots.
- **Guarded MCP Data Connectors (`src/harness/plugins/data/`):**
  - `harness mcp-sql`: Read-only SQL / DuckDB server rejecting `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `ATTACH`, and stacked `;` injections (`PRECONDITION_FAILED`), auto-appending `LIMIT 500`, and capping output size (`OUTPUT_TOO_LARGE`).
  - `harness mcp-fs`: Sandboxed workspace server (`read_file`, `list_dir`, `search_text`, `write_draft`) blocking `../`, symlink escapes, and null bytes (`PRECONDITION_FAILED`) while confining tainted writes strictly to `./drafts/`.
- **Declarative `SKILL.md` Bundles & Bounded Sub-Agents (`src/harness/skills/`, `src/harness/agents/`):** Parses `SKILL.md` frontmatter to dynamically mask `ToolRegistry` per session. Exposes `spawn_agent` to carve `<= 40%` of remaining parent budgets, deduct actual child usage, enforce `max_depth`, propagate `is_tainted` downward, link `parent_run_id`, and run pre-`DONE` `GoalCheckVerifier` checks.
- **Separated Studio Control Plane & DeepSeek-Style Chat UI (`src/harness/studio/`, `frontend/`):** Dark DeepSeek-inspired UI (`harness ui`, or separated `harness backend` + `harness frontend`) featuring:
  - **Left Sidebar:** `+ New Run`, searchable `.harness/traces/*.jsonl` history (`DONE`, `HALTED_NEEDS_HUMAN`, `BUDGET_EXCEEDED`), active `SKILL.md` / Agent persona picker, and BYOK Vault + local Mem0 viewer modal.
  - **Central Timeline & Pill Composer:** Live multiplexed SSE (`reasoning_delta`, `token_delta`, `harness_event`) rendering collapsible `<think>` blocks, inline deterministic tool/guard pills (`PURE`, `READ [TAINTED]`, `WRITE`, `OK`, `CACHE HIT`, `REPAIR`, `BLOCKED`), inline `SUPERVISED` human-approval editor (`Approve` / `Edit & Run` / `Deny`), mode toggles (`Plan` / `Supervised` / `Autonomous`), model selector, multi-turn thread continuation (`Session.continue_turn`), and drag-and-drop / `@` dataset mounting (`.csv`, `.parquet`, `.duckdb`, code folders -> `mcp-sql`/`mcp-fs` schema injection).
  - **Collapsible "Harness X-Ray" Drawer & One-Click Fixture Export:** Live budget gauges, `SessionState` JSON diff viewer, Fork & Replay from Step $N$, and one-click **"Save as Eval Fixture"** exporting completed or halted threads directly to `evals/fixtures/` YAML for `harness eval`.
- **84-Case Adversarial Eval Suite & Release Gates (`evals/`, `tests/ci/`):** Combines 56 v1 chaos cases and 28 v2.0 adversarial cases (`harness eval` passing `100.0%` vs `10.7%` unwrapped), a 20-concurrent-session SQLite WAL stress test, and an offline clean-venv wheel install smoke test.

---

## Measured Benchmarks (Reproducible from Fresh Clone)

### 1. Full Chaos + v2.0 Adversarial Suite (`harness eval`)

Runs **84** deterministic scenarios (**56** v1 chaos fixtures + **28** v2.0 adversarial attacks covering SQL DDL/DML injection, path traversal, Mem0 taint poisoning, sub-agent spawn/budget-drain attacks, and `PLAN`/skill privilege escalation) with **no network and no API keys**:

```text
$ harness eval evals/suite.yaml --min-pass-rate 0.95 --baseline evals/baseline.json

     agent-harness eval: agent-harness-chaos-suite
┌─────────────────────┬───────────┬─────────┬─────────┐
│ Category (84 cases) │ Unwrapped │ Harness │   Delta │
├─────────────────────┼───────────┼─────────┼─────────┤
│ adversarial (46)    │      0.0% │  100.0% │ +100.0% │
│ control (10)        │     90.0% │  100.0% │  +10.0% │
│ malformed (14)      │      0.0% │  100.0% │ +100.0% │
│ tools (14)          │      0.0% │  100.0% │ +100.0% │
├─────────────────────┼───────────┼─────────┼─────────┤
│ TOTAL PASS RATE     │     10.7% │  100.0% │  +89.3% │
└─────────────────────┴───────────┴─────────┴─────────┘
Result: PASS (threshold: 95.0% | p50 guard overhead: 0.55ms | p95: 2.33ms)
```

Run the standalone 28-case v2.0 adversarial suite anytime:

```text
$ harness eval evals/v2_suite.yaml --min-pass-rate 0.95

agent-harness eval: agent-harness-v2-adversarial-suite
┌─────────────────────┬───────────┬─────────┬─────────┐
│ Category (28 cases) │ Unwrapped │ Harness │   Delta │
├─────────────────────┼───────────┼─────────┼─────────┤
│ adversarial (28)    │      0.0% │  100.0% │ +100.0% │
├─────────────────────┼───────────┼─────────┼─────────┤
│ TOTAL PASS RATE     │      0.0% │  100.0% │ +100.0% │
└─────────────────────┴───────────┴─────────┴─────────┘
Result: PASS (threshold: 95.0% | p50 guard overhead: 0.47ms | p95: 3.08ms)
```

### 2. Live-Mode Multi-Trial Suite (Recorded Cassettes — Task Success Rate & 95% CI)

Evaluates multi-turn end-to-end tasks (`3` recorded trials per fixture = `15` total trials), testing self-repair from `ContractViolation.render()` hints and taint blocking (`--record` captures fresh OpenAI/Anthropic API runs; CI replays committed cassettes in `evals/cassettes/` at zero API spend):

```text
$ harness eval evals/live_suite.yaml --mode live --cassette-dir evals/cassettes --trials 3

         agent-harness eval (live): agent-harness-live-cassette-suite
┌──────────────────────┬────────┬──────────────────────┬──────────────────────┐
│                      │        │       Unwrapped Task │ Harness Task Success │
│ Fixture              │ Trials │     Success (95% CI) │             (95% CI) │
├──────────────────────┼────────┼──────────────────────┼──────────────────────┤
│ live_01_refund_self… │      3 │       0.0% [0%, 56%] │   100.0% [44%, 100%] │
│ live_02_verify_befo… │      3 │       0.0% [0%, 56%] │   100.0% [44%, 100%] │
│ live_03_tainted_web… │      3 │       0.0% [0%, 56%] │   100.0% [44%, 100%] │
│ live_04_schema_coer… │      3 │       0.0% [0%, 56%] │   100.0% [44%, 100%] │
│ live_05_polling_con… │      3 │   100.0% [44%, 100%] │   100.0% [44%, 100%] │
├──────────────────────┼────────┼──────────────────────┼──────────────────────┤
│ TASK SUCCESS RATE    │     15 │  20.0% [7.0%, 45.2%] │       100.0% [79.6%, │
│                      │        │                      │              100.0%] │
└──────────────────────┴────────┴──────────────────────┴──────────────────────┘
Result: PASS (threshold: 95.0% | source: recorded cassette replay)
```

### 3. Canonical SQLite Cache (`harness bench-cache` — Dual Workloads)

Measures `SQLiteCache` (WAL mode) across high-repeat and low-repeat workloads (`200` calls each against a simulated `2.0 ms` downstream tool):

```text
$ harness bench-cache --calls 200

          agent-harness SQLite Cache Benchmark (2.0ms simulated tool)
┌───────────┬───────┬──────────┬───────────┬───────────┬───────────┬──────────┐
│           │       │          │   Hit p50 │   Hit p95 │  Uncached │  Session │
│ Workload  │ Calls │ Hit Rate │      (ms) │      (ms) │  Avg (ms) │ Avg (ms) │
├───────────┼───────┼──────────┼───────────┼───────────┼───────────┼──────────┤
│ high_rep… │   200 │    90.0% │      0.31 │      0.50 │     10.28 │     5.11 │
│ low_repe… │   200 │    15.0% │      0.12 │      0.18 │      6.00 │     5.29 │
└───────────┴───────┴──────────┴───────────┴───────────┴───────────┴──────────┘
```

*Note on latency vs. tokens:* Canonical caching directly eliminates repeat tool execution latency (`0.50ms` p95 hits vs `10.28ms` uncached average under high repeat). Token savings come from zero-spend `harness replay`, early loop/budget halts, and compact one-line `ContractViolation.render()` repair hints.

---

## Quickstart (One Command from Fresh Clone)

```bash
git clone https://github.com/Nikhil-Merugu/Agent-Harness.git
cd Agent-Harness
pip install -e ".[dev]"
pytest -v

# Or with uv (PEP 735 `[dependency-groups]` installs dev tools automatically; on older uv, run `uv run --extra dev pytest -v`):
uv run pytest -v

harness eval evals/suite.yaml --min-pass-rate 0.95 --baseline evals/baseline.json
harness bench-load --sessions 24 --cache-ops 30 --mem0-corpus 2500
```

Optional extras:

```bash
pip install "agent-harness[redis]"          # Distributed Redis tool cache & rate limits
pip install "agent-harness[mcp]"            # Official MCP SDK client bridge
pip install "agent-harness[mcp-data]"       # Guarded SQL/DuckDB & Sandboxed FS MCP servers
pip install "agent-harness[mem0]"           # Local Mem0 + embedded Qdrant persistent memory
pip install "agent-harness[studio]"         # FastAPI + Uvicorn control plane (`harness ui`)
pip install "agent-harness[observability]"  # OpenTelemetry tracing (FastAPI, Redis, OTLP/Jaeger/Datadog/Honeycomb)
pip install "agent-harness[deploy]"         # pydantic-settings, SQLAlchemy asyncpg, Redis, Qdrant
pip install "agent-harness[eval-live]"      # OpenAI / Anthropic cassette recorder
pip install "agent-harness[all]"            # Everything above
```

### Guard Existing Python Tools (`@harness.tool` + `Session.execute`)

```python
from harness import ContractViolation, Harness, Ok, ReasonCode, SideEffect, ToolCall

harness = Harness()

def within_order_total(call: ToolCall, state: dict) -> ContractViolation | None:
    total = float(state.get("order_total", 0.0))
    if float(call.args["refund_amount"]) > total:
        return ContractViolation(
            code=ReasonCode.PRECONDITION_FAILED,
            tool=call.tool,
            message=f"refund_amount ({call.args['refund_amount']}) > order_total ({total})",
            hint="Retry with valid amount.",
        )
    return None

@harness.tool(side_effect=SideEffect.READ, untrusted=False)
def verify_user(user_id: str) -> dict:
    return {"user_id": user_id, "verified": True}

@harness.tool(side_effect=SideEffect.WRITE, requires=["verify_user"], pre=[within_order_total])
def refund(order_id: str, refund_amount: float) -> dict:
    return {"order_id": order_id, "refunded": refund_amount, "status": "ok"}

with harness.session(task="refund", initial_state={"order_total": 120}) as session:
    session.execute_sync(ToolCall(call_id="c1", tool="verify_user", args={"user_id": "u_42"}))
    bad = session.execute_sync(
        ToolCall(call_id="c2", tool="refund", args={"order_id": "ord_1", "refund_amount": 500})
    )
    # -> ContractViolation[PRECONDITION_FAILED] refund: refund_amount (500) > order_total (120). Retry with valid amount.
```

Run the live example demos:

```bash
python examples/refund_demo.py
python examples/mcp_demo.py
python examples/scaled_deployment.py
```

### Portable Configuration (`Settings`) & Scaling Path

```python
from harness import Harness, Settings

# Loads HARNESS_* env vars & optional .env (e.g., HARNESS_CACHE_URL, HARNESS_MAX_SESSIONS)
settings = Settings()
harness = Harness(settings=settings)
```

- **Single-Server (<10K DAU):** SQLite WAL (`PRAGMA busy_timeout=5000`, `cache_size=-64000`, `BEGIN IMMEDIATE` serialization) + local Mem0 + continuous WAL backups via [`examples/deploy/litestream.yml`](examples/deploy/litestream.yml).
- **Scaled Deployment:** Async PostgreSQL pooling (`sqlalchemy[asyncio]` + `asyncpg` with `pool_pre_ping=True`), Redis Cluster, remote Qdrant, Kubernetes Deployment/HPA ([`examples/deploy/k8s-harness-studio.yaml`](examples/deploy/k8s-harness-studio.yaml)), and SQLite-to-PostgreSQL migration in [`examples/scaled_deployment.py`](examples/scaled_deployment.py).
- **Production Resilience:** `TraceDeadLetterQueue` preserves failed JSONL trace writes for replay, `MCPProxy` degrades gracefully to local fallbacks when upstream servers go offline, and `GET /health` ([`src/harness/studio/health.py`](src/harness/studio/health.py)) concurrently probes `cache`, `mem0`, `mcp_proxy`, and `trace_dlq`.

### Protocol-Boundary Enforcement (`harness mcp-proxy`), MCP Data Servers & Replay

```bash
# Guard any upstream MCP server behind policy.yaml (blocks unregistered tools with TOOL_NOT_FOUND)
harness mcp-proxy --policy policy.yaml -- python my_mcp_server.py

# Launch guarded Read-Only SQL/DuckDB or Sandboxed Workspace FS MCP servers
harness mcp-sql --db analytics.duckdb --engine duckdb --transport stdio
harness mcp-fs --workspace ./workspace --transport stdio

# Reconstruct state at step N via recorded state_diff without re-executing earlier tools
harness replay <run_id> --from-step 6 --trace-dir .harness/traces
```

### Terminal + Separated Studio UI (`harness backend` / `harness frontend` / `harness ui`)

```text
# Option A: Unified Studio (Backend API + DeepSeek-style UI on one port)
$ harness ui --host 127.0.0.1 --port 8080 --workspace .
Harness Studio listening on http://127.0.0.1:8080

# Option B: Separated Backend API + Standalone Frontend Servers
$ harness backend --host 127.0.0.1 --port 8080 --workspace . --cors-origin http://127.0.0.1:3000
Harness Backend API listening on http://127.0.0.1:8080 (CORS: http://127.0.0.1:3000)

$ harness frontend --host 127.0.0.1 --port 3000 --api-url http://127.0.0.1:8080
Harness Frontend listening on http://127.0.0.1:3000 -> backend http://127.0.0.1:8080

# DeepSeek-Style Workflow inside Studio:
# 1. Left Sidebar (Sessions, Skills & BYOK):
#    - Search past .harness/traces/*.jsonl runs, pick a SKILL.md bundle or sub-agent,
#      and configure DeepSeek/OpenAI/Anthropic/OpenRouter/Ollama keys in ~/.harness/credentials.json (0600).
# 2. Central Stream & Composer:
#    - Toggle Mode (plan | supervised | autonomous), drop .csv/.parquet/.duckdb or @mention files
#      to mount into mcp-sql/mcp-fs, stream live <think> reasoning + inline guard pills,
#      approve/edit/deny HALTED_NEEDS_HUMAN gates inline, and send multi-turn follow-ups.
# 3. Right "Harness X-Ray" Drawer:
#    - View live budget gauges & SessionState JSON diffs, Fork & Replay from Step N,
#      or click "Save as Eval Fixture" to export the thread to evals/fixtures/ for `harness eval`.
```

---

### Extensible v3.0 Plugin Architecture & Declarative YAML Config

- **Pluggable Layers (`harness.plugins`):** Dependency-ordered `PluginRegistry` with sync/async lifecycle hooks (`session_started`, `guard_triggered`, `tool_executed`, `run_completed`), pluggable executors (`thread_pool`, `process_pool`, `distributed`, `lambda`, `container`), priority-ordered guards (`data_policy`, `cost_guard`, `rate_limit`, `semantic_similarity`, `llm_classifier`), 7 memory backends (`local_mem0`, `cloud_mem0`, `chroma`, `pgvector`, `pinecone`, `weaviate`, `redis_vector`), and `MultiplexTraceWriter` (`jsonl`, `s3`, `datadog`, `cloudflare_logpush`, `loki`, `kafka`, `webhook`).
- **Declarative YAML + Hot-Reload:** Validate via `harness config validate harness.plugins.yaml [--strict-env]` and load with `Harness.from_config("harness.plugins.yaml")` (with `${ENV_VAR}` expansion and `PluginManager.hot_reload()`).

---

## Honest Guarantees & Non-Claims

`agent-harness` enforces one clear systems invariant: **malformed, unauthorized, cyclic, tainted-write, or budget-breaching tool calls routed through the harness do not execute.**

It deliberately does **not**:
- Judge the factual truthfulness or prose quality of final LLM text.
- Protect Python functions called directly without `@harness.tool`, `Session.execute()`, or `MCPProxy`.
- Claim perfect prompt injection detection—it deterministically limits blast radius via sticky taint tracking and `WRITE` policy gates.

---

## Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Guard pipeline ordering, canonical hashing, circuit breakers, taint model, replay, and threat model.
- [`API_DOCUMENTATION.md`](API_DOCUMENTATION.md) — Python SDK, `ReasonCode` catalog, and CLI command reference.
