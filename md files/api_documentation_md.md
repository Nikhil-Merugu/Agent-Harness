# API & CLI Reference: `agent-harness`

---

## 1. Python SDK API

### 1.1 `Harness` & `@harness.tool` Decorator
The primary entry point for registering tools and binding them to active sessions.

```python
from harness import Harness, SideEffect, Budgets

harness = Harness(
    budgets=Budgets(
        max_steps=20,
        max_tool_calls=15,
        max_tokens=50_000,
        max_wall_time_ms=30_000,
        max_repairs=3,
    ),
    cache_url="sqlite:///.harness/harness.db",  # or "redis://localhost:6379/0"
    trace_dir=".harness/traces",
)

@harness.tool(
    name: str | None = None,               # Defaults to function.__name__
    version: str = "1.0.0",                # Bump to invalidate stale cache entries
    schema: type[BaseModel] | None = None, # Auto-inferred from type hints if None
    output_schema: type[BaseModel] | None = None,
    side_effect: SideEffect = SideEffect.WRITE,
    timeout_ms: int = 5_000,
    ttl_seconds: int | None = None,        # Cache TTL for READ tools
    depends_on_state: list[str] = [],      # State keys included in cache hash
    requires: list[str] = [],              # Tools that must have succeeded prior
    pre_flight: list[ContractFn] = [],     # (args, state) -> ContractViolation | None
    post_flight: list[PostContractFn] = [],# (args, result, state) -> ContractViolation | None
    allow_repeat: int = 0,                 # >0 enables polling with identical state
    allow_when_tainted: bool = False,      # Explicit override for safe WRITE sinks
    max_calls: int | None = None,          # Per-tool call budget cap
)
```

### 1.2 `Session` Execution Runtime
For explicit control inside custom agent loops (OpenAI, Anthropic, LangGraph).

```python
async with harness.session(initial_state={"user_id": "u_123", "order_total": 120.0}) as session:
    # Optional: record LLM token usage for budget tracking & zero-spend replay
    session.record_model_turn(tool="refund_order", raw_args=raw_json, tokens_in=410, tokens_out=38)

    # Core execution primitive (never raises raw tool exceptions)
    outcome = await session.execute(ToolCall(name="refund_order", raw_args=raw_json))

    match outcome:
        case Ok(value=result, cached=is_cached):
            # Feed JSON result back to LLM
            ...
        case ContractViolation() as violation:
            # Feed violation.render() string back to LLM for self-repair
            tool_message = violation.render()
        case Halt(status=status, reason_code=code, checkpoint=cp):
            # Persist cp.checkpoint_id and pause for human approval
            break
```

### 1.3 Checkpoint & Resumption API
```python
# Serialize halted session
checkpoint_json = checkpoint.model_dump_json()

# Resume later with optional state patch or raised budget
resumed_session = harness.resume(
    checkpoint_json,
    state_patch={"human_approved": True},
    budget_override=Budgets(max_steps=30, max_tool_calls=25),
)
```

---

## 2. Core Data Models & Reason Codes

### 2.1 `ReasonCode` (`StrEnum`)
Machine-readable codes asserted by evaluation fixtures and CI gates:
* **Schema & Parse:** `UNPARSEABLE_OUTPUT`, `SCHEMA_INVALID`, `OUTPUT_SCHEMA_INVALID`, `OUTPUT_TOO_LARGE`
* **Contracts & Policy:** `TOOL_NOT_FOUND`, `TOOL_NOT_ALLOWED`, `ARG_POLICY_VIOLATION`, `PRECONDITION_FAILED`, `POSTCONDITION_FAILED`, `TAINTED_WRITE_BLOCKED`
* **Budgets & Limits:** `BUDGET_STEPS`, `BUDGET_TOOL_CALLS`, `BUDGET_TOKENS`, `BUDGET_WALL_TIME`, `RATE_LIMITED`, `REPAIR_EXHAUSTED`
* **Resilience:** `LOOP_DETECTED`, `CIRCUIT_OPEN`, `TOOL_TIMEOUT`, `TOOL_ERROR`

### 2.2 `ContractViolation`
```python
class ContractViolation(BaseModel):
    code: ReasonCode
    tool: str
    message: str
    hint: str

    def render(self) -> str:
        return f"ContractViolation[{self.code}] {self.tool}: {self.message}. {self.hint}"
```

---

## 3. CLI Specification (`harness`)

### 3.1 `harness eval`
Runs the adversarial benchmark suite comparing an unwrapped agent loop against the harness-wrapped loop.
```bash
harness eval evals/suite.yaml --min-pass-rate 0.95 --baseline evals/baseline.json
```
* **Flags:**
  * `--mode [scripted|live]` (default: `scripted` — deterministic, offline, zero API spend)
  * `--min-pass-rate FLOAT` (exits with code `1` if catch/pass rate falls below threshold)
  * `--baseline PATH` (fails CI if pass rate drops or p95 latency regresses beyond tolerance)
  * `--json` (outputs machine-readable metrics report)

### 3.2 `harness replay`
Reconstructs session state up to step $N$ using trace diffs and replays prior tool calls from recorded snapshots without re-executing side effects.
```bash
harness replay <run_id> --from-step 6 --trace-dir .harness/traces
```

### 3.3 `harness mcp-proxy`
Wraps an upstream MCP server (stdio or SSE) and routes all `tools/call` invocations through `Session.execute()`.
```bash
harness mcp-proxy --policy policy.yaml -- python my_mcp_server.py
```

### 3.4 `harness bench-cache`
Runs dual-workload (`high_repeat` and `low_repeat`) SQLite WAL cache benchmarks.
```bash
harness bench-cache --calls 200 [--json]
```

---

## 4. v2.0 Planned APIs & CLI (`Milestones 11–14`)

### 4.1 BYOK Vault, Context Assembler & Local Mem0 (`harness.providers`, `harness.context`)
- `ProviderRegistry`: Unified router for DeepSeek, OpenAI, Anthropic, OpenRouter, and local Ollama (`http://localhost:11434/v1`). Reads keys from `~/.harness/credentials.json` (`0600`) or environment variables—never written to `session.state` or traces.
- `ContextAssembler`: Compiles `[SystemPolicy, ActiveSkill, PinnedSessionState, RollingTraceWindow]` and replaces verbose outputs past 75% of `Budgets.max_tokens` with `[Truncated: see trace step #N]`.
- `LocalMem0Adapter(workspace_dir, ...)`: Wraps `mem0.Memory.from_config(...)` with embedded Qdrant (`.harness/mem0_qdrant`) and SQLite history (`.harness/mem0_history.db`), `MemoryType` (`user_preference | domain_fact | failure_lesson`), taint write-blocking, `MemoryRetrieved` trace events, and `memory.vector_store.client.close()` cleanup.

### 4.2 MCP Data Connectors (`harness.plugins.data`)
- `sql_server.py` (`MCPServer` stdio / Streamable HTTP): `query_sql(sql)` & `inspect_schema()` (`SideEffect.READ`, `untrusted=True`, DDL/DML block + auto-`LIMIT 500`).
- `fs_server.py` (`MCPServer` stdio / Streamable HTTP): `read_file`, `list_dir`, `search_text` (`SideEffect.READ`, `untrusted=True`) + `write_draft` (`SideEffect.WRITE`, `allow_when_tainted=True` inside `./drafts/`), enforcing `Path.resolve().is_relative_to(workspace_root)`.

### 4.3 `SKILL.md`, Bounded Sub-Agents & Goal-Check (`harness.skills`, `harness.agents`)
- `load_skill(path)` parses YAML frontmatter (`name`, `description`, `allowed_tools`, `memory_scopes`, `budget_override`, `taint_policy`) + Markdown instructions and dynamically masks `ToolRegistry`.
- `spawn_agent(role, task, skill_name)`: Spawns an isolated child `Session` (<= 40% of remaining parent budget, inherits `parent.is_tainted`, links `parent_run_id`, deducts actual spend on exit).
- Goal-Check Verifier hook executes prior to transitioning to `DONE` and returns `REPAIR` if schema/post-condition fails.

### 4.4 `harness ui` & Control Plane API (`harness.studio`)
Launches the local FastAPI + SPA studio (`pip install "agent-harness[studio]"`):
```bash
harness ui [--host 127.0.0.1] [--port 8080]
```
- `POST /api/providers` — Configure/test BYOK keys & select active model
- `GET /api/skills` & `POST /api/agents` — List/create `SKILL.md` & `AGENTS.md` definitions
- `POST /api/runs` — Launch runs in `plan | supervised | autonomous` execution mode
- `GET /api/runs/{run_id}/stream` — Real-time SSE trace event stream
- `POST /api/runs/{run_id}/resume` — Approve, edit arguments, or deny a `HALTED_NEEDS_HUMAN` checkpoint