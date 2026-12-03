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