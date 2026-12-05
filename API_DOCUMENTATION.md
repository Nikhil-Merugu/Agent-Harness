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

---

## 2. Core Data Models & `ReasonCode`

`ReasonCode` (`StrEnum`) values asserted by eval fixtures and trace consumers:
- **Parse & Schema:** `UNPARSEABLE_OUTPUT`, `SCHEMA_INVALID`, `OUTPUT_SCHEMA_INVALID`, `OUTPUT_TOO_LARGE`
- **Contracts & Policy:** `TOOL_NOT_FOUND`, `TOOL_NOT_ALLOWED`, `ARG_POLICY_VIOLATION`, `TAINTED_WRITE_BLOCKED`, `PRECONDITION_FAILED`, `POSTCONDITION_FAILED`
- **Budgets & Limits:** `BUDGET_STEPS`, `BUDGET_TOOL_CALLS`, `BUDGET_TOKENS`, `BUDGET_WALL_TIME`, `RATE_LIMITED`, `REPAIR_EXHAUSTED`
- **Resilience:** `LOOP_DETECTED`, `CIRCUIT_OPEN`, `TOOL_TIMEOUT`, `TOOL_ERROR`

---

## 3. Caching, Replay & MCP Proxy APIs

- **Cache Backends (`harness.cache`):** `SQLiteCache(path)`, `RedisCache(url)` (optional extra `agent-harness[redis]`), `MemoryCache()`, and `cache_from_url(url)`.
- **Time-Travel Replay (`harness.trace.replay`):** `TraceReplayEngine().replay(events, from_step=N, registry=...)` / `.replay_sync(...)` reconstructs state up to `from_step` via `apply_diff` without re-executing steps `< from_step`.
- **MCP Proxy (`harness.adapters.mcp_proxy`):** `MCPProxy`, `SubprocessMCPUpstream`, `MCPSdkUpstream` (optional extra `agent-harness[mcp]`), `MCPProxyPolicy`, `load_mcp_policy(path)`.

---

## 4. CLI Commands (`harness`)

### `harness eval`
Runs unwrapped vs. harness-wrapped fixtures and enforces regression gates:
```bash
# Offline deterministic chaos suite (scripted catch rate)
harness eval evals/suite.yaml --min-pass-rate 0.95 --baseline evals/baseline.json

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

### `harness mcp-proxy`
Wraps an upstream MCP server over stdio or HTTP/SSE behind `Session.execute()` guards:
```bash
harness mcp-proxy --policy policy.yaml -- python my_mcp_server.py
harness mcp-proxy --policy policy.yaml --transport sse --port 8765 -- python my_mcp_server.py
```
