# System Architecture: `agent-harness`

## 1. Architectural Overview

`agent-harness` operates as an **in-process execution interceptor** (via `@harness.tool` or `Session.execute()`) or a **protocol-boundary sidecar** (via the MCP Proxy). It deliberately decouples **control flow** (owned by the user's agent loop) from **execution governance** (owned by the harness).

```text
+-----------------------------------------------------------------------+
|  Caller's Agent Loop (Raw OpenAI/Anthropic SDK, LangGraph, MCP Client) |
+-----------------------------------+-----------------------------------+
                                    |  ToolCall(name, raw_args)
                                    v
+-----------------------------------------------------------------------+
|  Adapter Layer:  @harness.tool Decorator   |   MCP Proxy Server       |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+=======================================================================+
|                       Session.execute(tool_call)                      |
|                                                                       |
|  [1. Parse & Schema Guard]  ---> Malformed JSON / extra fields?       |
|              |                                                        |
|  [2. Pre-Flight Contracts]  ---> requires=[...] & state predicates    |
|              |                                                        |
|  [3. Policy & Taint Guard]  ---> Session tainted & WRITE tool?        |
|              |                                                        |
|  [4. Budget & Rate Guard]   ---> Steps, tokens, wall-time, per-tool   |
|              |                                                        |
|  [5. Cycle & Breaker Guard] ---> (tool, args, state) loop / OPEN?     |
|              |                                                        |
|  [6. Cache Lookup]          ---> PURE/READ hit (<5ms) -> return Ok    |
|              | (miss)                                                 |
|  [7. Isolated Executor]     ---> anyio timeout, thread offload, retry |
|              |                                                        |
|  [8. Post-Flight & Commit]  ---> Output schema, taint update, state   |
|                                  diff, cache write, JSONL trace flush |
+=======================================================================+
         |                          |                         |
         v                          v                         v
     Ok(value)              ContractViolation          Halt(checkpoint)
   (to agent loop)        (compiler repair hint)     (pause / human gate)
```

---

## 2. Guard Pipeline Ordering & Rationale

Guards execute strictly in order from **cheapest/stateless** to **stateful/expensive**, with cache lookup placed *after* authorization and budget checks:

1. **Parse & Schema (`schema.py`):** Rejects syntactically broken JSON (`UNPARSEABLE_OUTPUT`) or invalid types/undeclared fields (`SCHEMA_INVALID`) in microseconds before touching state.
2. **Pre-Flight Contracts (`contracts.py`):** Evaluates `requires=[...]` tool ordering and user-defined domain predicates on a read-only copy of `SessionState`.
3. **Policy & Taint (`policy.py`, `taint.py`):** Prevents privilege escalation (e.g., blocking `WRITE` tools after an untrusted `READ` has tainted the session).
4. **Budgets & Rate Limits (`budget.py`):** Enforces hard ceilings (`max_steps`, `max_tool_calls`, `max_tokens`, monotonic `max_wall_time_ms`) *before* execution.
5. **Cycle Detection & Circuit Breaker (`cycle.py`, `breaker.py`):** Halts deterministic state-loops (`LOOP_DETECTED`) and short-circuits calls to failing downstream dependencies (`CIRCUIT_OPEN`).
6. **Canonical Cache Lookup (`cache/`):** Placed last so an unauthorized or budget-exceeding call is never served a cached result.

---

## 3. Core Subsystems

### 3.1 Canonical Hashing (`core/hashing.py`)
To guarantee deterministic cache keys and cycle detection across Python runtimes:
1. Input structures are normalized: dictionary keys sorted recursively, `-0.0` normalized to `0.0`, `NaN` and `Infinity` explicitly rejected (`ValueError`).
2. Serialized with compact separators `(",", ":")` and UTF-8 encoded.
3. Hashed via `SHA-256`:
   * **Cache Key (`PURE`):** `sha256(canonical_json({"tool": name, "ver": version, "args": norm_args}))`
   * **Cache Key (`READ` with state deps):** Includes subset of `SessionState` declared in `depends_on_state=[...]`.
   * **Cycle Key:** `sha256(canonical_json({"tool": name, "args_hash": args_hash, "state_hash": state_hash}))`

### 3.2 Side-Effect Classification & Taint Model
Every registered tool declares one of three `SideEffect` classes:
* **`PURE`:** Deterministic, no external I/O (e.g., `calculate_tax`). Cacheable indefinitely per version; auto-retryable; does not taint session.
* **`READ`:** Reads external/untrusted state (e.g., `fetch_url`, `query_inbox`). Cacheable with TTL; auto-retryable; **taints session** (`session.is_tainted = True`) on execution (both `Ok` and error outputs).
* **`WRITE`:** Mutates external state (e.g., `send_email`, `refund_order`). Never cached; never auto-retried; **blocked while tainted** unless decorated with `allow_when_tainted=True`.

### 3.3 Per-Tool Circuit Breaker State Machine (`guards/breaker.py`)
* **`CLOSED` (Normal):** Calls pass through. Execution timeouts/exceptions increment `consecutive_failures`. Guard rejections (`SCHEMA_INVALID`, `PRECONDITION_FAILED`) do **not** increment failure counters.
* **`OPEN` (Tripped):** Triggered when `consecutive_failures >= failure_threshold`. Rejects calls immediately with `CIRCUIT_OPEN`. Transitions to `HALF_OPEN` once `monotonic_now() - opened_at >= cooldown_ms`.
* **`HALF_OPEN` (Probing):** Permits a single probe call. Success resets to `CLOSED` (`consecutive_failures = 0`); failure immediately transitions back to `OPEN`.

### 3.4 Session Lifecycle State Machine
```text
              +---> [DONE] (caller marks task complete)
              |
[RUNNING] ----+---> [HALTED_NEEDS_HUMAN] (LOOP_DETECTED, CIRCUIT_OPEN, policy halt) --+
   ^          |                                                                       |
   |          +---> [BUDGET_EXCEEDED] (steps, tokens, wall_time, tool_calls) ---------+
   |          |                                                                       |
   |          +---> [ABORTED] / [FAILED] (non-resumable terminal states)              |
   |                                                                                  |
   +----------------------- Session.from_checkpoint() (with updated policy/budget) <--+
```

---

## 4. Threat Model & Failure Modes

| Attack / Failure Vector | Architectural Mitigation | Residual Risk / Boundary |
| :--- | :--- | :--- |
| **Indirect Prompt Injection** (malicious instructions inside fetched web/email text) | Taint tracking sets `is_tainted=True` on untrusted `READ`, blocking `WRITE` tools. | Does not stop exfiltration via allowed `READ` query params unless egress domains are allowlisted. |
| **Parameter Hallucination / Injection** | Pydantic v2 `extra="forbid"` rejects unexpected fields (`bypass=True`, `__proto__`). | Valid-typed malicious values must be constrained by domain pre-flight contracts. |
| **Infinite Retry / Ping-Pong Loops** | `(tool, args_hash, state_hash)` cycle detector halts immediately on repeat state. | Slight argument mutations (`limit=10`, `limit=11`) are bounded by `max_tool_calls`. |
| **Runaway Token / API Spend** | Pre-execution budget enforcement on steps, tokens, wall-clock ms, and per-tool counts. | Token tracking relies on caller reporting turn usage via `record_model_turn()`. |
| **Stale Cache Poisoning** | Tool `version` and `depends_on_state` keys are embedded directly in the SHA-256 cache key. | External world changes outside `SessionState` rely on per-tool `ttl_seconds`. |