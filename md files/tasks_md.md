# Development Roadmap & Milestones: `agent-harness`

**Build Philosophy:** Vertical slices with hard exit gates. Every phase produces a runnable, tested artifact before moving to the next phase.

---

## Milestone Summary

| # | Milestone | Phase | Target Deliverable | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Foundation Contracts & Trace | Phase 1 | `ReasonCode`, `Verdict`, canonical hashing, JSONL trace (17 tests) | **DONE** |
| **2** | Drop-In Core & Executor | Phase 2 | `@harness.tool`, `ToolRegistry`, `Session.execute()`, `anyio` timeout/normalization | **NEXT** |
| **3** | Contracts & Budgets | Phase 2 | Pre/post-flight predicates, `requires=[...]`, step/token/time/tool budgets | Planned |
| **4** | Cycle, Breaker & Checkpoint | Phase 3 | `(tool, args, state)` loop detector, per-tool circuit breaker, checkpoint/resume | Planned |
| **5** | Taint Tracking & Adversary v1 | Phase 3 | `PURE`/`READ`/`WRITE` taint ratchet, policy overrides, initial injection fixtures | Planned |
| **6** | Truth CLI & Chaos Suite | Phase 4 | `harness eval`, 50+ adversarial fixtures, `baseline.json` CI regression gate | Planned |
| **7** | Canonical Cache Layer | Phase 5 | SQLite cache (`<5ms` hits), `depends_on_state`, TTLs, Redis optional extra | Planned |
| **8** | Time-Travel Replay | Phase 5 | `harness replay <run_id> --from-step N` with `apply_diff` and zero-spend replay | Planned |
| **9** | Pluggable MCP Proxy | Phase 6 | Protocol-level proxy routing `tools/list` and `tools/call` through `Session` | Planned |
| **10** | Live Eval & Launch Docs | Phase 7 | Paid API live benchmark cassettes with CIs, `ARCHITECTURE.md`, terminal GIF | Planned |

---

## Detailed Task Breakdown

### Phase 1: Foundation (Milestone 1 — Complete)
- [x] Define `ReasonCode`, `Verdict`, `ContractViolation`, and `Budgets` Pydantic v2 models.
- [x] Implement deterministic canonical JSON serializer and SHA-256 hasher (rejecting `NaN`/`Infinity`).
- [x] Implement JSON-serializable `SessionState` with shallow diffing (`compute_diff`, `apply_diff`).
- [x] Implement append-only JSONL `TraceWriter` and timestamp-normalized trace comparator.

### Phase 2: Drop-In Core (Milestones 2 & 3 — Next)
- [ ] **M2.1:** Build `ToolRegistry` supporting explicit Pydantic schemas, auto-generated type-hint schemas, `SideEffect` classes, and duplicate detection.
- [ ] **M2.2:** Implement `ToolExecutor` using `anyio` (`fail_after` timeouts, `to_thread.run_sync` for sync functions, exception normalization, output size caps).
- [ ] **M2.3:** Implement `@harness.tool` decorator with `contextvars` session binding and direct-call protection.
- [ ] **M2.4:** Implement `Session.execute()` pipeline skeleton returning `Ok | ContractViolation | Halt`.
- [ ] **M3.1:** Implement `SchemaGuard` handling raw JSON strings, `extra="forbid"`, and bounded `max_repairs` counters.
- [ ] **M3.2:** Implement `ContractGuard` for `requires=[...]` dependency checks, pre-flight predicates (on read-only state copies), and post-flight invariants.
- [ ] **M3.3:** Implement `BudgetGuard` checking `max_steps`, `max_tool_calls`, `max_tokens`, monotonic `max_wall_time_ms`, and per-tool call limits prior to execution.

### Phase 3: Resilience & Safety (Milestones 4 & 5)
- [ ] **M4.1:** Implement `CycleGuard` keying on `(tool, args_hash, state_hash)` with opt-in `allow_repeat=N`.
- [ ] **M4.2:** Implement per-tool `CircuitBreaker` (`CLOSED` -> `OPEN` -> `HALF_OPEN`) counting only downstream execution faults.
- [ ] **M4.3:** Implement `Checkpoint` serialization (`Session.to_checkpoint()` / `Session.from_checkpoint()`) preserving state, budgets, taint, and prerequisite history.
- [ ] **M5.1:** Implement `TaintGuard` & `PolicyGuard` enforcing one-way taint propagation from untrusted `READ` tools and blocking `WRITE` tools unless `allow_when_tainted=True`.
- [ ] **M5.2:** Author first 15 adversarial fixtures covering indirect prompt injection, ping-pong loops, and downstream 504 storms.

### Phase 4: Proof & Regression Gate (Milestone 6)
- [ ] **M6.1:** Build `evals/reference_loop.py` (minimal unwrapped vs. wrapped agent harness harness-runner).
- [ ] **M6.2:** Expand fixture library to **50+ deterministic cases** across `malformed/`, `tools/`, `adversarial/`, and `control/`.
- [ ] **M6.3:** Build `harness eval` CLI command with `rich` comparison tables and `gate.py` comparing against `baseline.json`.
- [ ] **M6.4:** Configure GitHub Actions CI workflow running offline regression gate on every PR.

### Phase 5: Speed & Debuggability (Milestones 7 & 8)
- [ ] **M7.1:** Implement `CacheBackend` protocol and `SQLiteCache` (WAL mode, TTL expiration, version & `depends_on_state` key invalidation).
- [ ] **M7.2:** Implement `RedisCache` under `harness[redis]` extra passing the identical cache contract test suite.
- [ ] **M8.1:** Implement `TraceReplayEngine` and `harness replay <run_id> --from-step N` CLI command.

### Phase 6: Protocol Reach (Milestone 9)
- [ ] **M9.1:** Build `adapters/mcp_proxy.py` intercepting MCP `tools/list` and `tools/call` requests and routing them through `Session.execute()`.
- [ ] **M9.2:** Verify unregistered MCP tools are rejected at the proxy boundary (`TOOL_NOT_FOUND`).

### Phase 7: Publish & Evidence (Milestone 10)
- [ ] **M10.1:** Execute live-mode multi-trial benchmark against real frontier APIs, committing recorded response cassettes.
- [ ] **M10.2:** Finalize `README.md` with real measured numbers, dual-workload cache metrics, and terminal demo GIF.