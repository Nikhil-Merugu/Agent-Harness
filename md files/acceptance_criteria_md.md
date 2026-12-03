# Acceptance Criteria & Definition of Done: `agent-harness`

A milestone or release is considered **DONE** only when all criteria below are verified via automated `pytest` tests and offline CLI execution from a fresh clone.

---

## 1. Phase-by-Phase Exit Gates

### Phase 1: Foundation (Milestone 1 — Complete)
- [x] Canonical JSON hashing is invariant to dictionary key order, normalizes `-0.0` to `0.0`, rejects `NaN`/`Infinity`, and separates `tool_name` from `tool_version`.
- [x] `SessionState` rejects non-JSON-serializable values at write time and produces deterministic shallow diffs (`compute_diff` / `apply_diff`).
- [x] Trace events round-trip cleanly through JSONL, and two runs of the same scenario compare equal when wall-clock timestamps are ignored.

### Phase 2: Drop-In Core & Contracts (Milestones 2 & 3)
- [ ] **Zero-Rewrite Wrapping:** `@harness.tool` wraps both `def` and `async def` functions without modifying the caller's agent loop.
- [ ] **Exception Shield:** `Session.execute()` returns `Ok | ContractViolation | Halt` and **never** allows a raw tool exception or timeout to escape into the caller's loop.
- [ ] **Strict Schema Guard:** Truncated JSON returns `UNPARSEABLE_OUTPUT`; extra undeclared fields (`extra="forbid"`) or wrong types return `SCHEMA_INVALID` with 0 tool executions.
- [ ] **Repair Bound:** Consecutive `REPAIR` verdicts increment a repair counter and escalate to a hard `REJECT` / `HALT` once `max_repairs` is reached.
- [ ] **Pre/Post-Flight Contracts:** `requires=["verify_user"]` enforces prior tool success; pre-flight predicates receive a read-only state view so failed contracts cannot mutate session state.
- [ ] **Pre-Execution Budgets:** `max_steps`, `max_tool_calls`, `max_tokens`, monotonic `max_wall_time_ms`, and per-tool call limits halt execution *before* invoking the tool.
- [ ] **Trace Pairing:** Every `ToolStarted` event has a matching `ToolFinished` event (even on timeout/crash); pre-flight rejections never emit `ToolStarted`.

### Phase 3: Resilience & Taint Safety (Milestones 4 & 5)
- [ ] **Cycle Detector:** Identical `(tool, args_hash, state_hash)` halts on call #2 with `LOOP_DETECTED`; `allow_repeat=N` permits exactly $N+1$ total calls before halting.
- [ ] **Per-Tool Circuit Breaker:** Trips to `OPEN` after `failure_threshold` downstream execution failures (ignoring model `SCHEMA_INVALID` errors), short-circuits in `<1 ms`, and probes once in `HALF_OPEN` after `cooldown_ms`.
- [ ] **Checkpoint Round-Trip:** Serializing a halted session and calling `Session.from_checkpoint()` preserves `state_hash`, remaining budgets, `is_tainted`, and prerequisite history identically.
- [ ] **Taint Firewall:** Untrusted `READ` outputs (both `Ok` and error messages) taint the session one-way; `WRITE` tools are blocked with `TAINTED_WRITE_BLOCKED` unless `allow_when_tainted=True`.

### Phase 4: Adversarial Eval & CI Gate (Milestone 6)
- [ ] `harness eval evals/suite.yaml --min-pass-rate 0.95` executes **50+ adversarial fixtures** offline with zero API keys.
- [ ] Every fixture asserts strictly on machine-readable `ReasonCode`s and trace invariants—never on human prose message strings.
- [ ] CI exits non-zero if pass rate falls below `--min-pass-rate` or regresses against `evals/baseline.json`.

### Phase 5: Canonical Cache & Replay (Milestones 7 & 8)
- [ ] Local SQLite cache serves `PURE` and TTL-valid `READ` hits in **$< 5\text{ ms}$ p95**, respecting `tool_version` and `depends_on_state`.
- [ ] Redis cache backend (`harness[redis]`) passes the exact same cache contract test suite as SQLite.
- [ ] `harness replay <run_id> --from-step N` reconstructs exact state at step $N$ via `apply_diff` and serves earlier tool results without executing live tool functions.

### Phase 6: MCP Proxy (Milestone 9)
- [ ] Existing MCP clients connect to `harness mcp-proxy` with zero client code changes.
- [ ] Unregistered tools requested over MCP are blocked at the proxy boundary (`TOOL_NOT_FOUND`).

### Phase 7: Public Release Readiness (Milestone 10)
- [ ] Fresh `git clone` runs the full offline benchmark in a single documented command.
- [ ] `README.md` reports only measured benchmark figures (separating scripted catch rate from live task success rate, and reporting dual-workload cache hit rates).

---

## 2. Release Definition of Done
1. `ruff check .` passes with 0 warnings.
2. `mypy --strict src/harness` passes with 0 errors.
3. `pytest` passes 100% of unit, integration, and adversarial fixture tests.
4. `harness eval evals/suite.yaml --min-pass-rate 0.95` passes in CI.