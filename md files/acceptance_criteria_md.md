# Acceptance Criteria & Definition of Done: `agent-harness`

A milestone or release is considered **DONE** only when all criteria below are verified via automated `pytest` tests and offline CLI execution from a fresh clone.

---

## 1. Phase-by-Phase Exit Gates

### Phase 1: Foundation (Milestone 1 — Complete)
- [x] Canonical JSON hashing is invariant to dictionary key order, normalizes `-0.0` to `0.0`, rejects `NaN`/`Infinity`, and separates `tool_name` from `tool_version`.
- [x] `SessionState` rejects non-JSON-serializable values at write time and produces deterministic shallow diffs (`compute_diff` / `apply_diff`).
- [x] Trace events round-trip cleanly through JSONL, and two runs of the same scenario compare equal when wall-clock timestamps are ignored.

### Phase 2: Drop-In Core & Contracts (Milestones 2 & 3 — Complete)
- [x] **Zero-Rewrite Wrapping:** `@harness.tool` wraps both `def` and `async def` functions without modifying the caller's agent loop.
- [x] **Exception Shield:** `Session.execute()` returns `Ok | ContractViolation | Halt` and **never** allows a raw tool exception or timeout to escape into the caller's loop.
- [x] **Strict Schema Guard:** Truncated JSON returns `UNPARSEABLE_OUTPUT`; extra undeclared fields (`extra="forbid"`) or wrong types return `SCHEMA_INVALID` with 0 tool executions.
- [x] **Repair Bound:** Consecutive `REPAIR` verdicts increment a repair counter and escalate to a hard `REJECT` / `HALT` once `max_repairs` is reached.
- [x] **Pre/Post-Flight Contracts:** `requires=["verify_user"]` enforces prior tool success; pre-flight predicates receive a read-only state view so failed contracts cannot mutate session state.
- [x] **Pre-Execution Budgets:** `max_steps`, `max_tool_calls`, `max_tokens`, monotonic `max_wall_time_ms`, and per-tool call limits halt execution *before* invoking the tool.
- [x] **Trace Pairing:** Every `ToolStarted` event has a matching `ToolFinished` event (even on timeout/crash); pre-flight rejections never emit `ToolStarted`.

### Phase 3: Resilience & Taint Safety (Milestones 4 & 5 — Complete)
- [x] **Cycle Detector:** Identical `(tool, args_hash, state_hash)` halts on call #2 with `LOOP_DETECTED`; `allow_repeat=N` permits exactly $N+1$ total calls before halting.
- [x] **Per-Tool Circuit Breaker:** Trips to `OPEN` after `failure_threshold` downstream execution failures (ignoring model `SCHEMA_INVALID` errors), short-circuits in `<1 ms`, and probes once in `HALF_OPEN` after `cooldown_ms`.
- [x] **Checkpoint Round-Trip:** Serializing a halted session and calling `Session.from_checkpoint()` preserves `state_hash`, remaining budgets, `is_tainted`, and prerequisite history identically.
- [x] **Taint Firewall:** Untrusted `READ` outputs (both `Ok` and error messages) taint the session one-way; `WRITE` tools are blocked with `TAINTED_WRITE_BLOCKED` unless `allow_when_tainted=True`.

### Phase 4: Adversarial Eval & CI Gate (Milestone 6 — Complete)
- [x] `harness eval evals/suite.yaml --min-pass-rate 0.95` executes **50+ adversarial fixtures** offline with zero API keys.
- [x] Every fixture asserts strictly on machine-readable `ReasonCode`s and trace invariants—never on human prose message strings.
- [x] CI exits non-zero if pass rate falls below `--min-pass-rate` or regresses against `evals/baseline.json`.

### Phase 5: Canonical Cache & Replay (Milestones 7 & 8 — Complete)
- [x] Local SQLite cache serves `PURE` and TTL-valid `READ` hits in **$< 5\text{ ms}$ p95**, respecting `tool_version` and `depends_on_state`.
- [x] Redis cache backend (`harness[redis]`) passes the exact same cache contract test suite as SQLite.
- [x] `harness replay <run_id> --from-step N` reconstructs exact state at step $N$ via `apply_diff` and serves earlier tool results without executing live tool functions.

### Phase 6: MCP Proxy (Milestone 9 — Complete)
- [x] Existing MCP clients connect to `harness mcp-proxy` with zero client code changes.
- [x] Unregistered tools requested over MCP are blocked at the proxy boundary (`TOOL_NOT_FOUND`).

### Phase 7: Public Release Readiness (Milestone 10 — Complete)
- [x] Fresh `git clone` runs the full offline benchmark in a single documented command.
- [x] `README.md` reports only measured benchmark figures (separating scripted catch rate from live task success rate, and reporting dual-workload cache hit rates).

### Phase 8: BYOK Providers & Local Mem0 Context (Milestone 11 — v2.0)
- [ ] API keys stored in `~/.harness/credentials.json` (`0600`) or environment variables never appear in `session.state` or JSONL traces.
- [ ] `ContextAssembler` triggers deterministic truncation at 75% of `Budgets.max_tokens` with `[Truncated: see trace step #N]` pointers.
- [ ] Tainted sessions (`session.is_tainted == True`) cannot call `LocalMem0Adapter.add()`; blocked writes leave embedded Qdrant unmodified.
- [ ] `harness replay` reproduces identical prompts using recorded `MemoryRetrieved` trace events without querying Qdrant live.
- [ ] Consecutive sessions open and close `.harness/mem0_qdrant` cleanly without Qdrant lock contention (`memory.vector_store.client.close()`).

### Phase 9: Guarded MCP Data Connectors (Milestone 12 — v2.0)
- [ ] SQL/DuckDB MCP Server blocks `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, and `ATTACH` with `ReasonCode.PRECONDITION_FAILED` and auto-appends `LIMIT 500`.
- [ ] Workspace Filesystem MCP Server blocks `../../.env` traversal via `Path.resolve().is_relative_to(workspace_root)` (`ReasonCode.PRECONDITION_FAILED`) and permits `write_draft` while tainted only inside `./drafts/`.

### Phase 10: `SKILL.md` Loader & Sub-Agent Builder (Milestone 13 — v2.0)
- [ ] Active `SKILL.md` dynamically masks `ToolRegistry` to `allowed_tools` only.
- [ ] `spawn_agent` enforces bounded child budgets (<= 40% of remaining parent steps/tokens), deducts actual child usage from parent, inherits `parent.is_tainted`, and records `parent_run_id` in traces.
- [ ] Goal-Check Verifier runs before transitioning to `DONE` and returns `REPAIR` when final output/post-condition fails.

### Phase 11: Studio Control Plane & Modes (Milestone 14 — v2.0)
- [ ] `harness ui` starts the FastAPI Studio (`harness[studio]`), allows BYOK/Ollama setup (`POST /api/providers`), and exposes SSE trace tailing (`GET /api/runs/{run_id}/stream`).
- [ ] `PLAN` mode rejects all `SideEffect.WRITE` calls (`TOOL_NOT_ALLOWED`); `SUPERVISED` mode pauses on `WRITE`/tainted calls (`HALTED_NEEDS_HUMAN`) and resumes via Approve / Edit Args / Deny; checkpoint can be replayed from step 2.

### Phase 12: v2.0 Adversarial Eval Suite & Docs (Milestone 15 — v2.0)
- [ ] 25+ new adversarial fixtures in `evals/fixtures/v2/` execute offline and pass CI regression gate (`--min-pass-rate 0.95`).
- [ ] `ARCHITECTURE.md`, `README.md`, and `.md` specs document the v2.0 plugin architecture, BYOK security model, and UI/terminal demo.

---

## 2. Release Definition of Done
1. `ruff check .` passes with 0 warnings.
2. `mypy --strict src/harness` passes with 0 errors.
3. `pytest` passes 100% of unit, integration, and adversarial fixture tests.
4. `harness eval evals/suite.yaml --min-pass-rate 0.95` passes in CI.