# Development Roadmap & Milestones: `agent-harness`

**Build Philosophy:** Vertical slices with hard exit gates. Every phase produces a runnable, tested artifact before moving to the next phase.

---

## Milestone Summary

| # | Milestone | Phase | Target Deliverable | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Foundation Contracts & Trace | Phase 1 | `ReasonCode`, `Verdict`, canonical hashing, JSONL trace (17 tests) | **DONE** |
| **2** | Drop-In Core & Executor | Phase 2 | `@harness.tool`, `ToolRegistry`, `Session.execute()`, `anyio` timeout/normalization | **DONE** |
| **3** | Contracts & Budgets | Phase 2 | Pre/post-flight predicates, `requires=[...]`, step/token/time/tool budgets | **DONE** |
| **4** | Cycle, Breaker & Checkpoint | Phase 3 | `(tool, args, state)` loop detector, per-tool circuit breaker, checkpoint/resume | **DONE** |
| **5** | Taint Tracking & Adversary v1 | Phase 3 | `PURE`/`READ`/`WRITE` taint ratchet, policy overrides, initial injection fixtures | **DONE** |
| **6** | Truth CLI & Chaos Suite | Phase 4 | `harness eval`, 50+ adversarial fixtures, `baseline.json` CI regression gate | **DONE** |
| **7** | Canonical Cache Layer | Phase 5 | SQLite cache (`<5ms` hits), `depends_on_state`, TTLs, Redis optional extra | **DONE** |
| **8** | Time-Travel Replay | Phase 5 | `harness replay <run_id> --from-step N` with `apply_diff` and zero-spend replay | **DONE** |
| **9** | Pluggable MCP Proxy | Phase 6 | Protocol-level proxy routing `tools/list` and `tools/call` through `Session` | **DONE** |
| **10** | Live Eval & Launch Docs | Phase 7 | Live-mode cassette evals with CIs, `bench-cache`, `ARCHITECTURE.md`, `README.md` | **DONE** |
| **11** | BYOK Router & Local Mem0 Context | Phase 8 (v2.0) | `ProviderRegistry`, `credentials.json` (`0600`), 4-slot Context Assembler, Mem0 Qdrant+SQLite | **NEXT** |
| **12** | MCP Data Connectors | Phase 9 (v2.0) | Read-only SQL/DuckDB MCP server (`LIMIT 500`, AST guard) & sandboxed FS MCP server | Planned |
| **13** | `SKILL.md` & Sub-Agent Builder | Phase 10 (v2.0) | `SKILL.md` `ToolRegistry` masking, `spawn_agent` budget/taint isolation, Goal-Check verifier | Planned |
| **14** | FastAPI Studio & Modes (`harness ui`) | Phase 11 (v2.0) | Control plane API, `plan`/`supervised`/`autonomous` modes, SSE stream, SPA Studio | Planned |
| **15** | v2.0 Adversarial Suite & Docs | Phase 12 (v2.0) | 25+ `evals/fixtures/v2/` attack scenarios, updated docs & recorded UI/terminal demo | Planned |

---

## Detailed Task Breakdown

### Phase 1: Foundation (Milestone 1 — Complete)
- [x] Define `ReasonCode`, `Verdict`, `ContractViolation`, and `Budgets` Pydantic v2 models.
- [x] Implement deterministic canonical JSON serializer and SHA-256 hasher (rejecting `NaN`/`Infinity`).
- [x] Implement JSON-serializable `SessionState` with shallow diffing (`compute_diff`, `apply_diff`).
- [x] Implement append-only JSONL `TraceWriter` and timestamp-normalized trace comparator.

### Phase 2: Drop-In Core (Milestones 2 & 3 — Complete)
- [x] **M2.1:** Build `ToolRegistry` supporting explicit Pydantic schemas, auto-generated type-hint schemas, `SideEffect` classes, and duplicate detection.
- [x] **M2.2:** Implement `ToolExecutor` using `anyio` (`fail_after` timeouts, `to_thread.run_sync` for sync functions, exception normalization, output size caps).
- [x] **M2.3:** Implement `@harness.tool` decorator with `contextvars` session binding and direct-call protection.
- [x] **M2.4:** Implement `Session.execute()` pipeline skeleton returning `Ok | ContractViolation | Halt`.
- [x] **M3.1:** Implement `SchemaGuard` handling raw JSON strings, `extra="forbid"`, and bounded `max_repairs` counters.
- [x] **M3.2:** Implement `ContractGuard` for `requires=[...]` dependency checks, pre-flight predicates (on read-only state copies), and post-flight invariants.
- [x] **M3.3:** Implement `BudgetGuard` checking `max_steps`, `max_tool_calls`, `max_tokens`, monotonic `max_wall_time_ms`, and per-tool call limits prior to execution.

### Phase 3: Resilience & Safety (Milestones 4 & 5 — Complete)
- [x] **M4.1:** Implement `CycleGuard` keying on `(tool, args_hash, state_hash)` with opt-in `allow_repeat=N`.
- [x] **M4.2:** Implement per-tool `CircuitBreaker` (`CLOSED` -> `OPEN` -> `HALF_OPEN`) counting only downstream execution faults.
- [x] **M4.3:** Implement `Checkpoint` serialization (`Session.to_checkpoint()` / `Session.from_checkpoint()`) preserving state, budgets, taint, and prerequisite history.
- [x] **M5.1:** Implement `TaintGuard` & `PolicyGuard` enforcing one-way taint propagation from untrusted `READ` tools and blocking `WRITE` tools unless `allow_when_tainted=True`.
- [x] **M5.2:** Author first adversarial fixtures covering indirect prompt injection, ping-pong loops, and downstream 504 storms.

### Phase 4: Proof & Regression Gate (Milestone 6 — Complete)
- [x] **M6.1:** Build `evals/reference_loop.py` (minimal unwrapped vs. wrapped agent harness-runner).
- [x] **M6.2:** Expand fixture library to **50+ deterministic cases** across `malformed/`, `tools/`, `adversarial/`, and `control/`.
- [x] **M6.3:** Build `harness eval` CLI command with `rich` comparison tables and `gate.py` comparing against `baseline.json`.
- [x] **M6.4:** Configure GitHub Actions CI workflow running offline regression gate on every PR.

### Phase 5: Speed & Debuggability (Milestones 7 & 8 — Complete)
- [x] **M7.1:** Implement `CacheBackend` protocol and `SQLiteCache` (WAL mode, TTL expiration, version & `depends_on_state` key invalidation).
- [x] **M7.2:** Implement `RedisCache` under `harness[redis]` extra passing the identical cache contract test suite.
- [x] **M8.1:** Implement `TraceReplayEngine` and `harness replay <run_id> --from-step N` CLI command.

### Phase 6: Protocol Reach (Milestone 9 — Complete)
- [x] **M9.1:** Build `adapters/mcp_proxy.py` intercepting MCP `tools/list` and `tools/call` requests and routing them through `Session.execute()`.
- [x] **M9.2:** Verify unregistered MCP tools are rejected at the proxy boundary (`TOOL_NOT_FOUND`).

### Phase 7: Publish & Evidence (Milestone 10 — Complete)
- [x] **M10.1:** Implement `harness eval --mode live` multi-trial cassette evaluation with Wilson 95% confidence intervals and `harness bench-cache` dual workloads.
- [x] **M10.2:** Finalize root `README.md`, `ARCHITECTURE.md`, and `API_DOCUMENTATION.md` with measured benchmark tables and examples.

### Phase 8: BYOK Provider Router & Context Manager (Milestone 11 — Next, v2.0)
- [ ] **M11.1:** Build `src/harness/providers/` (`ProviderRegistry` for DeepSeek, OpenAI, Anthropic, OpenRouter, Ollama + `~/.harness/credentials.json` vault with `0600` permissions, zero leaks to state/traces).
- [ ] **M11.2:** Build `src/harness/context/assembler.py` 4-slot prompt compiler (`SystemPolicy -> ActiveSkill -> PinnedSessionState -> RollingTraceWindow`) with 75% `max_tokens` truncation (`[Truncated: see trace step #N]`).
- [ ] **M11.3:** Build `src/harness/context/mem0_adapter.py` (`harness[mem0]`): embedded Qdrant (`.harness/mem0_qdrant`) + SQLite history (`.harness/mem0_history.db`), 3 `MemoryType` categories (`user_preference`, `domain_fact`, `failure_lesson`), taint write-block, `MemoryRetrieved` trace events for deterministic replay, and explicit `memory.vector_store.client.close()` on session shutdown.

### Phase 9: MCP Data Connectors (Milestone 12 — v2.0)
- [ ] **M12.1:** Build `src/harness/plugins/data/sql_server.py` (`MCPServer` stdio + Streamable HTTP) exposing `query_sql(sql)` & `inspect_schema()` (`SideEffect.READ`, `untrusted=True`), AST/keyword blocking DDL/DML (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `ATTACH`), and auto-`LIMIT 500`.
- [ ] **M12.2:** Build `src/harness/plugins/data/fs_server.py` exposing `read_file`, `list_dir`, `search_text` (`SideEffect.READ`, `untrusted=True`) and `write_draft` (`SideEffect.WRITE`, `allow_when_tainted=True` scoped to `./drafts/`), enforcing `Path.resolve().is_relative_to(workspace_root)`.

### Phase 10: Declarative `SKILL.md` & Sub-Agent Builder (Milestone 13 — v2.0)
- [ ] **M13.1:** Build `src/harness/skills/` parser & runtime for YAML frontmatter (`name`, `description`, `allowed_tools`, `memory_scopes`, `budget_override`, `taint_policy`) + Markdown instructions with dynamic `ToolRegistry` masking.
- [ ] **M13.2:** Build `src/harness/agents/` with `spawn_agent(role, task, skill_name)` carving <= 40% of remaining parent budgets, deducting actual usage, inheriting `parent.is_tainted`, and linking `parent_run_id` in traces.
- [ ] **M13.3:** Add pre-`DONE` Goal-Check Verifier validating final output against Pydantic schema + custom predicate, returning `REPAIR` if incomplete.

### Phase 11: FastAPI Control Plane & `harness ui` (Milestone 14 — v2.0)
- [ ] **M14.1:** Build `src/harness/studio/server.py` (`harness[studio]`, launched via `harness ui`): `/api/providers`, `/api/skills`, `/api/agents`, `/api/runs`, `/api/runs/{run_id}/stream` (SSE), `/api/runs/{run_id}/resume`.
- [ ] **M14.2:** Enforce kernel execution modes (`plan`, `supervised`, `autonomous`) in PolicyGuard + pause/resume card for `HALTED_NEEDS_HUMAN`.
- [ ] **M14.3:** Ship lightweight 4-panel SPA frontend (`src/harness/studio/static/`): BYOK Settings, Mode & Skill/Agent Picker, Live Trace Timeline with Approve/Edit/Deny card, and Replay Inspector.

### Phase 12: v2.0 Adversarial Eval Suite & Docs (Milestone 15 — v2.0)
- [ ] **M15.1:** Add 25+ new adversarial fixtures in `evals/fixtures/v2/` covering SQL DDL/injection, `../` traversal, tainted Mem0 writes, sub-agent budget-drain/recursive spawn, and `PLAN` mode privilege escalation.
- [ ] **M15.2:** Update `ARCHITECTURE.md`, `README.md`, `API_DOCUMENTATION.md`, and `md files/*.md` with v2.0 plugin architecture, BYOK security model, measured v2 suite results, and recorded terminal + UI demo.