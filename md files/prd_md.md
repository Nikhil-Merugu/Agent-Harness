# Product Requirements Document (PRD): `agent-harness`

**Version:** 2.0  
**Status:** v1.0 (Milestones 1–10) Complete; v2.0 (Milestones 11–15) Specified for Development  
**Target Release:** v0.1.0 (Complete) -> v2.0.0 (Next)

---

## 1. Executive Summary

`agent-harness` is an open-source, pluggable, framework-agnostic execution runtime and deterministic verifier for AI tool execution. Shipped as a zero-bloat Python library and CLI (`pip install agent-harness`), it sits between **any** LLM agent loop (raw OpenAI/Anthropic SDKs, LangGraph, LlamaIndex, CrewAI, or Model Context Protocol clients) and real-world, side-effecting tools.

**Core Thesis:** *LLMs are stochastic compilers; the harness is the deterministic CPU.* The model proposes tool calls, and plain, deterministic, unit-testable Python code decides whether each action runs. No LLM sits in the guard path.

---

## 2. Target Persona & Problem Statement

### 2.1 Primary User Persona
* **Role:** Staff AI Engineer, Founding Engineer, or Infrastructure Engineer.
* **Context:** Moving an internal or customer-facing tool-calling agent from ~65% staging reliability to 99%+ production reliability without rewriting their existing orchestration codebase.
* **Pain Points:**
  * Agents silently corrupt state, execute destructive actions after indirect prompt injections, or loop infinitely on flaky APIs.
  * Existing frameworks lock developers into heavy abstractions or rely on fragile "LLM-as-a-judge" guardrails that add latency and non-determinism.
  * Debugging multi-step production failures requires re-running expensive LLM loops from scratch.

### 2.2 Product Positioning
* **Analogy:** SQLite meets Envoy Proxy, built for AI tool execution.
* **Pluggability Mandate:** Zero lock-in. Users adopt the harness via a single Python decorator (`@harness.tool`), direct `Session.execute()` calls, or an MCP proxy boundary—keeping their own agent loop intact.

---

## 3. Scope & Explicit Non-Claims

### 3.1 What `agent-harness` Guarantees
Invalid, unsafe, malformed, cyclic, or budget-breaching tool calls routed through the harness **will not execute**.

### 3.2 What `agent-harness` Deliberately Does Not Claim
1. **Answer Quality:** Does not judge semantic truthfulness or prose quality of final LLM responses.
2. **Unwrapped Tools:** Cannot protect tools invoked outside the harness boundary (coverage is enforced at the protocol boundary via the MCP proxy).
3. **100% Prompt Injection Detection:** Treats heuristic scanning as secondary; relies on deterministic **taint tracking** and **privilege policy** to bound the blast radius when untrusted data enters context.

---

## 4. Functional Requirements

| ID | Feature Area | Requirement Description | Priority |
| :--- | :--- | :--- | :--- |
| **FR-1** | **Pluggable Adapters** | Support `@harness.tool` decorator (sync & async), programmatic `Session.execute()`, and MCP (`tools/list`, `tools/call`) stdio/SSE proxy. | P0 |
| **FR-2** | **Strict Schema Enforcement** | Validate inputs/outputs via Pydantic v2 (`extra="forbid"`), rejecting `NaN`/`Infinity` and truncated JSON with `UNPARSEABLE_OUTPUT` or `SCHEMA_INVALID`. | P0 |
| **FR-3** | **Pre/Post-Flight Contracts** | Support declarative ordering (`requires=["verify_user"]`) and pure Python state predicates `(call, state) -> ContractViolation | None`. | P0 |
| **FR-4** | **Self-Healing Feedback** | Return compact, compiler-style `ContractViolation` strings (`ContractViolation[CODE] tool: msg. Hint.`) bounded by `max_repairs`. | P0 |
| **FR-5** | **Budget & Rate Governance** | Enforce hard pre-execution caps on `max_steps`, `max_tool_calls`, `max_tokens`, `max_wall_time_ms`, and per-tool call limits. | P0 |
| **FR-6** | **Cycle Detection** | Halt runs when `(tool, args_hash, state_hash)` repeats, while allowing opt-in polling via `allow_repeat=N`. | P0 |
| **FR-7** | **Per-Tool Circuit Breaker** | Track downstream execution failures (`CLOSED` -> `OPEN` -> `HALF_OPEN` after cooldown) per tool without tripping on model schema errors. | P1 |
| **FR-8** | **Taint Tracking & Policy** | Classify tools as `PURE`, `READ`, or `WRITE`. Untrusted `READ` outputs taint the session; `WRITE` tools are blocked while tainted unless explicitly permitted (`allow_when_tainted=True`). | P0 |
| **FR-9** | **Checkpoint & Resume** | Serialize full session state, budgets, taint flags, and history upon `HALTED_NEEDS_HUMAN` or `BUDGET_EXCEEDED` for deterministic resumption. | P1 |
| **FR-10** | **Canonical Caching** | Cache `PURE` and TTL-bounded `READ` outputs keyed by `sha256(canonical_json({tool, version, args, state_deps}))` in SQLite (default) or Redis (extra). | P1 |
| **FR-11** | **Trace & Time-Travel Replay** | Emit append-only JSONL traces and support `harness replay <run_id> --from-step N` without re-executing earlier tool calls. | P1 |
| **FR-12** | **Adversarial Eval & CI Gate** | Provide `harness eval suite.yaml --min-pass-rate 0.95` running 50+ adversarial cases (unwrapped vs. wrapped) against a committed `baseline.json`. | P0 |
| **FR-13** | **BYOK Vault & Provider Router (v2.0)** | Route DeepSeek, OpenAI, Anthropic, OpenRouter, and Ollama calls via `ProviderRegistry`; store keys strictly in `~/.harness/credentials.json` (`0600`) or env vars—never in `session.state` or traces. | P0 |
| **FR-14** | **4-Slot Context & Taint-Guarded Mem0 (v2.0)** | Compile deterministic 4-slot prompts (`SystemPolicy -> ActiveSkill -> PinnedSessionState -> RollingTraceWindow`, truncating at 75% `max_tokens`); persist `user_preference`/`domain_fact`/`failure_lesson` in local Mem0 (Qdrant + SQLite), blocking `add()` while tainted and recording `MemoryRetrieved` events for replay. | P0 |
| **FR-15** | **Guarded MCP Data Connectors (v2.0)** | Provide read-only SQL/DuckDB (`LIMIT 500`, AST DDL/DML block) and sandboxed Filesystem (`Path.resolve().is_relative_to(workspace_root)`, tainted `./drafts/`-only writes) MCP servers (`mcp>=2.0`). | P0 |
| **FR-16** | **Declarative `SKILL.md` & Sub-Agents (v2.0)** | Dynamically mask `ToolRegistry` per active `SKILL.md` (`allowed_tools`); support `spawn_agent` carving <= 40% of remaining budgets, inheriting taint, linking `parent_run_id`, and running pre-`DONE` Goal-Check verification. | P1 |
| **FR-17** | **Local Studio Control Plane & Modes (v2.0)** | Serve FastAPI + SPA UI (`harness ui`, extra `harness[studio]`) enforcing `plan` / `supervised` / `autonomous` modes, live SSE trace tailing, checkpoint Approve/Edit/Deny, and replay inspector. | P1 |

---

## 5. Non-Functional Requirements

* **Latency Overhead:** Guard pipeline overhead (excluding tool execution and cache miss I/O) $< 2\text{ ms}$ p95; local SQLite cache hit $< 5\text{ ms}$ p95.
* **Dependency Footprint:** Core runtime limited to `pydantic>=2.0`, `anyio`, `typer`, and `rich`. Zero framework bloat (no LangChain, LlamaIndex, or torch).
* **Determinism:** Identical inputs and traces must yield byte-identical canonical hashes, verdicts, and stable trace comparisons (ignoring wall-clock timestamps).
* **Crash Safety:** JSONL trace events flushed per line (`flush=True`); SQLite cache configured with WAL mode.

---

## 6. Success Metrics (Benchmark Targets)

All public claims must follow strict honesty rules (reporting measured values from committed CLI commands):
* **Adversarial Catch Rate (Scripted Mode):** $\ge 95\%$ across 50+ edge-case fixtures vs. $\le 65\%$ baseline unwrapped loop.
* **Cache Hit Latency:** $< 5\text{ ms}$ p95 on local SQLite cache hits.
* **CI Regression Gate:** Zero network dependency for deterministic regression testing in GitHub Actions.