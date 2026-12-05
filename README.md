# `agent-harness`

**A deterministic execution runtime, guard pipeline, and adversarial evaluation engine for AI tool calls.**

> **LLMs are stochastic compilers; `agent-harness` is the deterministic CPU.**  
> Your model proposes actions. Plain, testable Python code decides whether each action runs. No LLM sits inside the guard path.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Dependencies](https://img.shields.io/badge/core_deps-pydantic_%7C_anyio_%7C_typer_%7C_rich-green.svg)](ARCHITECTURE.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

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
Result: PASS (threshold: 95.0% | p50 guard overhead: 0.84ms | p95: 3.49ms)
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
Result: PASS (threshold: 95.0% | p50 guard overhead: 0.54ms | p95: 3.31ms)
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

harness eval evals/suite.yaml --min-pass-rate 0.95 --baseline evals/baseline.json
```

Optional extras:

```bash
pip install "agent-harness[redis]"      # Distributed Redis tool cache
pip install "agent-harness[mcp]"        # Official MCP SDK client bridge
pip install "agent-harness[mcp-data]"   # Guarded SQL/DuckDB & Sandboxed FS MCP servers
pip install "agent-harness[mem0]"       # Local Mem0 + embedded Qdrant persistent memory
pip install "agent-harness[studio]"     # FastAPI + Uvicorn control plane (`harness ui`)
pip install "agent-harness[eval-live]"  # OpenAI / Anthropic cassette recorder
pip install "agent-harness[all]"        # Everything above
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
```

### Protocol-Boundary Enforcement (`harness mcp-proxy`), MCP Data Servers & Replay

```bash
# Guard any upstream MCP server behind policy.yaml (blocks unregistered tools with TOOL_NOT_FOUND)
harness mcp-proxy --policy policy.yaml -- python my_mcp_server.py

# Launch guarded Read-Only SQL/DuckDB or Sandboxed Workspace FS MCP servers
harness mcp-sql --db analytics.duckdb --transport stdio
harness mcp-fs --root ./workspace --transport stdio

# Reconstruct state at step N via recorded state_diff without re-executing earlier tools
harness replay <run_id> --from-step 6 --trace-dir .harness/traces
```

### Terminal + Studio UI Demo (`harness ui` & BYOK Security Model)

```text
# 1. Start the local Control Plane & 4-panel Studio UI
$ harness ui --host 127.0.0.1 --port 8080 --workspace .
Harness Studio listening on http://127.0.0.1:8080

# 2. In Panel 1 (Provider & BYOK Vault):
#    - Select DeepSeek / OpenAI / Anthropic / OpenRouter / Ollama
#    - Enter your API key (saved strictly to ~/.harness/credentials.json with chmod 0600;
#      never written to SessionState or JSONL traces)
#    - Pick a model (e.g., deepseek-reasoner, gpt-5, claude-sonnet-4-5, or qwen3:8b)

# 3. In Panel 2 (Mode & Skill/Agent Picker):
#    - Create/select a SKILL.md bundle (e.g., refund-ops) and Execution Mode:
#      * plan       -> rejects all WRITE calls with TOOL_NOT_ALLOWED
#      * supervised -> pauses on WRITE/tainted calls into HALTED_NEEDS_HUMAN
#      * autonomous -> runs end-to-end inside Budgets & taint rules

# 4. In Panel 3 (Live Guard & Trace Timeline - SSE):
#    - Step 1 (verify_user)  -> OK
#    - Step 2 (lookup_order) -> OK
#    - Step 3 (refund)       -> HALTED_NEEDS_HUMAN (Approve / Edit Args / Deny card)
#    - Edit refund_amount -> $42.00 and click "Edit & Approve" -> DONE

# 5. In Panel 4 (One-Click Replay Inspector):
#    - Inspect step-by-step state_diff from step 2 via GET /api/runs/<run_id>/replay?from_step=2
```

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
