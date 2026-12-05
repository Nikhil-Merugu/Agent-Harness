# `agent-harness`

**A deterministic execution runtime, guard pipeline, and adversarial evaluation engine for AI tool calls.**

> **LLMs are stochastic compilers; `agent-harness` is the deterministic CPU.**  
> Your model proposes actions. Plain, testable Python code decides whether each action runs. No LLM sits inside the guard path.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Dependencies](https://img.shields.io/badge/core_deps-pydantic_%7C_anyio_%7C_typer_%7C_rich-green.svg)](#architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why `agent-harness`?

Most agent frameworks focus on prompt orchestration while leaving tool execution fragile. In production, non-deterministic models hallucinate parameters, enter infinite retry loops, blow through token budgets, or execute destructive side effects after reading untrusted web pages.

`agent-harness` is a **zero-bloat, pluggable infrastructure primitive** (SQLite meets Envoy Proxy for AI tools) that wraps your existing Python tools or MCP servers **without forcing you to rewrite your agent loop**:

* **Drop-In Pluggability:** Wrap existing functions with `@harness.tool`, call `Session.execute()`, or sit in front of any MCP server via `harness mcp-proxy`.
* **Deterministic Contracts:** Enforce strict Pydantic v2 schemas (`extra="forbid"`), tool ordering (`requires=["verify_user"]`), and domain invariants *before* side effects occur.
* **Self-Healing Compiler Feedback:** Failed checks return a compact, single-line `ContractViolation` so the LLM can self-correct on its next turn.
* **Taint Tracking & Circuit Breakers:** Untrusted `READ` outputs taint the session and automatically block privileged `WRITE` tools; per-tool circuit breakers and cycle detectors stop infinite loops cold.
* **Canonical Caching & Time-Travel Replay:** Sub-5ms SQLite/Redis caching on canonical SHA-256 input hashes, plus `harness replay <run_id> --from-step N` for zero-spend local debugging.

---

## Quickstart

### 1. Installation
```bash
pip install agent-harness

# Optional extras
pip install "agent-harness[redis]"      # Distributed Redis tool cache
pip install "agent-harness[mcp]"        # Model Context Protocol proxy
pip install "agent-harness[eval-live]"  # OpenAI / Anthropic live cassette recorder
pip install "agent-harness[mem0]"       # Local Qdrant + SQLite Mem0 persistence (v2.0)
pip install "agent-harness[mcp-data]"   # Guarded SQL/DuckDB & Filesystem MCP servers (v2.0)
pip install "agent-harness[studio]"     # FastAPI local control plane & `harness ui` (v2.0)
```

### 2. Guard Existing Tools in 15 Lines
```python
import asyncio
from pydantic import BaseModel, Field
from harness import Harness, SideEffect, ContractViolation

harness = Harness()

class RefundArgs(BaseModel):
    order_id: str
    amount: float = Field(gt=0)

def within_order_total(call: RefundArgs, state: dict) -> ContractViolation | None:
    total = state.get("order_total", 0.0)
    if call.amount > total:
        return ContractViolation(
            code="PRECONDITION_FAILED",
            tool="refund_order",
            message=f"amount ({call.amount}) > order_total ({total})",
            hint=f"Retry with amount <= {total}",
        )
    return None

@harness.tool(
    schema=RefundArgs,
    side_effect=SideEffect.WRITE,
    requires=["verify_user"],
    pre_flight=[within_order_total],
)
async def refund_order(order_id: str, amount: float) -> dict:
    return {"refunded": True, "order_id": order_id, "amount": amount}
```

### 3. Run the Offline Adversarial Benchmark (`harness eval`)
Clone the repository and run the deterministic 50+ case chaos suite with zero API keys required:

```bash
git clone https://github.com/<your-username>/agent-harness.git
cd agent-harness
pip install -e ".[dev]"

harness eval evals/suite.yaml --min-pass-rate 0.95
```

---

## Honest Guarantees & Non-Claims

`agent-harness` enforces a narrow, verifiable systems guarantee: **invalid, malformed, cyclic, or budget-breaching tool calls routed through the harness do not execute.**

It deliberately does **not**:
* Judge the prose quality or factual truthfulness of final LLM text.
* Protect tools invoked outside the decorator or MCP proxy boundary.
* Claim "100% prompt injection detection"—instead, it bounds the blast radius deterministically via taint tracking and `WRITE` policy gates.

---

## Documentation

* [`ARCHITECTURE.md`](ARCHITECTURE.md) — Guard pipeline ordering, canonical hashing, circuit-breaker state machine, and threat model.
* [`API_DOCUMENTATION.md`](API_DOCUMENTATION.md) — Python SDK reference, `ReasonCode` catalog, and CLI flags.
* [`TASKS.md`](TASKS.md) — Milestone roadmap and exit gates.