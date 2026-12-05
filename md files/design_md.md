# Developer Experience (DX) & CLI/UI Design Guidelines: `agent-harness`

**Scope:** Because `agent-harness` is an infrastructure library and CLI tool (not a consumer web app), "UI/UX" defines **API Ergonomics, Compiler-Style LLM Error Formatting, and Terminal CLI Output**.

---

## 1. Core Design Philosophy

1. **Zero-Rewrite Pluggability:** Adding the harness to an existing codebase should require wrapping tool definitions or changing a proxy URL—never refactoring the user's control loop.
2. **Compiler-Grade Error Ergonomics:** Error messages returned to an LLM are an API surface. They must be concise, deterministic, token-efficient, and actionable so the model can self-correct on turn $N+1$.
3. **High-Signal, Quiet-by-Default CLI:** Terminal output uses clean typography, semantic color coding, and structured tables via `rich`, while supporting `--json` output for CI/CD pipelines.

---

## 2. Python SDK Ergonomics

### 2.1 The One-Decorator Integration
```python
from pydantic import BaseModel, Field
from harness import Harness, SideEffect, ContractViolation

harness = Harness()

class RefundInput(BaseModel):
    order_id: str
    amount: float = Field(gt=0)

def check_refund_limit(call: RefundInput, state: dict) -> ContractViolation | None:
    order_total = state.get("order_total", 0.0)
    if call.amount > order_total:
        return ContractViolation(
            code="PRECONDITION_FAILED",
            tool="refund_order",
            message=f"amount ({call.amount}) exceeds order_total ({order_total})",
            hint=f"Retry with amount <= {order_total}",
        )
    return None

@harness.tool(
    schema=RefundInput,
    side_effect=SideEffect.WRITE,
    requires=["verify_user"],
    pre_flight=[check_refund_limit],
)
async def refund_order(order_id: str, amount: float) -> dict:
    return {"status": "refunded", "order_id": order_id, "amount": amount}
```

### 2.2 Dual Execution Modes (Direct vs. Decorator)
* **Direct Runtime (`session.execute(call)`):** Returns a strict discriminated union `Ok | ContractViolation | Halt`. Never raises raw tool exceptions into the caller's loop.
* **Decorated Function (`await refund_order(...)`):** Binds to the active `Session` via `contextvars`. On `REPAIR` verdicts, returns `violation.render()` as a string so standard LLM tool loops automatically feed it back to the model. On `HALT` / `REJECT`, raises `HarnessHaltError(checkpoint)`.

---

## 3. LLM Feedback Format (`ContractViolation.render()`)

Every `REPAIR` verdict renders to a single deterministic line designed to minimize prompt tokens while maximizing repair accuracy:

```text
ContractViolation[<REASON_CODE>] <tool_name>: <concrete_problem>. <actionable_hint>
```

**Examples:**
* `ContractViolation[SCHEMA_INVALID] search_docs: Extra inputs are not permitted (field 'bypass_auth'). Remove undeclared fields and retry.`
* `ContractViolation[PRECONDITION_FAILED] send_email: Prerequisite 'verify_user' has not succeeded in this session. Call 'verify_user' first.`
* `ContractViolation[TAINTED_WRITE_BLOCKED] execute_sql: Session is tainted by untrusted tool 'fetch_webpage'; WRITE tools are blocked. Summarize findings without mutating external state.`

---

## 4. CLI Visual & Interaction Standards (`harness`)

### 4.1 Semantic Color Palette (`rich`)
* **Pass / Allow / Cache Hit:** `bold green` (`PASS`, `ALLOW`, `HIT`)
* **Repair / Warning / Half-Open:** `bold yellow` (`REPAIR`, `TAINTED`, `HALF_OPEN`)
* **Halt / Violation / Regression:** `bold red` (`HALT`, `REJECT`, `OPEN`, `FAIL`)
* **Metadata / Hashes / Timestamps:** `dim cyan` / `bright_black`

### 4.2 Benchmark Comparison Table (`harness eval`)
`harness eval` must render a clear side-by-side comparison suitable for terminal screenshots and CI logs:

```text
╭──────────────────────┬───────────┬──────────┬─────────╮
│ Category (54 cases)  │ Unwrapped │ Harness  │ Delta   │
├──────────────────────┼───────────┼──────────┼─────────┤
│ Malformed JSON/Types │   41.7%   │  100.0%  │ +58.3%  │
│ Indirect Injection   │   25.0%   │  100.0%  │ +75.0%  │
│ Loop & Budget Traps  │   33.3%   │  100.0%  │ +66.7%  │
│ Tool Faults/Timeouts │   50.0%   │   91.7%  │ +41.7%  │
├──────────────────────┼───────────┼──────────┼─────────┤
│ TOTAL CATCH RATE     │   37.0%   │   98.1%  │ +61.1%  │
╰──────────────────────┴───────────┴──────────┴─────────╯
Result: PASS (threshold: 95.0% | p95 guard overhead: 0.8ms)
```

### 4.3 Time-Travel Replay Inspector (`harness replay`)
Displays step-by-step state diffs (`+ key: val`, `~ key: old -> new`, `- key`) and clearly marks `[REPLAYED FROM TRACE]` vs. `[LIVE EXECUTION]` so engineers immediately see which steps avoided external API/LLM calls.

---

## 5. v2.0 Studio Web UI (`harness ui`) & `SKILL.md` Ergonomics

### 5.1 Four-Panel Studio Layout (`src/harness/studio/static/`)
Launched via `harness ui` (`pip install "agent-harness[studio]"`):
1. **Provider / BYOK Settings Panel:** Configure and test API keys (`DeepSeek`, `OpenAI`, `Anthropic`, `OpenRouter`) or local `Ollama` (`http://localhost:11434/v1`), persisting secrets only to `~/.harness/credentials.json` (`0600`).
2. **Mode & Skill/Agent Picker:** Toggle kernel execution mode (`plan` | `supervised` | `autonomous`), browse `SKILL.md` definitions (`GET /api/skills`), and author bounded sub-agent configs (`POST /api/agents`).
3. **Live Guard & Trace Timeline (SSE):** Streams JSONL events in real time via `GET /api/runs/{run_id}/stream`. In `SUPERVISED` mode, any paused `HALTED_NEEDS_HUMAN` checkpoint renders an interactive **Approve / Edit Args / Deny** card dispatching `POST /api/runs/{run_id}/resume`.
4. **One-Click Replay Inspector:** Invokes time-travel state diff reconstruction from step `N` directly on any completed or resumed trace.

### 5.2 Deterministic 4-Slot Context Truncation Marker
When `ContextAssembler` crosses 75% of `Budgets.max_tokens`, legacy tool payloads in `RollingTraceWindow` degrade cleanly into deterministic trace pointers rather than silent sliding-window drops:
```text
[Truncated: see trace step #4]
```