# Storage & Persistence Schemas: `agent-harness`

`agent-harness` avoids heavy external database dependencies by using **SQLite (WAL mode)** for local caching/checkpoint indexing and **append-only JSONL** for immutable execution traces. Redis uses an identical key-value layout as an optional extra.

---

## 1. SQLite Cache & Checkpoint Store (`.harness/harness.db`)

Initialized automatically with `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;` for fast concurrent reads and crash resilience.

### 1.1 Table: `tool_cache`
Stores deterministic outputs for `PURE` and `READ` tools.

```sql
CREATE TABLE IF NOT EXISTS tool_cache (
    cache_key       TEXT PRIMARY KEY,          -- SHA-256 hex of canonical {tool, version, args, state_deps}
    tool_name       TEXT NOT NULL,             -- Registered tool identifier
    tool_version    TEXT NOT NULL,             -- Semantic/schema version for invalidation
    side_effect     TEXT NOT NULL,             -- 'PURE' | 'READ'
    output_json     TEXT NOT NULL,             -- Canonical JSON-serialized return value
    created_at_ms   INTEGER NOT NULL,          -- Epoch milliseconds at write time
    expires_at_ms   INTEGER,                   -- NULL for PURE tools; epoch ms for TTL-bounded READ tools
    hit_count       INTEGER NOT NULL DEFAULT 0 -- Telemetry counter for benchmark hit-rate reporting
);

CREATE INDEX IF NOT EXISTS idx_tool_cache_expires
    ON tool_cache (expires_at_ms)
    WHERE expires_at_ms IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_tool_cache_tool
    ON tool_cache (tool_name, tool_version);
```

### 1.2 Table: `checkpoints`
Stores serialized snapshots of halted sessions (`HALTED_NEEDS_HUMAN` or `BUDGET_EXCEEDED`) for human-in-the-loop resumption.

```sql
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id   TEXT PRIMARY KEY,          -- UUIDv7 / ULID string
    run_id          TEXT NOT NULL,             -- Parent session run identifier
    step_index      INTEGER NOT NULL,          -- Step at which halt occurred
    status          TEXT NOT NULL,             -- 'HALTED_NEEDS_HUMAN' | 'BUDGET_EXCEEDED'
    reason_code     TEXT NOT NULL,             -- Machine-readable ReasonCode
    state_hash      TEXT NOT NULL,             -- SHA-256 of session_state_json
    payload_json    TEXT NOT NULL,             -- Full serialized Checkpoint Pydantic model
    created_at_ms   INTEGER NOT NULL,
    resumed_at_ms   INTEGER                    -- NULL until Session.from_checkpoint() consumes it
);

CREATE INDEX IF NOT EXISTS idx_checkpoints_run_id
    ON checkpoints (run_id, step_index);
```

---

## 2. Optional Redis Cache Layout (`harness[redis]`)

When configured via `HARNESS_CACHE_URL=redis://...`, the Redis backend mirrors `tool_cache` using native Redis `SET ... PX <ttl_ms>` expiration:

* **Key Pattern:** `harness:cache:v1:{tool_name}:{tool_version}:{cache_key}`
* **Value:** UTF-8 JSON payload `{"output": <value>, "created_at_ms": <int>}`
* **TTL:** Omitted for `PURE` tools; set to `ttl_seconds * 1000` ms for `READ` tools.

---

## 3. Immutable Trace Log Schema (`.harness/traces/<run_id>.jsonl`)

Every line is a self-contained JSON object discriminated by `"event_type"`. Flushed synchronously after every event.

| `event_type` | Required Fields | Purpose |
| :--- | :--- | :--- |
| `RunStarted` | `run_id`, `ts_ms`, `budgets`, `initial_state_hash` | Establishes baseline budgets and initial state snapshot. |
| `ModelProposed` | `run_id`, `step`, `ts_ms`, `tool`, `raw_args`, `tokens_in`, `tokens_out` | Optional hook enabling zero-LLM-spend deterministic replay. |
| `GuardVerdict` | `run_id`, `step`, `ts_ms`, `guard`, `verdict` (`allow`/`reject`/`repair`), `reason_code`, `args_hash` | Records exact guard decision and latency before tool execution. |
| `ToolStarted` | `run_id`, `step`, `ts_ms`, `tool`, `version`, `args_hash`, `cache_status` (`HIT`/`MISS`/`BYPASS`) | Marks entry into cache or isolated executor. |
| `ToolFinished` | `run_id`, `step`, `ts_ms`, `tool`, `ok`, `output_or_error`, `duration_ms`, `state_diff`, `new_state_hash`, `is_tainted` | Captures tool output, shallow state diff, and taint state for `apply_diff` replay. |
| `MemoryRetrieved` *(v2.0)* | `run_id`, `step`, `ts_ms`, `query`, `memory_types`, `items` | Records Mem0 hits so `harness replay` replays identical prompts offline without querying Qdrant. |
| `AgentSpawned` *(v2.0)* | `run_id`, `parent_run_id`, `step`, `ts_ms`, `child_run_id`, `role`, `skill_name`, `allocated_budgets` | Links child sub-agent traces cleanly to parent session lineage. |
| `RunFinished` | `run_id`, `step`, `ts_ms`, `status`, `reason_code`, `checkpoint_id`, `totals`, `parent_run_id` *(optional)* | Final run summary (`DONE`, `HALTED_NEEDS_HUMAN`, `BUDGET_EXCEEDED`, `ABORTED`). |

---

## 4. v2.0 Local Storage Paths (`~/.harness/` & `.harness/`)

1. **BYOK Credential Vault (`~/.harness/credentials.json`):**
   - Stores encrypted/raw BYOK provider configurations (`openai`, `anthropic`, `deepseek`, `openrouter`, `ollama`) with POSIX `0600` (user read/write only) permissions enforced on write.
   - **Invariant:** Credentials are injected into outbound LLM adapter calls only—never serialized into `SessionState`, `ToolCall`, `Checkpoint`, or `.jsonl` traces.
2. **Embedded Mem0 Vector Store (`.harness/mem0_qdrant`):**
   - Local embedded Qdrant storage directory used by `LocalMem0Adapter` (`harness[mem0]`). Must be closed via `memory.vector_store.client.close()` on session shutdown to prevent embedded lock errors across consecutive runs.
3. **Mem0 History DB (`.harness/mem0_history.db`):**
   - Local SQLite audit table tracking Mem0 memory mutations filtered strictly across `MemoryType` (`user_preference`, `domain_fact`, `failure_lesson`) from untainted sessions only.