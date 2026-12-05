# ==============================================================================
# agent-harness Configuration (.env.example)
# Copy to .env for local development or live benchmark runs.
# Note: Offline scripted evals (`harness eval`) require ZERO environment variables.
# ==============================================================================

# --- Storage & Caching ---
# Default local SQLite cache & checkpoint database path
HARNESS_CACHE_URL=sqlite:///.harness/harness.db

# Optional Redis backend (requires `pip install "agent-harness[redis]"`)
# HARNESS_CACHE_URL=redis://localhost:6379/0

# Directory for append-only JSONL execution traces
HARNESS_TRACE_DIR=.harness/traces

# --- Default Session Budgets ---
HARNESS_MAX_STEPS=25
HARNESS_MAX_TOOL_CALLS=20
HARNESS_MAX_TOKENS=100000
HARNESS_MAX_WALL_TIME_MS=60000
HARNESS_MAX_REPAIRS=3

# --- Circuit Breaker & Executor Defaults ---
HARNESS_DEFAULT_TIMEOUT_MS=5000
HARNESS_BREAKER_FAILURE_THRESHOLD=3
HARNESS_BREAKER_COOLDOWN_MS=15000
HARNESS_MAX_OUTPUT_BYTES=65536

# --- Live Benchmark Mode Only (`harness eval --mode live`) ---
# Not needed for offline scripted benchmarks or CI regression gates
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
HARNESS_LIVE_MODEL=gpt-4o-mini

# --- v2.0 BYOK Providers & Local Mem0 (`Milestones 11–14`) ---
# Preferred vault path (file written with 0600 permissions)
HARNESS_CREDENTIALS_PATH=~/.harness/credentials.json
DEEPSEEK_API_KEY=
OPENROUTER_API_KEY=
OLLAMA_BASE_URL=http://localhost:11434/v1

# Embedded Local Mem0 Storage (`harness[mem0]`)
HARNESS_MEM0_QDRANT_PATH=.harness/mem0_qdrant
HARNESS_MEM0_HISTORY_DB=.harness/mem0_history.db
HARNESS_MEM0_EMBED_MODEL=nomic-embed-text
HARNESS_MEM0_LLM_MODEL=qwen2.5

# --- v2.0 Sandboxed Workspace & Studio UI (`harness ui`) ---
HARNESS_WORKSPACE_ROOT=.
HARNESS_STUDIO_HOST=127.0.0.1
HARNESS_STUDIO_PORT=8080