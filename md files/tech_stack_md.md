# Technology Stack & Dependency Policy: `agent-harness`

**Core Principle:** Zero framework bloat. Every dependency in the core package must justify its presence by solving a foundational systems problem (validation, structured concurrency, CLI UX) without pulling transitive ML/LLM SDK trees.

---

## 1. Core Runtime Stack

| Layer | Technology | Version | Justification |
| :--- | :--- | :--- | :--- |
| **Language** | Python | `>= 3.11` | Native `asyncio.TaskGroup`, `tomllib`, `StrEnum`, `Self`, and fast exception groups. |
| **Schema & Contracts** | `pydantic` | `>= 2.6, < 3.0` | Rust-backed validation, `ConfigDict(extra="forbid")`, discriminated unions for trace events, and JSON schema export. |
| **Async & Concurrency** | `anyio` | `>= 4.3` | Structured concurrency, deterministic cancellation scopes (`fail_after`), and safe sync-to-thread offloading (`to_thread.run_sync`). |
| **CLI Framework** | `typer` | `>= 0.12` | Clean type-annotated CLI subcommands (`eval`, `replay`, `inspect`, `proxy`) with minimal boilerplate. |
| **Terminal Rendering** | `rich` | `>= 13.7` | High-contrast tables, state diff trees, and live progress indicators for benchmark runs. |
| **Default Storage** | `sqlite3` | Python Stdlib | Zero-config local persistence for canonical tool output caching and checkpoint indexing (WAL mode). |
| **Trace Format** | JSONL (`json`) | Python Stdlib | Append-only, line-flushed, streamable audit log readable by `jq`, Python, and CI parsers. |
| **Eval Fixtures** | `pyyaml` | `>= 6.0` | Human-readable YAML test fixtures for the 50+ adversarial chaos scenarios. |

---

## 2. Optional Pluggable Extras (`pyproject.toml`)

Users install only what their production environment requires:

* `pip install agent-harness[redis]`
  * **`redis>=5.0` (`redis.asyncio`):** Distributed canonical tool cache across multi-worker agent deployments.
* `pip install agent-harness[mcp]`
  * **`mcp>=1.0`:** Official Model Context Protocol SDK for wrapping any MCP server behind `Session.execute()`.
* `pip install agent-harness[eval-live]`
  * **`openai>=1.30`, `anthropic>=0.28`:** Used strictly by `harness eval --mode live` to generate recorded response cassettes for statistical benchmarks.
* `pip install agent-harness[mem0]` *(v2.0)*
  * **`mem0ai`, `qdrant-client`:** Embedded local Qdrant + SQLite Mem0 persistence wired to Ollama (`nomic-embed-text`, `qwen2.5` / `qwen3:8b`) or BYOK keys.
* `pip install agent-harness[mcp-data]` *(v2.0)*
  * **`mcp>=2.0`, `duckdb`, `sqlglot`:** Pluggable read-only SQL/DuckDB and sandboxed workspace filesystem `MCPServer` connectors.
* `pip install agent-harness[studio]` *(v2.0)*
  * **`fastapi`, `uvicorn[standard]`, `sse-starlette`:** Local-first control plane server & SSE trace tailer backing `harness ui`.

---

## 3. Developer & CI Tooling

| Tool | Purpose | Configuration Standard |
| :--- | :--- | :--- |
| **`pytest` + `pytest-asyncio`** | Unit, property, and adversarial fixture test suite | `asyncio_mode = "auto"`, deterministic clock fixtures |
| **`mypy`** | Static type checking | `--strict` mode enabled across `src/harness` |
| **`ruff`** | Linting and code formatting | Enforces import sorting, modern Python 3.11+ idioms, and zero unused variables |
| **`uv` / `hatchling`** | Packaging and fast virtual environment builds | PEP 621 compliant `pyproject.toml` |
| **GitHub Actions** | Automated CI pipeline | Runs `ruff`, `mypy --strict`, `pytest`, and `harness eval --min-pass-rate 0.95` offline |

---

## 4. Explicitly Excluded Technologies

* **No LangChain / LlamaIndex / CrewAI in core:** The harness wraps those frameworks from the outside; importing them inside core would create circular ecosystems and massive install footprints.
* **No Embedded Vector Databases / Embedding Models in core:** Semantic caching introduces non-deterministic false hits; exact canonical SHA-256 hashing is deterministic and executes in $<1\text{ ms}$.