# agent-harness

A deterministic trust boundary between an LLM and tool execution.
The model proposes; the harness disposes. No LLM runs inside the guard path.

Status: milestone 1 (contracts + trace). See docs as milestones land.

    pip install -e ".[dev]"   # or: pip install pydantic pytest
    pytest
