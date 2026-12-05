"""Layer 5 tests: Deterministic 75% token compaction & consecutive Mem0/Qdrant lifecycle."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio
import pytest
from pydantic import ValidationError

from harness import (
    Budgets,
    ContextAssembler,
    Harness,
    LocalMem0Adapter,
    MemoryType,
    Ok,
    SideEffect,
    ToolCall,
    read_trace,
)


def test_deterministic_75_pct_compaction_and_consecutive_mem0_qdrant_close(tmp_path: Path) -> None:
    # 1. ContextAssembler collapses older ToolFinished at >=75% max_tokens while preserving fixed slots
    h = Harness(budgets=Budgets(max_steps=10, max_tokens=200), trace_dir=tmp_path / "traces")

    @h.tool(side_effect=SideEffect.PURE)
    def emit_blob(tag: str) -> dict[str, str]:
        return {"tag": tag, "blob": "X" * 320}

    async def _run_trace() -> str:
        with h.session(task="compaction test", initial_state={"pinned": "keep-me"}) as s:
            assert isinstance(await s.execute(ToolCall(call_id="b1", tool="emit_blob", args={"tag": "1"})), Ok)
            assert isinstance(await s.execute(ToolCall(call_id="b2", tool="emit_blob", args={"tag": "2"})), Ok)
            s.finish()
            return s.run_id

    run_id = anyio.run(_run_trace)
    events = read_trace(tmp_path / "traces" / f"{run_id}.jsonl", run_id=run_id)
    assembled = ContextAssembler(truncation_ratio=0.75).assemble(
        system_policy="SYSTEM_POLICY_MARKER",
        active_skill="ACTIVE_SKILL_MARKER",
        session_state={"pinned": "keep-me"},
        events=events,
        budgets=Budgets(max_tokens=200),
    )
    rendered = "\n".join(m.content for m in assembled.messages)
    assert "SYSTEM_POLICY_MARKER" in rendered
    assert "ACTIVE_SKILL_MARKER" in rendered
    assert "keep-me" in rendered
    assert "[Truncated: see trace step #" in rendered
    assert len(assembled.truncated_steps) > 0

    # 2. Consecutive sessions cleanly close Qdrant client (no file lock errors) & enforce 3 MemoryTypes
    lock_held = False
    closes = 0

    class _FakeQdrantClient:
        def close(self) -> None:
            nonlocal lock_held, closes
            lock_held = False
            closes += 1

    class _FakeVectorStore:
        def __init__(self) -> None:
            self.client = _FakeQdrantClient()

    class _FakeMemory:
        def __init__(self) -> None:
            nonlocal lock_held
            if lock_held:
                raise RuntimeError("Storage folder is already accessed")
            lock_held = True
            self.vector_store = _FakeVectorStore()

        def add(self, messages: Any, *, user_id: str, metadata: dict[str, Any] | None = None) -> Any:
            return {"results": [{"id": "1", "memory": messages, "metadata": metadata}]}

        def search(
            self,
            query: str,
            *,
            user_id: str,
            limit: int = 5,
            filters: dict[str, Any] | None = None,
        ) -> Any:
            return {"results": []}

    for idx in range(2):
        adapter = LocalMem0Adapter(
            qdrant_path=tmp_path / ".harness" / "mem0_qdrant",
            history_db_path=tmp_path / ".harness" / "mem0_history.db",
            memory_factory=lambda _cfg: _FakeMemory(),
        )
        with h.session(task=f"mem0 session {idx}") as s:
            ok = adapter.add("User prefers compact logs", memory_type=MemoryType.USER_PREFERENCE, session=s)
            assert isinstance(ok, Ok)
            with pytest.raises((ValueError, ValidationError)):
                adapter.add("Arbitrary invalid", memory_type="arbitrary_category", session=s)
            s.finish()

    assert closes == 2
    assert lock_held is False
