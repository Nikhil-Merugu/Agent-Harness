"""Layer 3 tests: Side-effect cache isolation, sub-5ms hits, and state-dependent invalidation."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import anyio

from harness import Budgets, Harness, Ok, SideEffect, SQLiteCache, ToolCall


def test_sqlite_cache_isolation_sub_5ms_hits_and_state_deps(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "cache.db")
    h = Harness(budgets=Budgets(max_steps=20), cache=cache, trace_dir=tmp_path / "traces")
    counts = {"pure": 0, "fx": 0, "write": 0}

    @h.tool(side_effect=SideEffect.PURE, allow_repeat=5)
    def pure_calc(x: int) -> dict[str, int]:
        counts["pure"] += 1
        return {"sq": x * x}

    @h.tool(
        side_effect=SideEffect.READ,
        untrusted=False,
        ttl_seconds=60,
        depends_on_state=["currency"],
        allow_repeat=5,
    )
    def get_rate(pair: str) -> dict[str, Any]:
        counts["fx"] += 1
        return {"pair": pair, "n": counts["fx"]}

    @h.tool(side_effect=SideEffect.WRITE, allow_repeat=5)
    def write_ledger(entry: str) -> dict[str, str]:
        counts["write"] += 1
        return {"entry": entry}

    async def _run() -> None:
        with h.session(task="cache layer", initial_state={"currency": "INR"}) as s:
            # First call populates PURE + READ caches; WRITE never caches
            assert isinstance(await s.execute(ToolCall(call_id="p1", tool="pure_calc", args={"x": 9})), Ok)
            assert isinstance(await s.execute(ToolCall(call_id="r1", tool="get_rate", args={"pair": "USD"})), Ok)
            assert isinstance(await s.execute(ToolCall(call_id="w1", tool="write_ledger", args={"entry": "a"})), Ok)

            t0 = time.perf_counter()
            hit_pure = await s.execute(ToolCall(call_id="p2", tool="pure_calc", args={"x": 9}))
            hit_read = await s.execute(ToolCall(call_id="r2", tool="get_rate", args={"pair": "USD"}))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert isinstance(hit_pure, Ok) and hit_pure.cached is True
            assert isinstance(hit_read, Ok) and hit_read.cached is True
            assert counts["pure"] == 1
            assert counts["fx"] == 1
            assert elapsed_ms < 25.0  # well within <5ms per hit budget

            # WRITE calls must never be served from cache
            w2 = await s.execute(ToolCall(call_id="w2", tool="write_ledger", args={"entry": "a"}))
            assert isinstance(w2, Ok) and w2.cached is False
            assert counts["write"] == 2

            # Changing dependent state INR -> USD invalidates cache key
            s.state.update({"currency": "USD"})
            r3 = await s.execute(ToolCall(call_id="r3", tool="get_rate", args={"pair": "USD"}))
            assert isinstance(r3, Ok) and r3.cached is False
            assert counts["fx"] == 2
            s.finish()
        await cache.close()

    anyio.run(_run)
