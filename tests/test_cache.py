from __future__ import annotations

import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import anyio
import pytest

from harness import (
    Budgets,
    CacheBackend,
    CacheEntry,
    ContractViolation,
    Harness,
    MemoryCache,
    Ok,
    ReasonCode,
    RedisCache,
    SessionState,
    SideEffect,
    SQLiteCache,
    ToolCall,
    cache_from_url,
)
from harness.cache.redis import _load_redis_client


class FakeAsyncRedis:
    """In-memory async Redis stub verifying RedisCache key/TTL/scan behavior."""

    def __init__(self, clock_ms: Any) -> None:
        self._clock_ms = clock_ms
        self._data: dict[str, tuple[str, int | None]] = {}
        self.last_px: int | None = None

    async def get(self, name: str) -> str | None:
        item = self._data.get(name)
        if item is None:
            return None
        val, expires_at = item
        if expires_at is not None and self._clock_ms() >= expires_at:
            self._data.pop(name, None)
            return None
        return val

    async def set(self, name: str, value: str, px: int | None = None) -> bool:
        self.last_px = px
        expires_at = self._clock_ms() + px if px is not None else None
        self._data[name] = (value, expires_at)
        return True

    async def delete(self, *names: str) -> int:
        removed = 0
        for n in names:
            if n in self._data:
                del self._data[n]
                removed += 1
        return removed

    async def scan_iter(self, match: str | None = None) -> AsyncIterator[str]:
        prefix = (match or "").rstrip("*")
        for k in list(self._data):
            if k.startswith(prefix):
                yield k

    async def aclose(self) -> None:
        pass


def test_cache_backends_pass_identical_contract_suite(tmp_path: Path) -> None:
    now_ms = 1_000_000

    def clock() -> int:
        return now_ms

    fake_redis = FakeAsyncRedis(clock)
    backends: list[CacheBackend] = [
        MemoryCache(clock_ms=clock),
        SQLiteCache(tmp_path / "contract.db", clock_ms=clock),
        RedisCache(client=fake_redis, clock_ms=clock),
    ]

    async def _verify(backend: CacheBackend) -> None:
        nonlocal now_ms
        assert await backend.get("missing") is None
        entry = CacheEntry(
            cache_key="k1",
            tool_name="calc",
            tool_version="1",
            side_effect=SideEffect.READ,
            output={"val": 42},
            created_at_ms=now_ms,
            expires_at_ms=now_ms + 5_000,
        )
        await backend.set(entry)
        got = await backend.get("k1")
        assert got is not None
        assert got.output == {"val": 42}

        # Advance past TTL -> expired
        now_ms += 6_000
        assert await backend.get("k1") is None

        # Permanent entry + delete + clear
        perm = CacheEntry(
            cache_key="k2",
            tool_name="pure",
            tool_version="1",
            side_effect=SideEffect.PURE,
            output="ok",
            created_at_ms=now_ms,
            expires_at_ms=None,
        )
        await backend.set(perm)
        assert await backend.get("k2") is not None
        await backend.delete("k2")
        assert await backend.get("k2") is None
        await backend.set(perm)
        await backend.clear()
        assert await backend.get("k2") is None
        await backend.close()

    for backend in backends:
        now_ms = 1_000_000
        anyio.run(_verify, backend)

    assert fake_redis.last_px is None  # permanent entry omits PX


def test_sqlite_wal_and_checkpoint_store_and_url_factory(tmp_path: Path) -> None:
    db_path = tmp_path / "harness.db"
    cache = cache_from_url(f"sqlite:///{db_path}")
    assert isinstance(cache, SQLiteCache)

    cache.save_checkpoint(
        checkpoint_id="cp_1",
        run_id="r1",
        step_index=3,
        status="halted_needs_human",
        reason_code="LOOP_DETECTED",
        state_hash="abc",
        payload={"step": 3, "state": {"k": 1}},
    )
    loaded = cache.load_checkpoint("cp_1")
    assert loaded == {"step": 3, "state": {"k": 1}}
    anyio.run(cache.close)

    redis_cache = cache_from_url("redis://localhost:6379/0")
    assert isinstance(redis_cache, RedisCache)
    with pytest.raises(RuntimeError, match="agent-harness\\[redis\\]"):
        _load_redis_client("redis://localhost:6379/0")


def test_session_cache_policy_version_state_deps_and_taint(tmp_path: Path) -> None:
    db_path = tmp_path / "session.db"
    now_ms = 10_000

    def clock_ms() -> int:
        return now_ms

    cache = SQLiteCache(db_path, clock_ms=clock_ms)
    h = Harness(cache=cache)
    pure_runs = 0
    read_runs = 0
    write_runs = 0

    def record_currency(call: ToolCall, out: dict[str, Any], state: SessionState) -> None:
        state.update({"last_rate": out["rate"]})

    @h.tool(side_effect=SideEffect.PURE, version="1", depends_on_state=["currency"])
    def get_rate(pair: str) -> dict[str, Any]:
        nonlocal pure_runs
        pure_runs += 1
        return {"pair": pair, "rate": 1.25}

    @h.tool(
        side_effect=SideEffect.READ,
        ttl_seconds=10,
        state_updater=record_currency,
    )
    def fetch_external(item: str) -> dict[str, Any]:
        nonlocal read_runs
        read_runs += 1
        return {"rate": 2.0, "item": item}

    @h.tool(side_effect=SideEffect.WRITE)
    def mutate(val: int) -> int:
        nonlocal write_runs
        write_runs += 1
        return val

    # 1. Miss on first session, hit on second session even when unrelated state changes
    with h.session(initial_state={"currency": "USD", "noise": 1}) as s1:
        r1 = s1.execute_sync(ToolCall(call_id="c1", tool="get_rate", args={"pair": "EURUSD"}))
        assert isinstance(r1, Ok) and not r1.cached
    with h.session(initial_state={"currency": "USD", "noise": 999}) as s2:
        r2 = s2.execute_sync(ToolCall(call_id="c2", tool="get_rate", args={"pair": "EURUSD"}))
        assert isinstance(r2, Ok) and r2.cached
    assert pure_runs == 1

    # 2. Declared depends_on_state key change invalidates cache
    with h.session(initial_state={"currency": "GBP"}) as s3:
        r3 = s3.execute_sync(ToolCall(call_id="c3", tool="get_rate", args={"pair": "EURUSD"}))
        assert isinstance(r3, Ok) and not r3.cached
    assert pure_runs == 2

    # 3. Version bump invalidates cache
    h_v2 = Harness(cache=cache)

    @h_v2.tool(name="get_rate", side_effect=SideEffect.PURE, version="2", depends_on_state=["currency"])
    def get_rate_v2(pair: str) -> dict[str, Any]:
        nonlocal pure_runs
        pure_runs += 1
        return {"pair": pair, "rate": 1.3}

    with h_v2.session(initial_state={"currency": "GBP"}) as s4:
        r4 = s4.execute_sync(ToolCall(call_id="c4", tool="get_rate", args={"pair": "EURUSD"}))
        assert isinstance(r4, Ok) and not r4.cached and r4.value["rate"] == 1.3

    # 4. Untrusted READ caches with TTL AND still taints + runs state_updater on hit!
    with h.session() as s5:
        r5 = s5.execute_sync(ToolCall(call_id="c5", tool="fetch_external", args={"item": "a"}))
        assert isinstance(r5, Ok) and not r5.cached and s5.is_tainted
        assert s5.state.get("last_rate") == 2.0
    with h.session() as s6:
        r6 = s6.execute_sync(ToolCall(call_id="c6", tool="fetch_external", args={"item": "a"}))
        assert isinstance(r6, Ok) and r6.cached
        assert s6.is_tainted  # cache hit does not bypass taint!
        assert s6.state.get("last_rate") == 2.0
    assert read_runs == 1

    # TTL expires -> re-runs tool
    now_ms += 11_000
    with h.session() as s7:
        r7 = s7.execute_sync(ToolCall(call_id="c7", tool="fetch_external", args={"item": "a"}))
        assert isinstance(r7, Ok) and not r7.cached
    assert read_runs == 2

    # 5. WRITE tools are never cached, and budget/unauthorized calls never hit cache
    with h.session() as sw1:
        assert isinstance(sw1.execute_sync(ToolCall(call_id="w1", tool="mutate", args={"val": 1})), Ok)
    with h.session() as sw2:
        assert isinstance(sw2.execute_sync(ToolCall(call_id="w2", tool="mutate", args={"val": 1})), Ok)
    assert write_runs == 2

    with h.session(budgets=Budgets(max_tool_calls=0)) as sb:
        halt = sb.execute_sync(ToolCall(call_id="b1", tool="get_rate", args={"pair": "EURUSD"}))
        assert halt.reason is ReasonCode.BUDGET_TOOL_CALLS  # type: ignore[union-attr]

    with h.session(denied_tools=["get_rate"]) as sd:
        rej = sd.execute_sync(ToolCall(call_id="d1", tool="get_rate", args={"pair": "EURUSD"}))
        assert isinstance(rej, ContractViolation)
        assert rej.code is ReasonCode.TOOL_NOT_ALLOWED

    anyio.run(cache.close)


def test_sqlite_cache_sub_5ms_hits_across_high_and_low_repeat_workloads(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "bench.db")
    h = Harness(cache=cache)

    @h.tool(side_effect=SideEffect.PURE, allow_repeat=50)
    def pure_op(k: int) -> dict[str, int]:
        return {"k": k, "sq": k * k}

    async def _run_workload(keys: list[int]) -> tuple[float, list[float]]:
        hits = 0
        hit_latencies_ms: list[float] = []
        async with h.session(budgets=Budgets(max_steps=100, max_tool_calls=100)) as session:
            for idx, k in enumerate(keys):
                t0 = time.perf_counter()
                res = await session.execute(ToolCall(call_id=f"c{idx}", tool="pure_op", args={"k": k}))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                assert isinstance(res, Ok)
                if res.cached:
                    hits += 1
                    hit_latencies_ms.append(dt_ms)
        return hits / len(keys), hit_latencies_ms

    # High-repeat workload (25 calls across 3 unique keys -> 88% hit rate)
    high_keys = [i % 3 for i in range(25)]
    high_hit_rate, high_latencies = anyio.run(_run_workload, high_keys)

    # Low-repeat workload (25 calls across 23 unique keys -> 8% hit rate)
    low_keys = list(range(100, 123)) + [100, 101]
    low_hit_rate, low_latencies = anyio.run(_run_workload, low_keys)

    anyio.run(cache.close)

    assert high_hit_rate >= 0.80
    assert low_hit_rate <= 0.15
    all_hits = sorted(high_latencies + low_latencies)
    p95 = all_hits[max(0, int(0.95 * len(all_hits)) - 1)]
    assert p95 < 5.0, f"Expected SQLite cache hit p95 < 5ms, got {p95:.2f}ms"


def test_sqlite_pragmas_and_begin_immediate_writer_serialization(tmp_path: Path) -> None:
    """Verify production PRAGMAs and explicit `BEGIN IMMEDIATE` + mutex write serialization."""
    db_path = tmp_path / "wal_strict.db"
    cache = SQLiteCache(db_path)

    traced_sql: list[str] = []
    cache._conn.set_trace_callback(traced_sql.append)
    try:
        assert cache._conn.isolation_level is None
        assert cache._conn.execute("PRAGMA busy_timeout;").fetchone()[0] == 5000
        assert cache._conn.execute("PRAGMA cache_size;").fetchone()[0] == -64000
        assert str(cache._conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "wal"
        # SQLite synchronous=NORMAL corresponds to integer 1
        assert cache._conn.execute("PRAGMA synchronous;").fetchone()[0] == 1

        entry = CacheEntry(
            cache_key="imm_1",
            tool_name="calc",
            tool_version="1",
            side_effect=SideEffect.PURE,
            output={"v": 7},
            created_at_ms=1_000,
            expires_at_ms=None,
        )
        anyio.run(cache.set, entry)
        assert not cache._conn.in_transaction
        assert any(s.strip().upper() == "BEGIN IMMEDIATE" for s in traced_sql)

        traced_sql.clear()
        got = anyio.run(cache.get, "imm_1")
        assert got is not None and got.output == {"v": 7}
        assert not cache._conn.in_transaction
        assert any(s.strip().upper() == "BEGIN IMMEDIATE" for s in traced_sql)
    finally:
        cache._conn.set_trace_callback(None)
        anyio.run(cache.close)
