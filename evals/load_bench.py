"""Production load benchmarks: concurrent sessions, SQLite write contention, & Mem0 search scale."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
from rich.console import Console
from rich.table import Table

from evals.metrics import percentile
from harness import (
    Budgets,
    CacheEntry,
    Harness,
    LocalMem0Adapter,
    MemoryType,
    Ok,
    SideEffect,
    SQLiteCache,
    ToolCall,
    read_trace,
)
from harness.trace.writer import MemorySink


@dataclass(frozen=True)
class LoadScenarioStats:
    scenario: str
    total_ops: int
    concurrency: int
    errors: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_ops_s: float
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "total_ops": self.total_ops,
            "concurrency": self.concurrency,
            "errors": self.errors,
            "p50_ms": round(self.p50_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "p99_ms": round(self.p99_ms, 3),
            "throughput_ops_s": round(self.throughput_ops_s, 2),
            "detail": dict(self.detail),
        }


def _embed_text(text: str, dims: int = 64) -> list[float]:
    """Deterministic unit-norm pseudo-embedding for repeatable Mem0 vector scaling tests."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i % len(digest)] + i * 13) % 256) / 255.0 - 0.5 for i in range(dims)]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


class _ScaledVectorMemoryStore:
    """In-memory cosine-similarity Mem0 vector store for deterministic scale latency benchmarks."""

    def __init__(self, corpus_size: int, *, dims: int = 64) -> None:
        self.dims = dims
        self.vectors: list[tuple[str, str, str, list[float]]] = []
        types = (
            MemoryType.USER_PREFERENCE.value,
            MemoryType.DOMAIN_FACT.value,
            MemoryType.FAILURE_LESSON.value,
        )
        for idx in range(corpus_size):
            mtype = types[idx % len(types)]
            text = f"domain knowledge record {idx} topic_{idx % 50} shard_{idx % 12}"
            self.vectors.append((f"mem_{idx}", mtype, text, _embed_text(text, dims)))

    def close(self) -> None:
        return None

    def add(
        self,
        messages: str | list[dict[str, Any]],
        *,
        user_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {"id": f"mem_{len(self.vectors)}", "user_id": user_id, "metadata": metadata or {}}

    def search(
        self,
        query: str,
        *,
        user_id: str,
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        q_vec = _embed_text(query, self.dims)
        filter_type = (filters or {}).get("memory_type")
        scored: list[tuple[float, str, str, str]] = []
        for mid, mtype, text, vec in self.vectors:
            if filter_type is not None and mtype != filter_type:
                continue
            sim = sum(a * b for a, b in zip(q_vec, vec, strict=True))
            scored.append((sim, mid, mtype, text))
        scored.sort(key=lambda item: item[0], reverse=True)
        return {
            "results": [
                {
                    "id": mid,
                    "memory": text,
                    "score": round(score, 4),
                    "metadata": {"memory_type": mtype, "user_id": user_id},
                }
                for score, mid, mtype, text in scored[:limit]
            ]
        }


def run_concurrent_sessions_stress(
    *,
    sessions: int = 24,
    calls_per_session: int = 8,
) -> LoadScenarioStats:
    """Stress test N concurrent async Harness sessions sharing SQLiteCache + AsyncJsonlSink."""
    if sessions < 1 or calls_per_session < 2:
        raise ValueError("sessions must be >= 1 and calls_per_session >= 2")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        trace_dir = tmp_dir / "traces"
        cache = SQLiteCache(tmp_dir / "stress_sessions.db")
        h = Harness(
            budgets=Budgets(max_steps=calls_per_session + 5, max_tool_calls=calls_per_session + 5),
            trace_dir=trace_dir,
            cache=cache,
        )

        @h.tool(side_effect=SideEffect.READ, untrusted=False, allow_repeat=calls_per_session)
        def fetch_item(sku: str) -> dict[str, Any]:
            return {"sku": sku, "price": 25.0}

        @h.tool(
            side_effect=SideEffect.WRITE,
            requires=["fetch_item"],
            allow_repeat=calls_per_session,
        )
        def record_allocation(sku: str, qty: int) -> dict[str, Any]:
            return {"sku": sku, "qty": qty, "ok": True}

        latencies: list[float] = []
        errors: list[str] = []
        completed_runs = 0

        async def _worker(idx: int) -> None:
            nonlocal completed_runs
            run_id = f"stress_run_{idx}"
            try:
                async with h.session(task=f"concurrent_{idx}", run_id=run_id, async_trace=True) as s:
                    for step in range(calls_per_session):
                        t0 = time.perf_counter()
                        if step % 2 == 0:
                            res = await s.execute(
                                ToolCall(
                                    call_id=f"c_{idx}_{step}",
                                    tool="fetch_item",
                                    args={"sku": f"sku_{step % 4}"},
                                )
                            )
                        else:
                            res = await s.execute(
                                ToolCall(
                                    call_id=f"c_{idx}_{step}",
                                    tool="record_allocation",
                                    args={"sku": f"sku_{step % 4}", "qty": step + 1},
                                )
                            )
                        latencies.append((time.perf_counter() - t0) * 1000.0)
                        if not isinstance(res, Ok):
                            errors.append(f"{run_id}:{step}:{res}")
                completed_runs += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{run_id}:exc:{exc}")

        t_start = time.perf_counter()

        async def _run_all() -> None:
            try:
                async with anyio.create_task_group() as tg:
                    for i in range(sessions):
                        tg.start_soon(_worker, i)
            finally:
                await cache.close()

        anyio.run(_run_all)
        wall_s = max(1e-6, time.perf_counter() - t_start)

        # Spot-check trace monotonicity across completed concurrent runs
        verified_traces = 0
        for i in range(sessions):
            p = trace_dir / f"stress_run_{i}.jsonl"
            if p.is_file():
                evs = read_trace(p, run_id=f"stress_run_{i}")
                if [e.seq for e in evs] == list(range(len(evs))):
                    verified_traces += 1

    total_ops = sessions * calls_per_session
    return LoadScenarioStats(
        scenario="concurrent_sessions",
        total_ops=total_ops,
        concurrency=sessions,
        errors=len(errors),
        p50_ms=percentile(latencies, 50.0),
        p95_ms=percentile(latencies, 95.0),
        p99_ms=percentile(latencies, 99.0),
        throughput_ops_s=total_ops / wall_s,
        detail={
            "sessions_completed": completed_runs,
            "verified_traces": verified_traces,
            "calls_per_session": calls_per_session,
        },
    )


def run_cache_write_contention(
    *,
    workers: int = 16,
    ops_per_worker: int = 30,
) -> LoadScenarioStats:
    """Measure SQLiteCache WAL `BEGIN IMMEDIATE` write + read contention across concurrent tasks."""
    if workers < 1 or ops_per_worker < 1:
        raise ValueError("workers and ops_per_worker must be >= 1")

    with tempfile.TemporaryDirectory() as tmp:
        cache = SQLiteCache(Path(tmp) / "contention.db")
        latencies: list[float] = []
        errors: list[str] = []
        writes_completed = 0
        reads_completed = 0

        async def _worker(wid: int) -> None:
            nonlocal writes_completed, reads_completed
            for op in range(ops_per_worker):
                key = f"k_{wid}_{op}"
                try:
                    t0 = time.perf_counter()
                    await cache.set(
                        CacheEntry(
                            cache_key=key,
                            tool_name="contention_tool",
                            tool_version="1",
                            side_effect=SideEffect.READ,
                            output={"worker": wid, "op": op},
                            created_at_ms=int(time.time() * 1000),
                            expires_at_ms=None,
                        )
                    )
                    writes_completed += 1
                    got = await cache.get(key)
                    reads_completed += 1
                    if got is None or got.output.get("op") != op:
                        errors.append(f"mismatch:{key}")
                    if op % 5 == 0:
                        cache.save_checkpoint(
                            checkpoint_id=f"cp_{wid}_{op}",
                            run_id=f"run_{wid}",
                            step_index=op,
                            status="done",
                            reason_code="DONE",
                            state_hash=f"h_{wid}_{op}",
                            payload={"worker": wid, "op": op},
                        )
                    latencies.append((time.perf_counter() - t0) * 1000.0)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{key}:{exc}")

        t_start = time.perf_counter()

        async def _run_all() -> None:
            try:
                async with anyio.create_task_group() as tg:
                    for w in range(workers):
                        tg.start_soon(_worker, w)
            finally:
                await cache.close()

        anyio.run(_run_all)
        wall_s = max(1e-6, time.perf_counter() - t_start)

    total_ops = writes_completed + reads_completed
    return LoadScenarioStats(
        scenario="cache_write_contention",
        total_ops=total_ops,
        concurrency=workers,
        errors=len(errors),
        p50_ms=percentile(latencies, 50.0),
        p95_ms=percentile(latencies, 95.0),
        p99_ms=percentile(latencies, 99.0),
        throughput_ops_s=total_ops / wall_s,
        detail={
            "writes_completed": writes_completed,
            "reads_completed": reads_completed,
        },
    )


def run_mem0_search_scale(
    *,
    corpus_size: int = 2500,
    queries: int = 50,
    dims: int = 64,
) -> LoadScenarioStats:
    """Measure `LocalMem0Adapter.search()` cosine vector lookup latency over N stored memories."""
    if corpus_size < 10 or queries < 1:
        raise ValueError("corpus_size must be >= 10 and queries >= 1")

    store = _ScaledVectorMemoryStore(corpus_size=corpus_size, dims=dims)
    adapter = LocalMem0Adapter(memory=store)
    h = Harness(budgets=Budgets(max_steps=20, max_tool_calls=20))
    latencies: list[float] = []
    errors: list[str] = []
    total_hits = 0

    with h.session(task="mem0_scale_bench", sink=MemorySink()) as session:
        for i in range(queries):
            try:
                t0 = time.perf_counter()
                hits = adapter.search(
                    f"domain knowledge record {i * 17} topic_{i % 50}",
                    session=session,
                    limit=5,
                )
                latencies.append((time.perf_counter() - t0) * 1000.0)
                total_hits += len(hits)
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

    total_s = max(1e-6, sum(latencies) / 1000.0)
    return LoadScenarioStats(
        scenario="mem0_search_scale",
        total_ops=queries,
        concurrency=1,
        errors=len(errors),
        p50_ms=percentile(latencies, 50.0),
        p95_ms=percentile(latencies, 95.0),
        p99_ms=percentile(latencies, 99.0),
        throughput_ops_s=queries / total_s,
        detail={
            "corpus_size": corpus_size,
            "dims": dims,
            "results_returned": total_hits,
        },
    )


def run_load_benchmark(
    *,
    sessions: int = 24,
    calls_per_session: int = 8,
    cache_workers: int = 16,
    cache_ops_per_worker: int = 30,
    mem0_corpus: int = 2500,
    mem0_queries: int = 50,
) -> list[LoadScenarioStats]:
    """Run all three production load scenarios."""
    return [
        run_concurrent_sessions_stress(
            sessions=sessions,
            calls_per_session=calls_per_session,
        ),
        run_cache_write_contention(
            workers=cache_workers,
            ops_per_worker=cache_ops_per_worker,
        ),
        run_mem0_search_scale(
            corpus_size=mem0_corpus,
            queries=mem0_queries,
        ),
    ]


def render_load_benchmark(stats: list[LoadScenarioStats], console: Console | None = None) -> None:
    out = console or Console()
    table = Table(title="agent-harness Production Load Benchmark")
    table.add_column("Scenario", style="cyan")
    table.add_column("Concurrency", justify="right")
    table.add_column("Ops", justify="right")
    table.add_column("Errors", justify="right", style="bold green")
    table.add_column("p50 (ms)", justify="right")
    table.add_column("p95 (ms)", justify="right")
    table.add_column("p99 (ms)", justify="right")
    table.add_column("Throughput (ops/s)", justify="right")

    for row in stats:
        table.add_row(
            row.scenario,
            str(row.concurrency),
            str(row.total_ops),
            str(row.errors),
            f"{row.p50_ms:.2f}",
            f"{row.p95_ms:.2f}",
            f"{row.p99_ms:.2f}",
            f"{row.throughput_ops_s:.1f}",
        )
    out.print(table)


def main() -> None:
    stats = run_load_benchmark()
    if "--json" in sys.argv:
        print(json.dumps([s.to_dict() for s in stats], indent=2))
    else:
        render_load_benchmark(stats)


if __name__ == "__main__":
    main()
