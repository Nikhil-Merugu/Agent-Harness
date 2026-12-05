"""Dual-workload SQLite cache benchmark (high-repeat vs. low-repeat)."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
from rich.console import Console
from rich.table import Table

from evals.metrics import percentile
from harness import Budgets, Harness, MemorySink, Ok, SideEffect, SQLiteCache, ToolCall


@dataclass(frozen=True)
class CacheWorkloadStats:
    workload: str
    total_calls: int
    unique_keys: int
    hits: int
    misses: int
    hit_rate: float
    hit_p50_ms: float
    hit_p95_ms: float
    uncached_avg_ms: float
    cached_session_avg_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload": self.workload,
            "total_calls": self.total_calls,
            "unique_keys": self.unique_keys,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
            "hit_p50_ms": round(self.hit_p50_ms, 3),
            "hit_p95_ms": round(self.hit_p95_ms, 3),
            "uncached_avg_ms": round(self.uncached_avg_ms, 3),
            "cached_session_avg_ms": round(self.cached_session_avg_ms, 3),
        }


def _run_workload(
    *,
    name: str,
    keys: list[int],
    db_path: Path,
    simulated_tool_ms: float = 2.0,
) -> CacheWorkloadStats:
    cache = SQLiteCache(db_path)
    h = Harness(budgets=Budgets(max_steps=500, max_tool_calls=500), cache=cache)
    tool_runs = 0

    @h.tool(side_effect=SideEffect.PURE, allow_repeat=len(keys))
    def compute_quote(item_id: int) -> dict[str, Any]:
        nonlocal tool_runs
        tool_runs += 1
        time.sleep(simulated_tool_ms / 1000.0)
        return {"item_id": item_id, "quote": item_id * 17}

    hit_latencies: list[float] = []
    miss_latencies: list[float] = []
    hits = 0
    misses = 0

    t_start = time.perf_counter()
    with h.session(task=f"cache_bench_{name}", sink=MemorySink()) as session:
        for idx, k in enumerate(keys):
            t0 = time.perf_counter()
            res = session.execute_sync(
                ToolCall(call_id=f"c_{idx}", tool="compute_quote", args={"item_id": k})
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert isinstance(res, Ok)
            if res.cached:
                hits += 1
                hit_latencies.append(res.latency_ms)
            else:
                misses += 1
                miss_latencies.append(elapsed_ms)
    total_wall_ms = (time.perf_counter() - t_start) * 1000.0
    anyio.run(cache.close)

    # Measure uncached baseline across a representative slice of misses
    uncached_avg = sum(miss_latencies) / len(miss_latencies) if miss_latencies else simulated_tool_ms
    return CacheWorkloadStats(
        workload=name,
        total_calls=len(keys),
        unique_keys=len(set(keys)),
        hits=hits,
        misses=misses,
        hit_rate=(hits / len(keys)) if keys else 0.0,
        hit_p50_ms=percentile(hit_latencies, 50.0),
        hit_p95_ms=percentile(hit_latencies, 95.0),
        uncached_avg_ms=uncached_avg,
        cached_session_avg_ms=total_wall_ms / len(keys) if keys else 0.0,
    )


def run_cache_benchmark(*, calls: int = 200) -> list[CacheWorkloadStats]:
    """Run high-repeat and low-repeat SQLite cache workloads with 2ms downstream simulation."""
    if calls < 20:
        raise ValueError(f"calls must be >= 20, got {calls}")
    high_keys = [i % 20 for i in range(calls)]
    unique_low = int(calls * 0.85)
    low_keys = [i if i < unique_low else i - unique_low for i in range(calls)]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        high = _run_workload(
            name="high_repeat",
            keys=high_keys,
            db_path=tmp_dir / "high.db",
        )
        low = _run_workload(
            name="low_repeat",
            keys=low_keys,
            db_path=tmp_dir / "low.db",
        )
    return [high, low]


def render_cache_benchmark(stats: list[CacheWorkloadStats], console: Console | None = None) -> None:
    out = console or Console()
    table = Table(title="agent-harness SQLite Cache Benchmark (2.0ms simulated tool)")
    table.add_column("Workload", style="cyan")
    table.add_column("Calls", justify="right")
    table.add_column("Hit Rate", justify="right", style="bold green")
    table.add_column("Hit p50 (ms)", justify="right")
    table.add_column("Hit p95 (ms)", justify="right")
    table.add_column("Uncached Avg (ms)", justify="right")
    table.add_column("Session Avg (ms)", justify="right")

    for row in stats:
        table.add_row(
            row.workload,
            str(row.total_calls),
            f"{row.hit_rate * 100:.1f}%",
            f"{row.hit_p50_ms:.2f}",
            f"{row.hit_p95_ms:.2f}",
            f"{row.uncached_avg_ms:.2f}",
            f"{row.cached_session_avg_ms:.2f}",
        )
    out.print(table)


def main() -> None:
    stats = run_cache_benchmark()
    if "--json" in sys.argv:
        print(json.dumps([s.to_dict() for s in stats], indent=2))
    else:
        render_cache_benchmark(stats)


if __name__ == "__main__":
    main()
