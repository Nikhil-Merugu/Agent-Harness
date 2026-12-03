"""Benchmark metrics and latency statistics for eval runs."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CaseResult:
    fixture_id: str
    category: str
    unwrapped_passed: bool
    wrapped_passed: bool
    unwrapped_failures: list[str] = field(default_factory=list)
    wrapped_failures: list[str] = field(default_factory=list)
    guard_overhead_ms: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class CategorySummary:
    category: str
    total: int
    unwrapped_passed: int
    wrapped_passed: int

    @property
    def unwrapped_rate(self) -> float:
        return self.unwrapped_passed / self.total if self.total else 0.0

    @property
    def wrapped_rate(self) -> float:
        return self.wrapped_passed / self.total if self.total else 0.0


@dataclass(frozen=True)
class SuiteReport:
    suite_name: str
    total_cases: int
    unwrapped_passed: int
    wrapped_passed: int
    p50_guard_overhead_ms: float
    p95_guard_overhead_ms: float
    categories: list[CategorySummary]
    cases: list[CaseResult]

    @property
    def unwrapped_rate(self) -> float:
        return self.unwrapped_passed / self.total_cases if self.total_cases else 0.0

    @property
    def wrapped_rate(self) -> float:
        return self.wrapped_passed / self.total_cases if self.total_cases else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "total_cases": self.total_cases,
            "unwrapped_passed": self.unwrapped_passed,
            "wrapped_passed": self.wrapped_passed,
            "unwrapped_rate": round(self.unwrapped_rate, 4),
            "wrapped_rate": round(self.wrapped_rate, 4),
            "p50_guard_overhead_ms": round(self.p50_guard_overhead_ms, 3),
            "p95_guard_overhead_ms": round(self.p95_guard_overhead_ms, 3),
            "categories": [
                {
                    "category": c.category,
                    "total": c.total,
                    "unwrapped_passed": c.unwrapped_passed,
                    "wrapped_passed": c.wrapped_passed,
                    "unwrapped_rate": round(c.unwrapped_rate, 4),
                    "wrapped_rate": round(c.wrapped_rate, 4),
                }
                for c in self.categories
            ],
            "failures": [
                {"id": c.fixture_id, "category": c.category, "errors": c.wrapped_failures}
                for c in self.cases
                if not c.wrapped_passed
            ],
        }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def compute_report(suite_name: str, cases: list[CaseResult]) -> SuiteReport:
    by_cat: dict[str, list[CaseResult]] = {}
    all_overheads: list[float] = []
    for case in cases:
        by_cat.setdefault(case.category, []).append(case)
        all_overheads.extend(case.guard_overhead_ms)

    categories = [
        CategorySummary(
            category=cat,
            total=len(items),
            unwrapped_passed=sum(1 for i in items if i.unwrapped_passed),
            wrapped_passed=sum(1 for i in items if i.wrapped_passed),
        )
        for cat, items in sorted(by_cat.items())
    ]

    return SuiteReport(
        suite_name=suite_name,
        total_cases=len(cases),
        unwrapped_passed=sum(1 for c in cases if c.unwrapped_passed),
        wrapped_passed=sum(1 for c in cases if c.wrapped_passed),
        p50_guard_overhead_ms=percentile(all_overheads, 50.0),
        p95_guard_overhead_ms=percentile(all_overheads, 95.0),
        categories=categories,
        cases=cases,
    )
