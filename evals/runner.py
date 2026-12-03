"""Suite loader and runner executing fixtures unwrapped vs. wrapped."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from evals.assertions import evaluate_assertions
from evals.metrics import CaseResult, SuiteReport, compute_report
from evals.reference_loop import run_unwrapped, run_wrapped


def load_fixture(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
    else:
        data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise TypeError(f"Fixture {path} must parse to a mapping")
    return data


def discover_fixtures(suite_or_dir: Path) -> tuple[str, list[Path]]:
    if suite_or_dir.is_dir():
        dir_paths = sorted(
            p
            for p in suite_or_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in (".yaml", ".yml")
        )
        return suite_or_dir.name, dir_paths

    suite_data = load_fixture(suite_or_dir)
    suite_name = str(suite_data.get("name", suite_or_dir.stem))
    base_dir = suite_or_dir.parent
    paths: list[Path] = []
    for entry in suite_data.get("include", ()):
        target = base_dir / str(entry)
        if target.is_dir():
            paths.extend(
                sorted(
                    p
                    for p in target.rglob("*")
                    if p.is_file() and p.suffix.lower() in (".yaml", ".yml")
                )
            )
        elif target.is_file():
            paths.append(target)
        else:
            paths.extend(sorted(base_dir.glob(str(entry))))

    # Deduplicate preserving discovery order
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return suite_name, unique


def run_suite(suite_path: Path) -> SuiteReport:
    suite_name, fixture_paths = discover_fixtures(suite_path)
    results: list[CaseResult] = []
    for path in fixture_paths:
        spec = load_fixture(path)
        unwrapped_rec = run_unwrapped(spec)
        wrapped_rec = run_wrapped(spec)

        unwrapped_res = evaluate_assertions(unwrapped_rec, spec)
        wrapped_res = evaluate_assertions(wrapped_rec, spec)

        results.append(
            CaseResult(
                fixture_id=str(spec["id"]),
                category=str(spec.get("category", path.parent.name)),
                unwrapped_passed=unwrapped_res.passed,
                wrapped_passed=wrapped_res.passed,
                unwrapped_failures=unwrapped_res.failures,
                wrapped_failures=wrapped_res.failures,
                guard_overhead_ms=wrapped_rec.guard_overhead_ms,
            )
        )

    return compute_report(suite_name, results)
