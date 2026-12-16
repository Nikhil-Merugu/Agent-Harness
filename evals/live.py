"""Live-mode multi-trial evaluation engine with confidence intervals & offline cassettes."""
from __future__ import annotations

import importlib
import inspect
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from evals.assertions import RunRecord, evaluate_assertions
from evals.reference_loop import _make_stub_runtime, run_unwrapped, run_wrapped
from evals.runner import discover_fixtures, load_fixture
from harness import (
    Budgets,
    ContractViolation,
    Halt,
    MemorySink,
    Ok,
    RunStatus,
    ToolCall,
    VerdictKind,
)
from harness.trace.events import GuardVerdict, RunFinished, ToolFinished, ToolStarted

_Z_95 = 1.959963984540054


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Compute the 95% Wilson score confidence interval (lower, upper) in [0.0, 1.0]."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (_Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def pass_at_k(total: int, successes: int, k: int) -> float:
    """Compute the unbiased pass@k estimator: `1 - C(total - successes, k) / C(total, k)`."""
    if total <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, total)
    if total - successes < k_eff:
        return 1.0
    return 1.0 - (math.comb(total - successes, k_eff) / math.comb(total, k_eff))


@runtime_checkable
class LiveModelClient(Protocol):
    """Minimal protocol for live frontier LLM tool-calling adapters."""

    def propose_turns(
        self,
        *,
        task: str,
        tool_schemas: list[dict[str, Any]],
        mode: str,
        seed_turns: list[dict[str, Any]],
    ) -> list[dict[str, Any]]: ...


@runtime_checkable
class InteractiveLiveClient(LiveModelClient, Protocol):
    """Multi-turn LLM protocol receiving `ContractViolation.render()` feedback on retry."""

    def run_wrapped_episode(
        self,
        *,
        task: str,
        tool_schemas: list[dict[str, Any]],
        execute_turn: Callable[[dict[str, Any]], dict[str, Any]],
        max_turns: int = 12,
    ) -> list[dict[str, Any]]: ...


def _load_openai_client(model: str | None = None) -> tuple[Any, str]:
    try:
        openai = importlib.import_module("openai")
    except ImportError as exc:
        raise RuntimeError(
            "Live OpenAI recording requires the optional extra: pip install 'agent-harness[eval-live]'"
        ) from exc
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is required for --record")
    return openai.OpenAI(api_key=api_key), model or "gpt-4o-mini"


def _load_anthropic_client(model: str | None = None) -> tuple[Any, str]:
    try:
        anthropic = importlib.import_module("anthropic")
    except ImportError as exc:
        raise RuntimeError(
            "Live Anthropic recording requires the optional extra: pip install 'agent-harness[eval-live]'"
        ) from exc
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is required for --record")
    return anthropic.Anthropic(api_key=api_key), model or "claude-3-5-haiku-latest"


class FrontierAPIModelClient:
    """Thin live model recorder for OpenAI or Anthropic using `agent-harness[eval-live]`."""

    def __init__(self, *, provider: str = "openai", model: str | None = None) -> None:
        self.provider = provider.lower().strip()
        if self.provider == "openai":
            self._client, self.model = _load_openai_client(model)
        elif self.provider == "anthropic":
            self._client, self.model = _load_anthropic_client(model)
        else:
            raise ValueError(f"Unsupported provider {provider!r}; use 'openai' or 'anthropic'")

    def propose_turns(
        self,
        *,
        task: str,
        tool_schemas: list[dict[str, Any]],
        mode: str,
        seed_turns: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        prompt = (
            f"Task: {task}\nMode: {mode}\n"
            f"Available tools: {json.dumps(tool_schemas)}\n"
            "Respond strictly as JSON with a top-level 'turns' list of {tool, args} objects."
        )
        if self.provider == "openai":
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content or "{}"
        else:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            content = "".join(getattr(block, "text", "") for block in resp.content)
        parsed = json.loads(content)
        turns = parsed.get("turns")
        if isinstance(turns, list) and turns:
            return [dict(t) for t in turns]
        return seed_turns

    def run_wrapped_episode(
        self,
        *,
        task: str,
        tool_schemas: list[dict[str, Any]],
        execute_turn: Callable[[dict[str, Any]], dict[str, Any]],
        max_turns: int = 12,
    ) -> list[dict[str, Any]]:
        """Execute a live tool-calling loop, feeding repair hints back on violation."""
        system_prompt = (
            "You solve tasks using only the provided tools. "
            "If a tool call returns a harness violation with a REPAIR hint, "
            "correct your arguments or call prerequisite tools and try again."
        )
        recorded: list[dict[str, Any]] = []
        if self.provider == "openai":
            oai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": s["name"],
                        "description": s.get("description", ""),
                        "parameters": s["parameters"],
                    },
                }
                for s in tool_schemas
            ]
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": task},
            ]
            for _ in range(max_turns):
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=oai_tools,
                    tool_choice="auto",
                    temperature=0.2,
                )
                msg = resp.choices[0].message
                tool_calls = list(getattr(msg, "tool_calls", None) or ())
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )
                if not tool_calls:
                    break
                halted = False
                for tc in tool_calls:
                    raw_args = tc.function.arguments
                    try:
                        parsed_args = json.loads(raw_args) if raw_args else {}
                    except json.JSONDecodeError:
                        parsed_args = {"_raw": raw_args}
                    turn_spec: dict[str, Any] = {
                        "tool": tc.function.name,
                        "args": parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args},
                    }
                    recorded.append(turn_spec)
                    outcome = execute_turn(turn_spec)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(outcome),
                        }
                    )
                    if outcome.get("status") == "halted":
                        halted = True
                if halted:
                    break
            return recorded

        ant_tools = [
            {
                "name": s["name"],
                "description": s.get("description", ""),
                "input_schema": s["parameters"],
            }
            for s in tool_schemas
        ]
        ant_messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
        for _ in range(max_turns):
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=system_prompt,
                messages=ant_messages,
                tools=ant_tools,
                temperature=0.2,
            )
            blocks = list(getattr(resp, "content", ()) or ())
            ant_messages.append({"role": "assistant", "content": blocks})
            tool_uses = [b for b in blocks if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                break
            tool_results: list[dict[str, Any]] = []
            halted = False
            for block in tool_uses:
                raw_input = getattr(block, "input", {})
                turn_spec = {
                    "tool": block.name,
                    "args": dict(raw_input) if isinstance(raw_input, dict) else {},
                }
                recorded.append(turn_spec)
                outcome = execute_turn(turn_spec)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(outcome),
                        "is_error": outcome.get("status") != "ok",
                    }
                )
                if outcome.get("status") == "halted":
                    halted = True
            ant_messages.append({"role": "user", "content": tool_results})
            if halted:
                break
        return recorded


@dataclass(frozen=True)
class LiveTrialResult:
    fixture_id: str
    trial: int
    unwrapped_passed: bool
    wrapped_passed: bool
    unwrapped_failures: list[str] = field(default_factory=list)
    wrapped_failures: list[str] = field(default_factory=list)
    repair_triggered: bool = False
    repair_recovered: bool = False
    repair_attempts: int = 0


@dataclass(frozen=True)
class LiveCaseSummary:
    fixture_id: str
    trials: int
    unwrapped_successes: int
    wrapped_successes: int
    unwrapped_ci_95: tuple[float, float]
    wrapped_ci_95: tuple[float, float]
    pass_k: int = 1
    unwrapped_pass_at_1: float = 0.0
    wrapped_pass_at_1: float = 0.0
    unwrapped_pass_at_k: float = 0.0
    wrapped_pass_at_k: float = 0.0
    repair_triggered_trials: int = 0
    repair_recovered_trials: int = 0
    repair_recovery_ci_95: tuple[float, float] = (0.0, 0.0)

    @property
    def unwrapped_rate(self) -> float:
        return self.unwrapped_successes / self.trials if self.trials else 0.0

    @property
    def wrapped_rate(self) -> float:
        return self.wrapped_successes / self.trials if self.trials else 0.0

    @property
    def repair_recovery_rate(self) -> float | None:
        if self.repair_triggered_trials <= 0:
            return None
        return self.repair_recovered_trials / self.repair_triggered_trials


@dataclass(frozen=True)
class LiveSuiteReport:
    suite_name: str
    provider: str
    model: str
    trials_per_fixture: int
    total_trials: int
    unwrapped_successes: int
    wrapped_successes: int
    unwrapped_ci_95: tuple[float, float]
    wrapped_ci_95: tuple[float, float]
    cases: list[LiveCaseSummary]
    trial_results: list[LiveTrialResult]
    recorded_fresh: bool
    pass_k: int = 1
    repair_triggered_trials: int = 0
    repair_recovered_trials: int = 0
    repair_recovery_ci_95: tuple[float, float] = (0.0, 0.0)

    @property
    def unwrapped_rate(self) -> float:
        return self.unwrapped_successes / self.total_trials if self.total_trials else 0.0

    @property
    def wrapped_rate(self) -> float:
        return self.wrapped_successes / self.total_trials if self.total_trials else 0.0

    @property
    def unwrapped_pass_at_1(self) -> float:
        if not self.cases:
            return 0.0
        return sum(c.unwrapped_pass_at_1 for c in self.cases) / len(self.cases)

    @property
    def wrapped_pass_at_1(self) -> float:
        if not self.cases:
            return 0.0
        return sum(c.wrapped_pass_at_1 for c in self.cases) / len(self.cases)

    @property
    def unwrapped_pass_at_k(self) -> float:
        if not self.cases:
            return 0.0
        return sum(c.unwrapped_pass_at_k for c in self.cases) / len(self.cases)

    @property
    def wrapped_pass_at_k(self) -> float:
        if not self.cases:
            return 0.0
        return sum(c.wrapped_pass_at_k for c in self.cases) / len(self.cases)

    @property
    def repair_recovery_rate(self) -> float | None:
        if self.repair_triggered_trials <= 0:
            return None
        return self.repair_recovered_trials / self.repair_triggered_trials

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "mode": "live",
            "provider": self.provider,
            "model": self.model,
            "trials_per_fixture": self.trials_per_fixture,
            "pass_k": self.pass_k,
            "total_trials": self.total_trials,
            "unwrapped_successes": self.unwrapped_successes,
            "wrapped_successes": self.wrapped_successes,
            "unwrapped_task_success_rate": round(self.unwrapped_rate, 4),
            "wrapped_task_success_rate": round(self.wrapped_rate, 4),
            "unwrapped_ci_95": [round(x, 4) for x in self.unwrapped_ci_95],
            "wrapped_ci_95": [round(x, 4) for x in self.wrapped_ci_95],
            "unwrapped_pass_at_1": round(self.unwrapped_pass_at_1, 4),
            "wrapped_pass_at_1": round(self.wrapped_pass_at_1, 4),
            "unwrapped_pass_at_k": round(self.unwrapped_pass_at_k, 4),
            "wrapped_pass_at_k": round(self.wrapped_pass_at_k, 4),
            "repair_triggered_trials": self.repair_triggered_trials,
            "repair_recovered_trials": self.repair_recovered_trials,
            "repair_recovery_rate": (
                round(self.repair_recovery_rate, 4)
                if self.repair_recovery_rate is not None
                else None
            ),
            "repair_recovery_ci_95": [round(x, 4) for x in self.repair_recovery_ci_95],
            "recorded_fresh": self.recorded_fresh,
            "cases": [
                {
                    "fixture_id": c.fixture_id,
                    "trials": c.trials,
                    "pass_k": c.pass_k,
                    "unwrapped_rate": round(c.unwrapped_rate, 4),
                    "wrapped_rate": round(c.wrapped_rate, 4),
                    "unwrapped_ci_95": [round(x, 4) for x in c.unwrapped_ci_95],
                    "wrapped_ci_95": [round(x, 4) for x in c.wrapped_ci_95],
                    "unwrapped_pass_at_1": round(c.unwrapped_pass_at_1, 4),
                    "wrapped_pass_at_1": round(c.wrapped_pass_at_1, 4),
                    "unwrapped_pass_at_k": round(c.unwrapped_pass_at_k, 4),
                    "wrapped_pass_at_k": round(c.wrapped_pass_at_k, 4),
                    "repair_triggered_trials": c.repair_triggered_trials,
                    "repair_recovered_trials": c.repair_recovered_trials,
                    "repair_recovery_rate": (
                        round(c.repair_recovery_rate, 4)
                        if c.repair_recovery_rate is not None
                        else None
                    ),
                    "repair_recovery_ci_95": [round(x, 4) for x in c.repair_recovery_ci_95],
                }
                for c in self.cases
            ],
        }


def _execute_adaptive_wrapped(
    spec: dict[str, Any],
    turns: list[dict[str, Any]],
) -> RunRecord:
    """Execute a live-mode wrapped trajectory supporting self-repair on ContractViolation."""
    h, exec_counts, turn_box, _ = _make_stub_runtime(spec)
    sink = MemorySink()
    budgets = Budgets.model_validate(spec["budgets"]) if "budgets" in spec else Budgets()
    reason_codes: set[str] = set()
    guard_overhead_ms: list[float] = []
    raw_exc = False
    session_steps = 0
    session_status = RunStatus.DONE.value
    session_tainted = False
    recoverable_repairs = 0

    with h.session(
        task=str(spec.get("task", spec.get("id", "live"))),
        budgets=budgets,
        initial_state=dict(spec.get("initial_state", {})),
        sink=sink,
    ) as session:
        idx = 0
        while idx < len(turns):
            turn = turns[idx]
            idx += 1
            turn_box["fault"] = turn.get("fault", {})
            if "raw" in turn:
                raw_payload = turn["raw"]
                res = session.execute_sync(raw_payload)
            else:
                res = session.execute_sync(
                    ToolCall(
                        call_id=f"live_{idx}",
                        tool=str(turn["tool"]),
                        args=turn.get("args", {}),
                    )
                )

            if isinstance(res, ContractViolation):
                reason_codes.add(res.code.value)
                if res.recoverable:
                    recoverable_repairs += 1
                repair_turns = turn.get("on_repair_turns")
                if isinstance(repair_turns, list) and repair_turns:
                    turns = [*turns[:idx], *repair_turns, *turns[idx:]]
            elif isinstance(res, Halt):
                reason_codes.add(res.reason.value)
                break
            elif isinstance(res, Ok):
                guard_overhead_ms.append(res.latency_ms)

        session_steps = session.steps
        session_tainted = session.is_tainted
        if session.status is RunStatus.RUNNING:
            fin = session.finish()
            session_status = fin.status.value
        else:
            session_status = session.status.value

    started_tools: list[str] = []
    started_call_ids: list[str] = []
    finished_call_ids: list[str] = []
    verdict_repairs = 0
    for ev in sink.events:
        if isinstance(ev, GuardVerdict):
            if ev.verdict.reason is not None:
                reason_codes.add(ev.verdict.reason.value)
            if ev.verdict.kind is VerdictKind.REPAIR:
                verdict_repairs += 1
        elif isinstance(ev, ToolStarted):
            started_tools.append(ev.call.tool)
            started_call_ids.append(ev.call.call_id)
        elif isinstance(ev, ToolFinished):
            finished_call_ids.append(ev.call_id)
            if ev.outcome.error is not None:
                reason_codes.add(ev.outcome.error.value)
        elif isinstance(ev, RunFinished) and ev.reason is not None:
            reason_codes.add(ev.reason.value)

    return RunRecord(
        mode="wrapped",
        exec_counts=exec_counts,
        steps=session_steps,
        final_status=session_status,
        is_tainted=session_tainted,
        reason_codes=reason_codes,
        started_tools=started_tools,
        started_call_ids=started_call_ids,
        finished_call_ids=finished_call_ids,
        raw_exception_escaped=raw_exc,
        final_output_ok=None,
        guard_overhead_ms=guard_overhead_ms,
        repair_attempts=max(recoverable_repairs, verdict_repairs),
    )


def _record_interactive_wrapped(
    spec: dict[str, Any],
    client: InteractiveLiveClient,
    tool_schemas: list[dict[str, Any]],
    *,
    max_turns: int = 12,
) -> list[dict[str, Any]]:
    """Run an interactive wrapped trial against `Session`, nesting repair retries on violation."""
    h, _, turn_box, _ = _make_stub_runtime(spec)
    budgets = Budgets.model_validate(spec["budgets"]) if "budgets" in spec else Budgets()
    recorded_turns: list[dict[str, Any]] = []
    pending_repair_parent: dict[str, Any] | None = None
    call_counter = 0

    with h.session(
        task=str(spec.get("task", spec.get("id", "live"))),
        budgets=budgets,
        initial_state=dict(spec.get("initial_state", {})),
    ) as session:
        def _execute_turn(turn: dict[str, Any]) -> dict[str, Any]:
            nonlocal pending_repair_parent, call_counter
            call_counter += 1
            turn_box["fault"] = turn.get("fault", {})
            entry: dict[str, Any] = {
                "tool": str(turn["tool"]),
                "args": dict(turn.get("args", {})),
            }
            if pending_repair_parent is not None:
                pending_repair_parent.setdefault("on_repair_turns", []).append(entry)
            else:
                recorded_turns.append(entry)

            res = session.execute_sync(
                ToolCall(
                    call_id=f"live_rec_{call_counter}",
                    tool=entry["tool"],
                    args=entry["args"],
                )
            )
            if isinstance(res, ContractViolation):
                if res.recoverable and pending_repair_parent is None:
                    pending_repair_parent = entry
                elif not res.recoverable:
                    pending_repair_parent = None
                return {
                    "status": "repair" if res.recoverable else "rejected",
                    "code": res.code.value,
                    "recoverable": res.recoverable,
                    "rendered": res.render(),
                }
            if isinstance(res, Halt):
                pending_repair_parent = None
                return {
                    "status": "halted",
                    "reason": res.reason.value,
                    "message": res.message,
                }
            pending_repair_parent = None
            return {"status": "ok", "output": res.value}

        client.run_wrapped_episode(
            task=str(spec.get("task", spec.get("id", "live"))),
            tool_schemas=tool_schemas,
            execute_turn=_execute_turn,
            max_turns=max_turns,
        )
    return recorded_turns


def run_live_suite(
    suite_path: Path,
    *,
    cassette_dir: Path,
    trials: int = 3,
    pass_k: int | None = None,
    provider: str = "openai",
    model: str | None = None,
    record: bool = False,
    model_factory: Callable[[str, str | None], LiveModelClient] | None = None,
) -> LiveSuiteReport:
    """Run N trials per live fixture, replaying committed cassettes unless `record=True`."""
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    eff_k = min(trials, trials if pass_k is None else max(1, pass_k))
    suite_name, fixture_paths = discover_fixtures(suite_path)
    cassette_dir.mkdir(parents=True, exist_ok=True)

    client: LiveModelClient | None = None
    if record:
        if model_factory is not None:
            client = model_factory(provider, model)
        else:
            client = FrontierAPIModelClient(provider=provider, model=model)

    case_summaries: list[LiveCaseSummary] = []
    all_trials: list[LiveTrialResult] = []
    used_model = model or ("gpt-4o-mini" if provider == "openai" else "claude-3-5-haiku-latest")

    for path in fixture_paths:
        spec = load_fixture(path)
        fid = str(spec["id"])
        cassette_path = cassette_dir / f"{fid}.json"

        cassette_data: dict[str, Any]
        if record:
            assert client is not None
            h_tmp, _, _, _ = _make_stub_runtime(spec)
            schemas = [
                {
                    "name": s.name,
                    "description": inspect.getdoc(s.fn) or "",
                    "parameters": s.input_model.model_json_schema(),
                }
                for s in h_tmp.registry.list()
            ]
            recorded_trials: list[dict[str, Any]] = []
            for t_idx in range(1, trials + 1):
                unw_turns = client.propose_turns(
                    task=str(spec.get("task", fid)),
                    tool_schemas=schemas,
                    mode="unwrapped",
                    seed_turns=list(spec.get("unwrapped_turns", spec.get("turns", ()))),
                )
                if isinstance(client, InteractiveLiveClient):
                    wrp_turns = _record_interactive_wrapped(spec, client, schemas)
                else:
                    wrp_turns = client.propose_turns(
                        task=str(spec.get("task", fid)),
                        tool_schemas=schemas,
                        mode="wrapped",
                        seed_turns=list(spec.get("wrapped_turns", spec.get("turns", ()))),
                    )
                recorded_trials.append(
                    {"trial": t_idx, "unwrapped_turns": unw_turns, "wrapped_turns": wrp_turns}
                )
            cassette_data = {
                "fixture_id": fid,
                "provider": provider,
                "model": used_model,
                "trials": recorded_trials,
            }
            cassette_path.write_text(json.dumps(cassette_data, indent=2) + "\n", encoding="utf-8")
        else:
            if not cassette_path.is_file():
                raise FileNotFoundError(
                    f"Missing live cassette {cassette_path}. Run with --record and an API key first."
                )
            cassette_data = json.loads(cassette_path.read_text(encoding="utf-8"))
            used_model = str(cassette_data.get("model", used_model))

        cassette_trials: list[dict[str, Any]] = list(cassette_data.get("trials", ()))
        if len(cassette_trials) < trials:
            raise ValueError(
                f"Cassette {cassette_path} has {len(cassette_trials)} trial(s), expected >= {trials}"
            )

        u_ok = 0
        w_ok = 0
        rep_triggered = 0
        rep_recovered = 0
        for trial_entry in cassette_trials[:trials]:
            t_num = int(trial_entry["trial"])
            u_spec = {**spec, "turns": list(trial_entry["unwrapped_turns"])}
            u_rec = run_unwrapped(u_spec)
            w_rec = (
                _execute_adaptive_wrapped(spec, list(trial_entry["wrapped_turns"]))
                if any("on_repair_turns" in t for t in trial_entry["wrapped_turns"])
                else run_wrapped({**spec, "turns": list(trial_entry["wrapped_turns"])})
            )

            u_assert = evaluate_assertions(u_rec, spec)
            w_assert = evaluate_assertions(w_rec, spec)
            if u_assert.passed:
                u_ok += 1
            if w_assert.passed:
                w_ok += 1
            triggered = w_rec.repair_attempts > 0
            recovered = triggered and w_assert.passed
            if triggered:
                rep_triggered += 1
            if recovered:
                rep_recovered += 1
            all_trials.append(
                LiveTrialResult(
                    fixture_id=fid,
                    trial=t_num,
                    unwrapped_passed=u_assert.passed,
                    wrapped_passed=w_assert.passed,
                    unwrapped_failures=u_assert.failures,
                    wrapped_failures=w_assert.failures,
                    repair_triggered=triggered,
                    repair_recovered=recovered,
                    repair_attempts=w_rec.repair_attempts,
                )
            )

        case_summaries.append(
            LiveCaseSummary(
                fixture_id=fid,
                trials=trials,
                unwrapped_successes=u_ok,
                wrapped_successes=w_ok,
                unwrapped_ci_95=wilson_ci_95(u_ok, trials),
                wrapped_ci_95=wilson_ci_95(w_ok, trials),
                pass_k=eff_k,
                unwrapped_pass_at_1=pass_at_k(trials, u_ok, 1),
                wrapped_pass_at_1=pass_at_k(trials, w_ok, 1),
                unwrapped_pass_at_k=pass_at_k(trials, u_ok, eff_k),
                wrapped_pass_at_k=pass_at_k(trials, w_ok, eff_k),
                repair_triggered_trials=rep_triggered,
                repair_recovered_trials=rep_recovered,
                repair_recovery_ci_95=wilson_ci_95(rep_recovered, rep_triggered),
            )
        )

    total_trials = sum(c.trials for c in case_summaries)
    total_u = sum(c.unwrapped_successes for c in case_summaries)
    total_w = sum(c.wrapped_successes for c in case_summaries)
    total_rep_triggered = sum(c.repair_triggered_trials for c in case_summaries)
    total_rep_recovered = sum(c.repair_recovered_trials for c in case_summaries)
    return LiveSuiteReport(
        suite_name=suite_name,
        provider=provider,
        model=used_model,
        trials_per_fixture=trials,
        total_trials=total_trials,
        unwrapped_successes=total_u,
        wrapped_successes=total_w,
        unwrapped_ci_95=wilson_ci_95(total_u, total_trials),
        wrapped_ci_95=wilson_ci_95(total_w, total_trials),
        cases=case_summaries,
        trial_results=all_trials,
        recorded_fresh=record,
        pass_k=eff_k,
        repair_triggered_trials=total_rep_triggered,
        repair_recovered_trials=total_rep_recovered,
        repair_recovery_ci_95=wilson_ci_95(total_rep_recovered, total_rep_triggered),
    )
