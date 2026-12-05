"""Layer 1 tests: Pre-flight/Post-flight contract state isolation, exception safety, and trace pairing."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio
from pydantic import BaseModel, ConfigDict

from harness import (
    Budgets,
    ContractViolation,
    Harness,
    Ok,
    ReasonCode,
    SideEffect,
    ToolCall,
    read_trace,
)
from harness.trace.events import ToolFinished, ToolStarted


class _StrictOut(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    required_key: str


def test_preflight_state_isolation_exceptions_requires_and_postflight_trace(tmp_path: Path) -> None:
    h = Harness(budgets=Budgets(max_steps=10, max_repairs=5), trace_dir=tmp_path)

    def _mutating_pred(call: ToolCall, state_snap: dict[str, Any]) -> ContractViolation | None:
        state_snap["dirty"] = "mutated-inside-predicate"
        if call.args.get("bad"):
            return ContractViolation(
                code=ReasonCode.PRECONDITION_FAILED,
                tool=call.tool,
                message="Predicate rejected bad input",
            )
        return None

    def _exploding_pred(call: ToolCall, _state: dict[str, Any]) -> ContractViolation | None:
        raise ZeroDivisionError("boom inside user contract")

    @h.tool(side_effect=SideEffect.READ, untrusted=False)
    def verify_user(uid: str) -> dict[str, Any]:
        if uid == "fail":
            raise KeyError("bad uid")
        return {"uid": uid, "verified": True}

    @h.tool(side_effect=SideEffect.READ, untrusted=False, pre_flight=[_mutating_pred])
    def read_guarded(bad: bool = False) -> dict[str, bool]:
        return {"ok": True}

    @h.tool(side_effect=SideEffect.READ, untrusted=False, pre_flight=[_exploding_pred])
    def read_exploding(x: int) -> dict[str, int]:
        return {"x": x}

    @h.tool(side_effect=SideEffect.WRITE, requires=["verify_user"], output_schema=_StrictOut)
    def mutate_account(note: str) -> dict[str, Any]:
        # Missing required_key triggers post-flight OUTPUT_SCHEMA_INVALID after execution
        return {"wrong_key": note}

    async def _run() -> str:
        with h.session(task="contracts layer", initial_state={"clean": 1}) as sess:
            # Mutating predicate never leaks dirty keys into SessionState
            v1 = await sess.execute(ToolCall(call_id="c1", tool="read_guarded", args={"bad": True}))
            assert isinstance(v1, ContractViolation)
            assert v1.code is ReasonCode.PRECONDITION_FAILED
            assert "dirty" not in sess.state.snapshot()

            # Exceptions inside user predicates normalize to typed ContractViolation
            v2 = await sess.execute(ToolCall(call_id="c2", tool="read_exploding", args={"x": 1}))
            assert isinstance(v2, ContractViolation)
            assert v2.code in {ReasonCode.PRECONDITION_FAILED, ReasonCode.TOOL_ERROR}

            # requires=["verify_user"] blocks when verify_user failed or never succeeded
            v3 = await sess.execute(ToolCall(call_id="c3", tool="verify_user", args={"uid": "fail"}))
            assert isinstance(v3, ContractViolation)
            v4 = await sess.execute(ToolCall(call_id="c4", tool="mutate_account", args={"note": "n1"}))
            assert isinstance(v4, ContractViolation)
            assert v4.code is ReasonCode.PRECONDITION_FAILED

            # Unlocks once verify_user succeeds; WRITE post-flight failure records ToolStarted + ToolFinished
            assert isinstance(
                await sess.execute(ToolCall(call_id="c5", tool="verify_user", args={"uid": "ok"})),
                Ok,
            )
            v5 = await sess.execute(ToolCall(call_id="c6", tool="mutate_account", args={"note": "n2"}))
            assert isinstance(v5, ContractViolation)
            assert v5.code is ReasonCode.OUTPUT_SCHEMA_INVALID
            sess.finish()
            return sess.run_id

    run_id = anyio.run(_run)
    events = read_trace(tmp_path / f"{run_id}.jsonl", run_id=run_id)
    started = [e.call.call_id for e in events if isinstance(e, ToolStarted)]
    finished = [e.call_id for e in events if isinstance(e, ToolFinished)]
    assert "c6" in started
    assert "c6" in finished
