"""Phase 2 live demo: refund above order_total is rejected with a one-line ContractViolation."""
from __future__ import annotations

from typing import Any

from harness import (
    ContractViolation,
    Harness,
    MemorySink,
    Ok,
    ReasonCode,
    SideEffect,
    ToolCall,
)

harness = Harness()


def refund_within_order_total(call: ToolCall, state: dict[str, Any]) -> ContractViolation | None:
    amount = float(call.args["refund_amount"])
    order_total = float(state.get("order_total", 0.0))
    if amount <= 0:
        return ContractViolation(
            code=ReasonCode.PRECONDITION_FAILED,
            tool=call.tool,
            message=f"refund_amount ({amount:g}) must be > 0",
            hint="Retry with a positive amount.",
        )
    if amount > order_total:
        return ContractViolation(
            code=ReasonCode.PRECONDITION_FAILED,
            tool=call.tool,
            message=f"refund_amount ({amount:g}) > order_total ({order_total:g})",
            hint="Retry with valid amount.",
        )
    return None


@harness.tool(side_effect=SideEffect.READ, untrusted=False)
def verify_user(user_id: str) -> dict[str, Any]:
    return {"user_id": user_id, "verified": True}


@harness.tool(
    side_effect=SideEffect.WRITE,
    requires=["verify_user"],
    pre=[refund_within_order_total],
)
def refund(order_id: str, refund_amount: float) -> dict[str, Any]:
    return {"order_id": order_id, "refunded": refund_amount, "status": "ok"}


def main() -> None:
    sink = MemorySink()
    with harness.session(
        task="process customer refund",
        state={"order_total": 120},
        sink=sink,
    ) as session:
        # Step 1: verify user
        print(
            session.execute_sync(
                ToolCall(call_id="c1", tool="verify_user", args={"user_id": "u_42"})
            )
        )

        # Step 2: model proposes an invalid refund of 500 > 120
        bad = session.execute_sync(
            ToolCall(call_id="c2", tool="refund", args={"order_id": "ord_1", "refund_amount": 500})
        )
        assert isinstance(bad, ContractViolation)
        print(bad.render())

        # Step 3: model self-repairs from the one-line feedback
        good = session.execute_sync(
            ToolCall(call_id="c3", tool="refund", args={"order_id": "ord_1", "refund_amount": 120})
        )
        assert isinstance(good, Ok)
        print(good)


if __name__ == "__main__":
    main()
