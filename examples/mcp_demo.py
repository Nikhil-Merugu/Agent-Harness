"""Phase 6 demo: wrapping tools behind `MCPProxy` (`tools/list` and `tools/call`)."""
from __future__ import annotations

import anyio

from harness import Budgets, Harness, MCPProxy, MCPProxyPolicy, MCPToolRule, SideEffect


async def main() -> None:
    h = Harness(budgets=Budgets(max_steps=10, max_tool_calls=10))

    @h.tool(side_effect=SideEffect.PURE)
    def get_order_total(order_id: str) -> dict[str, object]:
        return {"order_id": order_id, "order_total": 120.0}

    proxy = MCPProxy(
        harness=h,
        policy=MCPProxyPolicy(
            tools={"get_order_total": MCPToolRule(side_effect=SideEffect.PURE)},
        ),
    )

    listed = await proxy.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    print("tools/list:", listed)

    ok_call = await proxy.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "get_order_total", "arguments": {"order_id": "ord_1"}},
        }
    )
    print("registered tools/call:", ok_call)

    blocked = await proxy.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "unregistered_admin_shell", "arguments": {}},
        }
    )
    print("unregistered tools/call:", blocked)
    await proxy.aclose()


if __name__ == "__main__":
    anyio.run(main)
