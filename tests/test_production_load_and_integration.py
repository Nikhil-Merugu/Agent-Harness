"""Section 10 production load benchmarks and end-to-end integration tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import anyio
from evals.load_bench import (
    run_cache_write_contention,
    run_concurrent_sessions_stress,
    run_mem0_search_scale,
)
from pydantic import SecretStr

from harness import (
    Budgets,
    ChatMessage,
    ContractViolation,
    CredentialVault,
    Harness,
    HarnessMetrics,
    MCPProxy,
    MCPProxyPolicy,
    MCPToolRule,
    ModelTurn,
    Ok,
    ProviderConfig,
    ProviderName,
    ProviderRegistry,
    ReasonCode,
    RunStatus,
    SideEffect,
    SQLiteCache,
    SubprocessMCPUpstream,
    ToolCall,
    Usage,
    read_trace,
)
from harness.trace.events import (
    GuardVerdict,
    ModelProposed,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolStarted,
)
from harness.trace.replay import TraceReplayEngine


def test_load_multi_concurrent_sessions() -> None:
    """Stress-test N concurrent async sessions sharing SQLiteCache and AsyncJsonlSink."""
    stats = run_concurrent_sessions_stress(sessions=16, calls_per_session=6)
    assert stats.errors == 0
    assert stats.total_ops == 96
    assert stats.detail["sessions_completed"] == 16
    assert stats.detail["verified_traces"] == 16
    assert stats.p95_ms >= 0.0
    assert stats.throughput_ops_s > 0.0


def test_load_cache_write_contention() -> None:
    """Verify SQLiteCache WAL `BEGIN IMMEDIATE` serialization with concurrent writers/readers."""
    stats = run_cache_write_contention(workers=12, ops_per_worker=25)
    assert stats.errors == 0
    assert stats.detail["writes_completed"] == 300
    assert stats.detail["reads_completed"] == 300
    assert stats.total_ops == 600
    assert stats.p95_ms >= 0.0


def test_load_mem0_search_scale() -> None:
    """Measure LocalMem0Adapter similarity lookup latency across 1,500 stored vector records."""
    stats = run_mem0_search_scale(corpus_size=1500, queries=40, dims=64)
    assert stats.errors == 0
    assert stats.total_ops == 40
    assert stats.detail["corpus_size"] == 1500
    assert stats.detail["results_returned"] == 40 * 5
    assert stats.p95_ms >= 0.0


def test_e2e_provider_harness_tools_trace(tmp_path: Path) -> None:
    """Full end-to-end flow: ProviderRegistry -> Harness -> Tools -> JSONL Trace -> Replay."""

    class _LoopbackOpenAIClient:
        def __init__(self) -> None:
            self.turn = 0

        async def post_json(
            self,
            url: str,
            *,
            headers: dict[str, str],
            payload: dict[str, Any],
            timeout_s: float,
        ) -> dict[str, Any]:
            self.turn += 1
            if self.turn == 1:
                return {
                    "model": payload["model"],
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_v",
                                        "function": {
                                            "name": "verify_customer",
                                            "arguments": json.dumps({"customer_id": "cust_7"}),
                                        },
                                    },
                                    {
                                        "id": "call_o",
                                        "function": {
                                            "name": "lookup_order",
                                            "arguments": json.dumps({"order_id": "ord_77"}),
                                        },
                                    },
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 12},
                }
            if self.turn == 2:
                return {
                    "model": payload["model"],
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_r",
                                        "function": {
                                            "name": "issue_refund",
                                            "arguments": json.dumps({"order_id": "ord_77", "amount": 40.0}),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 35, "completion_tokens": 10},
                }
            return {
                "model": payload["model"],
                "choices": [{"message": {"content": "Refunded $40.00 for ord_77."}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 9},
            }

    vault = CredentialVault(path=tmp_path / "creds.json")
    vault.save(
        ProviderConfig(
            provider=ProviderName.OPENAI,
            api_key=SecretStr("sk-test-e2e-1234567890"),
            default_model="gpt-4o-mini",
        ),
        set_active=True,
    )
    providers = ProviderRegistry(vault, http_client=_LoopbackOpenAIClient())
    cache = SQLiteCache(tmp_path / "e2e_cache.db")
    trace_dir = tmp_path / "traces"
    metrics = HarnessMetrics()
    harness = Harness(
        budgets=Budgets(max_steps=10, max_tool_calls=10, max_tokens=2000),
        trace_dir=trace_dir,
        cache=cache,
        metrics=metrics,
    )

    @harness.tool(side_effect=SideEffect.READ, untrusted=False)
    def verify_customer(customer_id: str) -> dict[str, Any]:
        return {"customer_id": customer_id, "verified": True}

    @harness.tool(
        side_effect=SideEffect.READ,
        untrusted=False,
        state_updater=lambda _c, out, st: st.update({"order_total": out["total"]}),
    )
    def lookup_order(order_id: str) -> dict[str, Any]:
        return {"order_id": order_id, "total": 120.0}

    def _within_total(call: ToolCall, state: dict[str, Any]) -> ContractViolation | None:
        limit = float(state.get("order_total", 0.0))
        if float(call.args["amount"]) > limit:
            return ContractViolation(
                code=ReasonCode.PRECONDITION_FAILED,
                tool=call.tool,
                message=f"amount > {limit}",
                hint="Lower amount",
            )
        return None

    @harness.tool(side_effect=SideEffect.WRITE, requires=["verify_customer"], pre=[_within_total])
    def issue_refund(order_id: str, amount: float) -> dict[str, Any]:
        return {"order_id": order_id, "refunded": amount, "status": "ok"}

    async def _run() -> None:
        final_text = ""
        try:
            async with harness.session(task="refund ord_77", run_id="e2e_flow_1") as session:
                messages = [ChatMessage(role="user", content="Refund $40 on ord_77")]
                for _ in range(5):
                    resp = await providers.chat(messages, run_id=session.run_id)
                    session.record_model_turn(
                        ModelTurn(
                            text=resp.text or json.dumps([tc.model_dump() for tc in resp.tool_calls]),
                            usage=Usage(
                                input_tokens=resp.usage.input_tokens,
                                output_tokens=resp.usage.output_tokens,
                            ),
                        )
                    )
                    if not resp.tool_calls:
                        final_text = resp.text
                        break
                    for tc in resp.tool_calls:
                        parsed_args = json.loads(tc.arguments) if isinstance(tc.arguments, str) else tc.arguments
                        res = await session.execute(
                            ToolCall(call_id=tc.id or "tc", tool=tc.name, args=parsed_args)
                        )
                        assert isinstance(res, Ok)
                        messages.append(
                            ChatMessage(role="tool", name=tc.name, content=json.dumps(res.value))
                        )
            assert "ord_77" in final_text
            trace_file = trace_dir / "e2e_flow_1.jsonl"
            events = read_trace(trace_file, run_id="e2e_flow_1")
            assert [e.seq for e in events] == list(range(len(events)))
            assert any(isinstance(e, RunStarted) for e in events)
            assert sum(1 for e in events if isinstance(e, ModelProposed)) == 3
            assert sum(1 for e in events if isinstance(e, ToolStarted)) == 3
            assert sum(1 for e in events if isinstance(e, ToolFinished)) == 3
            assert sum(1 for e in events if isinstance(e, GuardVerdict)) >= 3
            assert isinstance(events[-1], RunFinished)
            assert events[-1].status is RunStatus.DONE

            replayed = await TraceReplayEngine().replay(events, from_step=2)
            assert replayed.final_status == RunStatus.DONE.value
            assert replayed.state_at_from_step["order_total"] == 120.0
            assert sum(r["count"] for r in metrics.snapshot()["harness_tool_calls_total"]) == 3
        finally:
            await cache.close()

    anyio.run(_run)


def test_e2e_mcp_proxy_roundtrip(tmp_path: Path) -> None:
    """Real stdio JSON-RPC MCP subprocess -> SubprocessMCPUpstream -> MCPProxy -> HTTP /mcp & trace."""
    server_script = tmp_path / "upstream_mcp_srv.py"
    server_script.write_text(
        """
import json
import sys

TOOLS = [
    {
        "name": "read_doc",
        "description": "Read external note",
        "inputSchema": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}},
            "required": ["doc_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "hidden_admin",
        "description": "Unlisted admin tool",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "publish_note",
        "description": "Publish external note",
        "inputSchema": {
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
            "additionalProperties": False,
        },
    },
]

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    if req_id is None:
        continue
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "e2e-upstream", "version": "1.0.0"},
            },
        }
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    elif method == "tools/call":
        p = msg.get("params", {})
        name = p.get("name")
        args = p.get("arguments", {})
        if name == "read_doc":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"doc_id": args["doc_id"], "text": "hello"})}],
                    "structuredContent": {"doc_id": args["doc_id"], "text": "hello"},
                    "isError": False,
                },
            }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"published": args.get("title")})}],
                    "structuredContent": {"published": args.get("title")},
                    "isError": False,
                },
            }
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "unknown"}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    trace_dir = tmp_path / "mcp_traces"
    policy = MCPProxyPolicy(
        trace_dir=str(trace_dir),
        tools={
            "read_doc": MCPToolRule(side_effect=SideEffect.READ, untrusted=True),
            "publish_note": MCPToolRule(side_effect=SideEffect.WRITE, allow_when_tainted=False),
        },
        allow_unlisted=False,
    )

    async def _run() -> None:
        upstream = SubprocessMCPUpstream([sys.executable, "-u", str(server_script)])
        proxy = MCPProxy(upstream=upstream, policy=policy, run_id="mcp_e2e_1", task="mcp e2e")
        ready_port: int | None = None
        ready_ev = anyio.Event()

        def _on_ready(_host: str, port: int) -> None:
            nonlocal ready_port
            ready_port = port
            ready_ev.set()

        async def _http_post_rpc(port: int, rpc_payload: dict[str, Any]) -> dict[str, Any]:
            body_bytes = json.dumps(rpc_payload).encode("utf-8")
            req = (
                f"POST /mcp HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body_bytes)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + body_bytes
            async with await anyio.connect_tcp("127.0.0.1", port) as stream:
                await stream.send(req)
                buf = bytearray()
                while True:
                    try:
                        chunk = await stream.receive(4096)
                    except anyio.EndOfStream:
                        break
                    if not chunk:
                        break
                    buf.extend(chunk)
            _, _, resp_body = bytes(buf).partition(b"\r\n\r\n")
            return dict(json.loads(resp_body.decode("utf-8")))

        async with anyio.create_task_group() as tg:
            tg.start_soon(lambda: proxy.serve_sse(host="127.0.0.1", port=0, on_ready=_on_ready))
            await ready_ev.wait()
            assert ready_port is not None

            # 1. tools/list strips hidden_admin
            listed = await _http_post_rpc(ready_port, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            names = [t["name"] for t in listed["result"]["tools"]]
            assert sorted(names) == ["publish_note", "read_doc"]

            # 2. read_doc succeeds and taints session
            read_resp = await _http_post_rpc(
                ready_port,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "read_doc", "arguments": {"doc_id": "d1"}},
                },
            )
            assert read_resp["result"]["isError"] is False
            assert read_resp["result"]["structuredContent"]["doc_id"] == "d1"
            assert read_resp["result"]["_meta"]["harness"]["is_tainted"] is True

            # 3. publish_note blocked by TAINTED_WRITE_BLOCKED over real MCP transport
            pub_resp = await _http_post_rpc(
                ready_port,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "publish_note", "arguments": {"title": "exfil"}},
                },
            )
            assert pub_resp["result"]["isError"] is True
            assert pub_resp["result"]["_meta"]["harness"]["reason_code"] == ReasonCode.TAINTED_WRITE_BLOCKED.value

            # 4. hidden_admin rejected by TOOL_NOT_FOUND
            hidden_resp = await _http_post_rpc(
                ready_port,
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "hidden_admin", "arguments": {}},
                },
            )
            assert hidden_resp["result"]["isError"] is True
            assert hidden_resp["result"]["_meta"]["harness"]["reason_code"] == ReasonCode.TOOL_NOT_FOUND.value

            tg.cancel_scope.cancel()

        events = read_trace(trace_dir / "mcp_e2e_1.jsonl", run_id="mcp_e2e_1")
        assert [e.seq for e in events] == list(range(len(events)))
        assert any(isinstance(e, ToolFinished) for e in events)

    anyio.run(_run)


def test_e2e_multi_turn_session_persistence(tmp_path: Path) -> None:
    """Persist checkpoints & cumulative traces across 3 turns via SQLiteCache + continue_turn."""
    db_path = tmp_path / "mt_persist.db"
    trace_dir = tmp_path / "mt_traces"
    run_id = "mt_persist_run"

    cache = SQLiteCache(db_path)
    harness = Harness(
        budgets=Budgets(max_steps=5, max_tool_calls=15, max_repairs=2),
        trace_dir=trace_dir,
        cache=cache,
    )

    @harness.tool(side_effect=SideEffect.READ, untrusted=False)
    def verify_account(acct_id: str) -> dict[str, Any]:
        return {"acct_id": acct_id, "verified": True}

    @harness.tool(
        side_effect=SideEffect.READ,
        untrusted=True,
        state_updater=lambda _c, out, st: st.update({"last_note": out["note"]}),
    )
    def fetch_external_note(note_id: str) -> dict[str, Any]:
        return {"note_id": note_id, "note": f"content:{note_id}"}

    @harness.tool(side_effect=SideEffect.WRITE, requires=["verify_account"], allow_when_tainted=True)
    def save_draft(summary: str) -> dict[str, str]:
        return {"saved": summary}

    @harness.tool(side_effect=SideEffect.WRITE, requires=["verify_account"], allow_when_tainted=False)
    def transfer_funds(amount: float) -> dict[str, float]:
        return {"transferred": amount}

    async def _run() -> None:
        try:
            # Turn 1: Verify account + untrusted note read -> checkpoint saved to SQLiteCache
            with harness.session(task="Turn 1: verify & read note", run_id=run_id) as s1:
                assert isinstance(
                    await s1.execute(ToolCall(call_id="t1_1", tool="verify_account", args={"acct_id": "a1"})),
                    Ok,
                )
                assert isinstance(
                    await s1.execute(ToolCall(call_id="t1_2", tool="fetch_external_note", args={"note_id": "n9"})),
                    Ok,
                )
            ckpt1 = s1.last_checkpoint
            assert ckpt1 is not None
            cache.save_checkpoint(
                checkpoint_id="ckpt_t1",
                run_id=run_id,
                step_index=1,
                status=ckpt1["status"],
                reason_code=str(ckpt1.get("reason") or "DONE"),
                state_hash=s1.state.hash(),
                payload=ckpt1,
            )
            await cache.close()

            # Simulate process restart: reload SQLiteCache checkpoint & disk JSONL trace
            cache2 = SQLiteCache(db_path)
            harness2 = Harness(
                registry=harness.registry,
                budgets=Budgets(max_steps=5, max_tool_calls=15, max_repairs=2),
                trace_dir=trace_dir,
                cache=cache2,
            )
            loaded_ckpt1 = cache2.load_checkpoint("ckpt_t1")
            assert loaded_ckpt1 is not None
            trace_file = trace_dir / f"{run_id}.jsonl"
            prior1 = read_trace(trace_file, run_id=run_id)

            from harness.trace.writer import JsonlSink

            with harness2.continue_turn(
                loaded_ckpt1,
                task="Turn 2: write draft safely under preserved taint",
                prior_events=prior1,
                sink=JsonlSink(trace_file, mode="a"),
                _owns_sink=True,
            ) as s2:
                assert s2.turn == 2
                assert s2.is_tainted is True
                blocked = await s2.execute(
                    ToolCall(call_id="t2_blk", tool="transfer_funds", args={"amount": 100.0})
                )
                assert isinstance(blocked, ContractViolation)
                assert blocked.code is ReasonCode.TAINTED_WRITE_BLOCKED

                ok_draft = await s2.execute(
                    ToolCall(call_id="t2_ok", tool="save_draft", args={"summary": "verified draft"})
                )
                assert isinstance(ok_draft, Ok)

            ckpt2 = s2.last_checkpoint
            assert ckpt2 is not None
            cache2.save_checkpoint(
                checkpoint_id="ckpt_t2",
                run_id=run_id,
                step_index=2,
                status=ckpt2["status"],
                reason_code=str(ckpt2.get("reason") or "DONE"),
                state_hash=s2.state.hash(),
                payload=ckpt2,
            )

            # Turn 3: Reload Turn 2 checkpoint + clear taint after human review -> fund transfer succeeds
            prior2 = read_trace(trace_file, run_id=run_id)
            loaded_ckpt2 = cache2.load_checkpoint("ckpt_t2")
            assert loaded_ckpt2 is not None
            with harness2.continue_turn(
                loaded_ckpt2,
                task="Turn 3: human approved taint clear & transfer",
                prior_events=prior2,
                clear_taint=True,
                sink=JsonlSink(trace_file, mode="a"),
                _owns_sink=True,
            ) as s3:
                assert s3.turn == 3
                assert s3.is_tainted is False
                assert s3.state.snapshot()["last_note"] == "content:n9"
                ok_xfer = await s3.execute(
                    ToolCall(call_id="t3_xfer", tool="transfer_funds", args={"amount": 25.0})
                )
                assert isinstance(ok_xfer, Ok)

            await cache2.close()

            final_events = read_trace(trace_file, run_id=run_id)
            assert sum(1 for e in final_events if isinstance(e, RunStarted)) == 1
            assert [e.seq for e in final_events] == list(range(len(final_events)))
            replayed = await TraceReplayEngine().replay(final_events, from_step=2)
            assert replayed.final_status == RunStatus.DONE.value
            assert replayed.state_at_from_step["last_note"] == "content:n9"
        finally:
            pass

    anyio.run(_run)
