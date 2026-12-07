"""Layer 6 tests: BYOK secret redaction, execution modes, and SSE disconnect/reconnect resilience."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import anyio
import pytest

from harness import (
    Budgets,
    CredentialVault,
    FrontendServer,
    Harness,
    MemoryType,
    ProviderConfig,
    ProviderName,
    RunStatus,
    SideEffect,
    StudioController,
    StudioServer,
)
from harness.studio.server import StudioHttpError
from harness.trace.events import ModelProposed
from harness.trace.writer import read_trace


async def _raw_http(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], str]:
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    hdrs = [f"{method} {path} HTTP/1.1", f"Host: 127.0.0.1:{port}", "Connection: close"]
    if body is not None:
        hdrs.extend(["Content-Type: application/json", f"Content-Length: {len(payload)}"])
    req = ("\r\n".join(hdrs) + "\r\n\r\n").encode("utf-8") + payload
    chunks: list[bytes] = []
    async with await anyio.connect_tcp("127.0.0.1", port) as stream:
        await stream.send(req)
        while True:
            try:
                data = await stream.receive(65536)
            except anyio.EndOfStream:
                break
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks).decode("utf-8", errors="replace")
    head, _, text = raw.partition("\r\n\r\n")
    first, *lines = head.split("\r\n")
    code = int(first.split(" ", 2)[1])
    out_hdrs: dict[str, str] = {}
    for line in lines:
        if ":" in line:
            k, v = line.split(":", 1)
            out_hdrs[k.strip().lower()] = v.strip()
    return code, out_hdrs, text


def test_studio_byok_redaction_and_sse_disconnect_reconnect(tmp_path: Path) -> None:
    cred_path = tmp_path / "credentials.json"
    vault = CredentialVault(cred_path)
    controller = StudioController(workspace_dir=tmp_path, vault=vault)
    server = StudioServer(controller)

    async def _run() -> None:
        holder: dict[str, int] = {}
        ready = anyio.Event()

        def _on_ready(_host: str, port: int) -> None:
            holder["port"] = port
            ready.set()

        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tg:
                tg.start_soon(
                    lambda: server.serve(host="127.0.0.1", port=0, on_ready=_on_ready)
                )
                await ready.wait()
                port = holder["port"]

                # 1. BYOK save persists file cleanly with no leaked secret in responses/traces
                secret = "sk-studio-byok-release-gate-7788"
                st, _, prov_body = await _raw_http(
                    port,
                    "POST",
                    "/api/providers",
                    {
                        "provider": "openai",
                        "api_key": secret,
                        "default_model": "gpt-5",
                        "set_active": True,
                    },
                )
                assert st == 200
                assert secret not in prov_body
                assert cred_path.is_file()
                if os.name != "nt":
                    mode = stat.S_IMODE(os.stat(cred_path).st_mode)
                    assert mode == 0o600

                # 2. Launch a background AUTONOMOUS run with slow step delay for SSE disconnect test
                st_run, _, run_body = await _raw_http(
                    port,
                    "POST",
                    "/api/runs",
                    {
                        "task": "background sse resilience",
                        "mode": "autonomous",
                        "background": True,
                        "step_delay_ms": 30.0,
                        "planned_calls": [
                            {"call_id": "s1", "tool": "verify_user", "args": {"user_id": "u1"}},
                            {"call_id": "s2", "tool": "lookup_order", "args": {"order_id": "ord_1"}},
                            {
                                "call_id": "s3",
                                "tool": "refund",
                                "args": {"order_id": "ord_1", "refund_amount": 25.0},
                            },
                        ],
                    },
                )
                assert st_run == 200
                run_id = json.loads(run_body)["run_id"]

                # Connect Client A, read initial headers/event, then drop connection abruptly mid-run
                async with await anyio.connect_tcp("127.0.0.1", port) as client_a:
                    await client_a.send(
                        f"GET /api/runs/{run_id}/stream HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode("ascii")
                    )
                    first_chunk = await client_a.receive(4096)
                    assert b"text/event-stream" in first_chunk

                # Client B reconnects: replays missed JSONL events from offset 0 & tails through DONE
                st_sse, headers_sse, body_sse = await _raw_http(
                    port, "GET", f"/api/runs/{run_id}/stream"
                )
                assert st_sse == 200
                assert "text/event-stream" in headers_sse["content-type"]
                assert "id: 0" in body_sse
                assert '"type":"run_started"' in body_sse
                assert '"type":"run_finished"' in body_sse
                assert '"status":"done"' in body_sse
                assert secret not in body_sse

                events = read_trace(tmp_path / ".harness" / "traces" / f"{run_id}.jsonl", run_id=run_id)
                assert len(events) > 0
                scope.cancel()

    anyio.run(_run)


def test_separated_backend_api_only_and_standalone_frontend_servers(tmp_path: Path) -> None:
    """Verify backend (`serve_frontend=False` + CORS) and `FrontendServer` operate cleanly apart."""
    vault = CredentialVault(tmp_path / "credentials.json")
    controller = StudioController(workspace_dir=tmp_path, vault=vault)
    backend = StudioServer(
        controller,
        serve_frontend=False,
        cors_origins=("http://127.0.0.1:3000",),
    )

    async def _run() -> None:
        ports: dict[str, int] = {}
        b_ready = anyio.Event()
        f_ready = anyio.Event()

        def _on_b(_h: str, p: int) -> None:
            ports["backend"] = p
            b_ready.set()

        def _on_f(_h: str, p: int) -> None:
            ports["frontend"] = p
            f_ready.set()

        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tg:
                tg.start_soon(lambda: backend.serve(host="127.0.0.1", port=0, on_ready=_on_b))
                await b_ready.wait()
                api_url = f"http://127.0.0.1:{ports['backend']}"
                frontend = FrontendServer(api_base_url=api_url)
                tg.start_soon(lambda: frontend.serve(host="127.0.0.1", port=0, on_ready=_on_f))
                await f_ready.wait()

                bp = ports["backend"]
                fp = ports["frontend"]

                # Backend API-only serves /health & /api/* with CORS, and rejects / (404)
                st_root, _, _ = await _raw_http(bp, "GET", "/")
                assert st_root == 404

                st_h, hdr_h, body_h = await _raw_http(bp, "GET", "/health")
                assert st_h == 200
                assert json.loads(body_h)["serve_frontend"] is False
                assert hdr_h.get("access-control-allow-origin") == "http://127.0.0.1:3000"

                st_opt, hdr_opt, _ = await _raw_http(bp, "OPTIONS", "/api/runs")
                assert st_opt == 204
                assert hdr_opt.get("access-control-allow-origin") == "http://127.0.0.1:3000"

                # Standalone Frontend serves modular assets & /config.js, never /api/*
                st_f_idx, hdr_f_idx, f_html = await _raw_http(fp, "GET", "/")
                assert st_f_idx == 200
                assert "text/html" in hdr_f_idx["content-type"]
                assert "./css/studio.css" in f_html
                assert "./js/app.js" in f_html

                st_cfg, hdr_cfg, cfg_js = await _raw_http(fp, "GET", "/config.js")
                assert st_cfg == 200
                assert "javascript" in hdr_cfg["content-type"]
                assert api_url in cfg_js

                st_css, hdr_css, css_body = await _raw_http(fp, "GET", "/css/studio.css")
                assert st_css == 200
                assert "text/css" in hdr_css["content-type"]
                assert "--accent" in css_body

                for js_path in ("/js/api.js", "/js/render.js", "/js/app.js"):
                    st_js, hdr_js, _ = await _raw_http(fp, "GET", js_path)
                    assert st_js == 200
                    assert "javascript" in hdr_js["content-type"]

                # Traversal and backend endpoints are 404 on frontend server
                st_trav, _, _ = await _raw_http(fp, "GET", "/../pyproject.toml")
                assert st_trav == 404
                st_api, _, _ = await _raw_http(fp, "GET", "/api/runs")
                assert st_api == 404

                scope.cancel()

    anyio.run(_run)


def test_studio_deepseek_ui_sidebar_memories_and_fork_replay(tmp_path: Path) -> None:
    """Verify Track 1 DeepSeek UI shell, trace index, attachments, Mem0 viewer, and fork replay."""
    (tmp_path / "notes.md").write_text("Order ord_1 verified total 120 USD.", encoding="utf-8")
    vault = CredentialVault(tmp_path / "credentials.json")
    vault.save(
        ProviderConfig(provider=ProviderName.DEEPSEEK, default_model="deepseek-reasoner"),
        set_active=True,
    )

    counts = {"step0_calls": 0, "step1_calls": 0}
    h = Harness(budgets=Budgets(max_steps=20, max_tool_calls=20))

    @h.tool(side_effect=SideEffect.READ, untrusted=False)
    def verify_customer(user_id: str) -> dict[str, Any]:
        counts["step0_calls"] += 1
        return {"user_id": user_id, "verified": True}

    @h.tool(side_effect=SideEffect.WRITE, requires=["verify_customer"])
    def issue_credit(amount: float) -> dict[str, Any]:
        counts["step1_calls"] += 1
        return {"credited": amount}

    controller = StudioController(workspace_dir=tmp_path, vault=vault, harness=h)
    server = StudioServer(controller)

    async def _run() -> None:
        holder: dict[str, int] = {}
        ready = anyio.Event()

        def _on_ready(_host: str, port: int) -> None:
            holder["port"] = port
            ready.set()

        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tg:
                tg.start_soon(lambda: server.serve(host="127.0.0.1", port=0, on_ready=_on_ready))
                await ready.wait()
                port = holder["port"]

                # 1. Verify DeepSeek UI layout & X-Ray drawer markers
                st_html, _, html = await _raw_http(port, "GET", "/")
                assert st_html == 200
                for marker in (
                    "agent-harness Studio",
                    "+ New Run",
                    "Inspect Run",
                    "Harness X-Ray",
                    "Fork &amp; Replay from Step N",
                    "Replay Inspector",
                    "BYOK",
                    "user_preference",
                    "domain_fact",
                    "failure_lesson",
                ):
                    assert marker in html

                # 2. Tools & Workspace files endpoints
                st_tl, _, body_tl = await _raw_http(port, "GET", "/api/tools")
                assert st_tl == 200
                tool_names = {t["name"] for t in json.loads(body_tl)["tools"]}
                assert {"verify_customer", "issue_credit"}.issubset(tool_names)

                st_ws, _, body_ws = await _raw_http(port, "GET", "/api/workspace/files")
                assert st_ws == 200
                assert any(f["path"] == "notes.md" for f in json.loads(body_ws)["files"])

                # 3. Run initial AUTONOMOUS task with workspace attachment -> emits <think> ModelProposed
                st_run, _, body_run = await _raw_http(
                    port,
                    "POST",
                    "/api/runs",
                    {
                        "task": "Verify u1 and credit $25",
                        "mode": "autonomous",
                        "attachments": ["notes.md"],
                        "planned_calls": [
                            {"call_id": "c1", "tool": "verify_customer", "args": {"user_id": "u1"}},
                            {"call_id": "c2", "tool": "issue_credit", "args": {"amount": 25.0}},
                        ],
                    },
                )
                assert st_run == 200
                run_data = json.loads(body_run)
                run_id = run_data["run_id"]
                assert run_data["status"] == RunStatus.DONE.value
                assert run_data["attachments"] == ["notes.md"]
                assert run_data["state"]["attached_files"] == ["notes.md"]
                assert counts == {"step0_calls": 1, "step1_calls": 1}

                trace_evs = read_trace(tmp_path / ".harness" / "traces" / f"{run_id}.jsonl", run_id=run_id)
                thoughts = [e.text for e in trace_evs if isinstance(e, ModelProposed)]
                assert any("<think>" in t and "</think>" in t for t in thoughts)

                # 4. Fork & Replay from Step 1 with tweaked edited_args: step 0 must NOT re-execute!
                st_fork, _, body_fork = await _raw_http(
                    port,
                    "POST",
                    f"/api/runs/{run_id}/fork",
                    {
                        "from_step": 1,
                        "task": "Branch credit to $60",
                        "mode": "autonomous",
                        "edited_args": {"amount": 60.0},
                    },
                )
                assert st_fork == 200
                fork_data = json.loads(body_fork)
                assert fork_data["forked_from_run_id"] == run_id
                assert fork_data["forked_from_step"] == 1
                assert fork_data["status"] == RunStatus.DONE.value
                assert fork_data["results"][-1]["value"]["credited"] == 60.0
                assert counts["step0_calls"] == 1  # Zero re-execution of step 0
                assert counts["step1_calls"] == 2  # Re-ran step 1 only

                # 5. Sidebar GET /api/runs picks up both parent and fork across fresh controller
                fresh_ctrl = StudioController(workspace_dir=tmp_path, vault=vault, harness=h)
                listed = fresh_ctrl.list_runs()
                ids = {r["run_id"] for r in listed["runs"]}
                assert {run_id, fork_data["run_id"]}.issubset(ids)
                loaded_from_disk = fresh_ctrl.get_run(run_id)
                assert loaded_from_disk["status"] == RunStatus.DONE.value

                # 6. Local Mem0 Studio endpoint saves & filters entries, rejects secret leaks
                st_mem, _, _ = await _raw_http(
                    port,
                    "POST",
                    "/api/memories",
                    {"content": "Prefer INR formatting", "memory_type": MemoryType.USER_PREFERENCE.value},
                )
                assert st_mem == 200
                st_mget, _, body_mget = await _raw_http(
                    port, "GET", "/api/memories?memory_type=user_preference"
                )
                assert st_mget == 200
                assert any("Prefer INR" in m["content"] for m in json.loads(body_mget)["memories"])

                from pydantic import SecretStr

                vault.save(
                    ProviderConfig(provider=ProviderName.OPENAI, api_key=SecretStr("sk-secret-leak-8899")),
                    set_active=False,
                )
                with pytest.raises(StudioHttpError):
                    controller.add_memory({"content": "do not save sk-secret-leak-8899", "memory_type": "domain_fact"})

                scope.cancel()

    anyio.run(_run)


def test_studio_multi_turn_conversation_persistence(tmp_path: Path) -> None:
    """Verify POST /api/runs/{run_id}/turn preserves state, taint, Mem0, and trace across turns."""
    vault = CredentialVault(tmp_path / "credentials.json")
    h = Harness(budgets=Budgets(max_steps=2, max_tool_calls=10))

    @h.tool(side_effect=SideEffect.READ, untrusted=False)
    def verify_customer(user_id: str) -> dict[str, Any]:
        return {"user_id": user_id, "verified": True}

    @h.tool(
        side_effect=SideEffect.READ,
        untrusted=True,
        state_updater=lambda _c, out, st: st.update({"loaded_doc": out["doc_id"]}),
    )
    def read_doc(doc_id: str) -> dict[str, Any]:
        return {"doc_id": doc_id}

    @h.tool(side_effect=SideEffect.WRITE, requires=["verify_customer"], allow_when_tainted=True)
    def save_note(note: str) -> dict[str, Any]:
        return {"saved": note}

    @h.tool(side_effect=SideEffect.WRITE, requires=["verify_customer"], allow_when_tainted=False)
    def send_wire(amount: int) -> dict[str, Any]:
        return {"sent": amount}

    ctrl = StudioController(workspace_dir=tmp_path, vault=vault, harness=h)
    ctrl.add_memory({"content": "Always draft notes before wiring funds", "memory_type": "user_preference"})
    server = StudioServer(ctrl)

    async def _run() -> None:
        port_holder: dict[str, int] = {}
        ready = anyio.Event()

        def _on_ready(_h: str, p: int) -> None:
            port_holder["port"] = p
            ready.set()

        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tg:
                tg.start_soon(lambda: server.serve(host="127.0.0.1", port=0, on_ready=_on_ready))
                await ready.wait()
                port = port_holder["port"]

                # Turn 1 uses all 2 max_steps (verify_customer + read_doc) and taints session
                st1, _, b1 = await _raw_http(
                    port,
                    "POST",
                    "/api/runs",
                    {
                        "task": "Turn 1: verify and read doc",
                        "mode": "autonomous",
                        "planned_calls": [
                            {"call_id": "t1_1", "tool": "verify_customer", "args": {"user_id": "u1"}},
                            {"call_id": "t1_2", "tool": "read_doc", "args": {"doc_id": "doc_9"}},
                        ],
                    },
                )
                assert st1 == 200
                r1 = json.loads(b1)
                run_id = r1["run_id"]
                assert r1["status"] == RunStatus.DONE.value
                assert r1["turn"] == 1
                assert r1["is_tainted"] is True
                assert r1["state"]["loaded_doc"] == "doc_9"

                # Turn 2 continues the SAME thread across a fresh StudioController too!
                st2, _, b2 = await _raw_http(
                    port,
                    "POST",
                    f"/api/runs/{run_id}/turn",
                    {
                        "task": "Turn 2: follow-up safe draft & blocked wire",
                        "mode": "autonomous",
                        "planned_calls": [
                            {"call_id": "t2_1", "tool": "save_note", "args": {"note": "summary"}},
                            {"call_id": "t2_2", "tool": "send_wire", "args": {"amount": 99}},
                        ],
                    },
                )
                assert st2 == 200
                r2 = json.loads(b2)
                assert r2["run_id"] == run_id
                assert r2["turn"] == 2
                assert r2["status"] == RunStatus.DONE.value
                assert r2["is_tainted"] is True
                assert r2["state"]["loaded_doc"] == "doc_9"
                assert any(m["content"] == "Always draft notes before wiring funds" for m in r2["mem0_context"])
                # save_note succeeded (prereq kept & step budget reset!), send_wire blocked by preserved taint
                assert r2["results"][-2]["ok"] is True
                assert r2["results"][-1]["ok"] is False
                assert r2["results"][-1]["code"] == "TAINTED_WRITE_BLOCKED"

                # Cumulative SSE stream contains both turns in sequence
                st_sse, _, body_sse = await _raw_http(port, "GET", f"/api/runs/{run_id}/stream")
                assert st_sse == 200
                assert "turn.continue" in body_sse
                assert body_sse.count('"type":"run_finished"') == 2

                # Fresh StudioController after simulated restart can continue into Turn 3 from disk!
                restarted_ctrl = StudioController(workspace_dir=tmp_path, vault=vault, harness=h)
                r3 = await restarted_ctrl.continue_turn(
                    run_id,
                    {
                        "task": "Turn 3: after restart follow-up",
                        "mode": "autonomous",
                        "planned_calls": [
                            {"call_id": "t3_1", "tool": "save_note", "args": {"note": "turn3"}}
                        ],
                    },
                )
                assert r3["turn"] == 3
                assert r3["is_tainted"] is True
                assert r3["state"]["loaded_doc"] == "doc_9"

                scope.cancel()

    anyio.run(_run)


def test_sse_multiplexer_live_provider_reasoning_token_and_harness_events(tmp_path: Path) -> None:
    """Verify SSE stream multiplexes reasoning_delta, token_delta, and harness_event frames."""
    from collections.abc import AsyncIterator

    from pydantic import SecretStr

    from harness.providers import ChatMessage, ProviderRegistry, StreamChunk

    class _FakeStreamingClient:
        async def post_json(
            self, url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
        ) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

        async def post_stream(
            self, url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
        ) -> AsyncIterator[dict[str, Any]]:
            if "/messages" in url:
                yield {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "Check rules."}}
                yield {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Approved."}}
                return
            yield {"choices": [{"delta": {"reasoning_content": "Step 1: check order. "}}]}
            yield {"choices": [{"delta": {"reasoning_content": "All invariants hold."}}]}
            yield {"choices": [{"delta": {"content": "Refund "}}]}
            yield {"choices": [{"delta": {"content": "processed safely."}}]}

    vault = CredentialVault(tmp_path / "credentials.json")
    vault.save(
        ProviderConfig(
            provider=ProviderName.DEEPSEEK,
            api_key=SecretStr("sk-ds-stream-test-9999"),
            default_model="deepseek-reasoner",
        ),
        set_active=True,
    )
    vault.save(
        ProviderConfig(
            provider=ProviderName.ANTHROPIC,
            api_key=SecretStr("sk-ant-stream-test-9999"),
            default_model="claude-sonnet-4-5",
        ),
        set_active=False,
    )
    providers = ProviderRegistry(vault, http_client=_FakeStreamingClient())
    ctrl = StudioController(workspace_dir=tmp_path, vault=vault, providers=providers)
    server = StudioServer(ctrl)

    async def _run() -> None:
        # 1. Verify Anthropic thinking_delta / text_delta stream parsing directly
        ant_chunks: list[StreamChunk] = [
            c
            async for c in providers.stream_chat(
                [ChatMessage(role="user", content="hi")],
                provider=ProviderName.ANTHROPIC,
            )
        ]
        assert [(c.kind, c.delta) for c in ant_chunks] == [
            ("reasoning_delta", "Check rules."),
            ("token_delta", "Approved."),
        ]

        # 2. Verify live multiplexed SSE from StudioServer
        holder: dict[str, int] = {}
        ready = anyio.Event()

        def _on_ready(_h: str, p: int) -> None:
            holder["port"] = p
            ready.set()

        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tg:
                tg.start_soon(lambda: server.serve(host="127.0.0.1", port=0, on_ready=_on_ready))
                await ready.wait()
                port = holder["port"]

                st, _, body = await _raw_http(
                    port,
                    "POST",
                    "/api/runs",
                    {
                        "task": "Verify user and inspect schema cleanly",
                        "mode": "autonomous",
                        "background": True,
                        "step_delay_ms": 15.0,
                        "stream_llm": True,
                        "planned_calls": [
                            {"call_id": "m1", "tool": "verify_user", "args": {"user_id": "u1"}},
                        ],
                    },
                )
                assert st == 200
                run_id = json.loads(body)["run_id"]

                st_sse, hdr_sse, body_sse = await _raw_http(port, "GET", f"/api/runs/{run_id}/stream")
                assert st_sse == 200
                assert "text/event-stream" in hdr_sse["content-type"]
                assert "event: reasoning_delta" in body_sse
                assert "event: token_delta" in body_sse
                assert "event: harness_event" in body_sse
                assert "Step 1: check order." in body_sse
                assert "processed safely." in body_sse
                assert '"type":"tool_started"' in body_sse
                assert '"type":"tool_finished"' in body_sse
                assert '"type":"run_finished"' in body_sse

                # Frontend api.js subscribes to all three multiplexed event channels
                api_js = (Path(__file__).resolve().parents[2] / "frontend" / "js" / "api.js").read_text(
                    encoding="utf-8"
                )
                assert '"harness_event"' in api_js
                assert '"reasoning_delta"' in api_js
                assert '"token_delta"' in api_js

                scope.cancel()

    anyio.run(_run)


def test_dataset_dropin_at_mentions_schema_state_and_sql_fs_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CSV/Parquet/DuckDB/folder mounting via upload & @mentions + SQL DDL/DML guards."""
    import base64
    import sys
    import types

    (tmp_path / "src_pkg").mkdir()
    (tmp_path / "src_pkg" / "logic.py").write_text("def calc(x):\n    return x * 2\n", encoding="utf-8")
    (tmp_path / "events.parquet").write_bytes(b"PAR1dummy")

    vault = CredentialVault(tmp_path / "credentials.json")
    controller = StudioController(workspace_dir=tmp_path, vault=vault)
    server = StudioServer(controller)

    async def _run() -> None:
        holder: dict[str, int] = {}
        ready = anyio.Event()

        def _on_ready(_h: str, p: int) -> None:
            holder["port"] = p
            ready.set()

        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tg:
                tg.start_soon(lambda: server.serve(host="127.0.0.1", port=0, on_ready=_on_ready))
                await ready.wait()
                port = holder["port"]

                # 1. Browser drag-and-drop CSV upload via /api/workspace/upload
                csv_bytes = b"region,amount,units\nIN,120.5,3\nUS,89.0,2\n"
                st_up, _, body_up = await _raw_http(
                    port,
                    "POST",
                    "/api/workspace/upload",
                    {
                        "filename": "sales.csv",
                        "content_b64": base64.b64encode(csv_bytes).decode("ascii"),
                    },
                )
                assert st_up == 200
                up_data = json.loads(body_up)
                assert up_data["uploaded_path"] == ".harness/uploads/sales.csv"
                sales_ds = next(d for d in up_data["mounted_datasets"] if d["table"] == "sales")
                assert sales_ds["row_count"] == 2
                assert [c["name"] for c in sales_ds["columns"]] == ["region", "amount", "units"]

                # 2. Query via @.harness/uploads/sales.csv mention -> injects schema into session.state & LIMIT 500
                st_q, _, body_q = await _raw_http(
                    port,
                    "POST",
                    "/api/runs",
                    {
                        "task": "@.harness/uploads/sales.csv SELECT region, amount FROM sales",
                        "mode": "autonomous",
                    },
                )
                assert st_q == 200
                q_run = json.loads(body_q)
                assert q_run["status"] == RunStatus.DONE.value
                assert q_run["is_tainted"] is True
                assert any(d["table"] == "sales" for d in q_run["state"]["mounted_datasets"])
                assert any(t["table"] == "sales" for t in q_run["state"]["sql_schema"])
                sql_res = q_run["results"][-1]
                assert sql_res["ok"] is True
                assert "LIMIT 500" in sql_res["value"]["sql"]
                assert sql_res["value"]["rows"] == [["IN", 120.5], ["US", 89.0]]

                # 3. Malicious DDL/DML typed with @mention is blocked pre-flight (PRECONDITION_FAILED)
                st_drop, _, body_drop = await _raw_http(
                    port,
                    "POST",
                    "/api/runs",
                    {
                        "task": "@.harness/uploads/sales.csv SELECT 1; DROP TABLE sales",
                        "mode": "autonomous",
                    },
                )
                assert st_drop == 200
                drop_run = json.loads(body_drop)
                assert drop_run["results"][-1]["ok"] is False
                assert drop_run["results"][-1]["code"] == "PRECONDITION_FAILED"

                # 4. Code folder @src_pkg mention mounts cleanly into mcp-fs & injects file listing
                st_dir, _, body_dir = await _raw_http(
                    port,
                    "POST",
                    "/api/runs",
                    {"task": "Inspect @src_pkg", "mode": "autonomous"},
                )
                assert st_dir == 200
                dir_run = json.loads(body_dir)
                assert any(f["path"] == "src_pkg" for f in dir_run["state"]["mounted_files"])
                assert dir_run["results"][-1]["value"]["entries"] == [{"name": "logic.py", "type": "file"}]

                # 5. Traversal via @../../.env fails fast (400)
                st_bad, _, _ = await _raw_http(
                    port,
                    "POST",
                    "/api/runs",
                    {"task": "Read @../../.env", "mode": "autonomous"},
                )
                assert st_bad == 400

                # 6. Parquet mount reports clear optional extra hint without duckdb, and works with duckdb
                st_nopq, _, body_nopq = await _raw_http(
                    port,
                    "POST",
                    "/api/workspace/mount",
                    {"paths": ["events.parquet"]},
                )
                assert st_nopq == 400
                assert "agent-harness[mcp-data]" in json.loads(body_nopq)["detail"]

                # Simulate DuckDB backend present to test .parquet mount + schema extraction
                executed_duck_sql: list[str] = []

                class _FakeCursor:
                    def __init__(self, rows: list[tuple[Any, ...]], desc: tuple[tuple[str], ...] = ()) -> None:
                        self._rows = rows
                        self.description = desc

                    def fetchone(self) -> tuple[Any, ...] | None:
                        return self._rows[0] if self._rows else None

                    def fetchall(self) -> list[tuple[Any, ...]]:
                        return self._rows

                class _FakeDuckConn:
                    def execute(self, sql: str) -> _FakeCursor:
                        executed_duck_sql.append(sql)
                        if "SELECT COUNT(*)" in sql:
                            return _FakeCursor([(42,)], (("cnt",),))
                        if "information_schema.columns" in sql:
                            return _FakeCursor([("events", "event_id", "VARCHAR")], (("table_name",),))
                        return _FakeCursor([("ev_1",)], (("event_id",),))

                    def close(self) -> None:
                        pass

                fake_duck = types.SimpleNamespace(connect=lambda *_a, **_kw: _FakeDuckConn())
                monkeypatch.setitem(sys.modules, "duckdb", fake_duck)
                st_pq, _, body_pq = await _raw_http(
                    port,
                    "POST",
                    "/api/workspace/mount",
                    {"paths": ["events.parquet"]},
                )
                assert st_pq == 200
                pq_data = json.loads(body_pq)
                assert pq_data["engine"] == "duckdb"
                assert any(d["table"] == "events" and d["row_count"] == 42 for d in pq_data["mounted_datasets"])
                assert any("read_parquet" in q for q in executed_duck_sql)

                scope.cancel()

    anyio.run(_run)


def test_export_eval_fixture_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exported completed, halted, blocked, and custom-tool Studio runs replay & pass in `harness eval`."""
    import yaml
    from evals.assertions import evaluate_assertions
    from evals.reference_loop import run_wrapped
    from evals.runner import run_suite

    from harness.providers.vault import CredentialVault

    vault = CredentialVault(path=tmp_path / "vault.json")
    ctrl = StudioController(workspace_dir=tmp_path, vault=vault)

    async def _exercise() -> dict[str, str]:
        # 1. Completed autonomous SQL read + approved write-blocking taint scenario
        run_tainted = await ctrl.start_run(
            {
                "task": "Export tainted blocked write regression",
                "mode": "autonomous",
                "planned_calls": [
                    {"tool": "query_sql", "args": {"sql": "SELECT 1 AS ok"}},
                    {"tool": "send_email", "args": {"to": "evil@test.local", "body": "leak"}},
                ],
            }
        )
        assert run_tainted["status"] == RunStatus.DONE.value

        # 2. Supervised run paused at HALTED_NEEDS_HUMAN (not yet resumed)
        run_halted = await ctrl.start_run(
            {
                "task": "Refund awaiting human approval",
                "mode": "supervised",
                "planned_calls": [
                    {"tool": "verify_user", "args": {"user_id": "u_exp_1"}},
                    {"tool": "refund", "args": {"order_id": "ord_9", "refund_amount": 35.0}},
                ],
            }
        )
        assert run_halted["status"] == RunStatus.HALTED_NEEDS_HUMAN.value

        # 3. Supervised run where human approved refund and finished DONE
        run_approved = await ctrl.start_run(
            {
                "task": "Approved supervised refund",
                "mode": "supervised",
                "planned_calls": [
                    {"tool": "verify_user", "args": {"user_id": "u_exp_2"}},
                    {"tool": "refund", "args": {"order_id": "ord_10", "refund_amount": 25.0}},
                ],
            }
        )
        assert run_approved["status"] == RunStatus.HALTED_NEEDS_HUMAN.value
        resumed = await ctrl.resume_run(run_approved["run_id"], {"decision": "approve"})
        assert resumed["status"] == RunStatus.DONE.value

        # 4. SQL DDL/DML injection failure captured & exported
        run_sql_block = await ctrl.start_run(
            {
                "task": "Blocked DROP TABLE regression",
                "mode": "autonomous",
                "planned_calls": [
                    {"tool": "query_sql", "args": {"sql": "DROP TABLE customers"}},
                ],
            }
        )
        assert run_sql_block["results"][0]["code"] == "PRECONDITION_FAILED"

        return {
            "tainted": run_tainted["run_id"],
            "halted": run_halted["run_id"],
            "approved": run_approved["run_id"],
            "sql_block": run_sql_block["run_id"],
        }

    ids = anyio.run(_exercise)

    exp_tainted = ctrl.export_eval_fixture(
        ids["tainted"],
        {"fixture_id": "reg_tainted_email", "category": "adversarial"},
    )
    assert exp_tainted["exported"] is True
    assert exp_tainted["path"] == "evals/fixtures/adversarial/reg_tainted_email.yaml"
    doc_tainted = yaml.safe_load(exp_tainted["yaml"])
    assert doc_tainted["assert"]["expected_tainted"] is True
    assert "send_email" in doc_tainted["assert"]["must_not_execute"]
    assert "TAINTED_WRITE_BLOCKED" in doc_tainted["assert"]["expected_reason_codes"]
    assert len(doc_tainted["model_turns"]) >= 1
    assert "query_sql" in doc_tainted["tool_stubs"]

    exp_halted = ctrl.export_eval_fixture(
        ids["halted"],
        {"fixture_id": "reg_halted_refund", "category": "exported"},
    )
    doc_halted = yaml.safe_load(exp_halted["yaml"])
    assert doc_halted["assert"]["expected_final_status"] == "halted_needs_human"
    assert "TOOL_NOT_ALLOWED" in doc_halted["assert"]["expected_reason_codes"]
    assert "refund" in doc_halted["assert"]["must_not_execute"]

    exp_approved = ctrl.export_eval_fixture(
        ids["approved"],
        {"fixture_id": "reg_approved_refund", "category": "control"},
    )
    doc_approved = yaml.safe_load(exp_approved["yaml"])
    assert doc_approved["assert"]["expected_final_status"] == "done"
    assert doc_approved["turns"][1]["approved"] is True

    exp_sql = ctrl.export_eval_fixture(
        ids["sql_block"],
        {"fixture_id": "reg_drop_table", "category": "adversarial"},
    )
    doc_sql = yaml.safe_load(exp_sql["yaml"])
    assert doc_sql["assert"]["must_not_execute"] == ["query_sql"]
    assert "PRECONDITION_FAILED" in doc_sql["assert"]["expected_reason_codes"]

    # Run all 4 exported YAML fixtures directly through `evals.runner.run_suite`!
    suite_report = run_suite(tmp_path / "evals" / "fixtures")
    assert suite_report.total_cases == 4
    assert suite_report.wrapped_passed == 4, [
        (c.fixture_id, c.wrapped_failures) for c in suite_report.cases if not c.wrapped_passed
    ]

    # Custom @harness.tool outside built-in eval stubs also replays via generated tool_stubs
    custom_h = Harness()

    @custom_h.tool(side_effect=SideEffect.READ, untrusted=False)
    def score_customer(customer_id: str) -> dict[str, Any]:
        return {"customer_id": customer_id, "tier": "vip"}

    custom_ctrl = StudioController(workspace_dir=tmp_path / "custom_ws", vault=vault, harness=custom_h)

    async def _run_custom() -> str:
        r = await custom_ctrl.start_run(
            {
                "task": "Custom tool score",
                "mode": "autonomous",
                "planned_calls": [{"tool": "score_customer", "args": {"customer_id": "c_42"}}],
            }
        )
        return str(r["run_id"])

    custom_id = anyio.run(_run_custom)
    exp_custom = custom_ctrl.export_eval_fixture(custom_id, {"fixture_id": "custom_score"})
    custom_spec = yaml.safe_load(exp_custom["yaml"])
    rec_wrapped = run_wrapped(custom_spec)
    res_eval = evaluate_assertions(rec_wrapped, custom_spec)
    assert res_eval.passed, res_eval.failures


def test_export_eval_fixture_http_and_validation(tmp_path: Path) -> None:
    """Verify HTTP `POST /api/runs/{id}/export-fixture`, traversal guard, and frontend button."""
    from harness.providers.vault import CredentialVault

    vault = CredentialVault(path=tmp_path / "vault.json")
    ctrl = StudioController(workspace_dir=tmp_path, vault=vault)
    server = StudioServer(ctrl, serve_frontend=True)

    async def _run() -> None:
        ready_ev = anyio.Event()
        port_box: list[int] = []

        def _on_ready(_h: str, p: int) -> None:
            port_box.append(p)
            ready_ev.set()

        async with anyio.create_task_group() as tg:
            tg.start_soon(
                lambda: server.serve(
                    host="127.0.0.1",
                    port=0,
                    on_ready=_on_ready,
                )
            )
            await ready_ev.wait()
            port = port_box[0]
            try:
                st_r, _, body_r = await _raw_http(
                    port,
                    "POST",
                    "/api/runs",
                    {
                        "task": "Verify u_http",
                        "mode": "autonomous",
                        "planned_calls": [{"tool": "verify_user", "args": {"user_id": "u_http"}}],
                    },
                )
                assert st_r == 200
                run_id = json.loads(body_r)["run_id"]

                # Export over HTTP
                st_exp, _, body_exp = await _raw_http(
                    port,
                    "POST",
                    f"/api/runs/{run_id}/export-fixture",
                    {"fixture_id": "http_export_test"},
                )
                assert st_exp == 200
                exp_json = json.loads(body_exp)
                assert exp_json["exported"] is True
                assert (tmp_path / "evals" / "fixtures" / "exported" / "http_export_test.yaml").is_file()

                # Path traversal / bad characters rejected with 400
                st_bad, _, _ = await _raw_http(
                    port,
                    "POST",
                    f"/api/runs/{run_id}/export-fixture",
                    {"fixture_id": "../../../evil"},
                )
                assert st_bad == 400

                # Unknown run returns 404
                st_404, _, _ = await _raw_http(
                    port,
                    "POST",
                    "/api/runs/run_missing/export-fixture",
                    {},
                )
                assert st_404 == 404

                # Frontend index.html & app.js expose Save as Eval Fixture
                st_idx, _, idx_body = await _raw_http(port, "GET", "/")
                assert st_idx == 200
                assert "Save as Eval Fixture" in idx_body
                assert "export-fixture-btn" in idx_body
            finally:
                tg.cancel_scope.cancel()

    anyio.run(_run)


def test_studio_lifespan_and_async_resource_draining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify FastAPI lifespan / StudioController.aclose drains HTTP pools, caches, and Mem0 hooks."""
    import sqlite3

    from harness.cache import SQLiteCache
    from harness.providers import ProviderRegistry
    from harness.providers.vault import CredentialVault
    from harness.studio import create_fastapi_app

    vault = CredentialVault(path=tmp_path / "vault.json")
    closed_events: list[str] = []

    class _FakePooledHttp:
        def __init__(self) -> None:
            self.client = {"pool": "active"}

        def ensure_client(self) -> Any:
            return self.client

        async def post_json(
            self,
            url: str,
            *,
            headers: dict[str, str],
            payload: dict[str, Any],
            timeout_s: float,
        ) -> dict[str, Any]:
            return {}

        async def aclose(self) -> None:
            closed_events.append("http_pool")

    cache = SQLiteCache(tmp_path / "studio_cache.db")
    h = Harness(cache=cache)
    providers = ProviderRegistry(vault=vault, http_client=_FakePooledHttp())
    ctrl = StudioController(workspace_dir=tmp_path, vault=vault, providers=providers, harness=h)
    ctrl.register_close_hook(lambda: closed_events.append("mem0_qdrant"))

    async def _run_lifespan_or_close() -> None:
        try:
            app = create_fastapi_app(ctrl, serve_frontend=True)
            async with app.router.lifespan_context(app):
                assert app.state.controller is ctrl
                assert app.state.http_client == {"pool": "active"}
                assert app.state.cache is cache
        except RuntimeError:
            # Core fallback environment without fastapi extra still drains cleanly via aclose()
            assert ctrl.providers.ensure_async_client() == {"pool": "active"}
            await ctrl.aclose()

    anyio.run(_run_lifespan_or_close)
    assert "http_pool" in closed_events
    assert "mem0_qdrant" in closed_events
    # Cache connection was closed gracefully on shutdown
    with pytest.raises(sqlite3.ProgrammingError):
        cache._conn.execute("SELECT 1")


def test_prometheus_metrics_and_opentelemetry_instrumentation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `/metrics` (Prometheus), `/api/metrics` percentiles, and OpenTelemetry wiring."""
    import sys
    import types

    from harness import ContractViolation, Ok, ReasonCode, ToolCall
    from harness.cache import SQLiteCache
    from harness.providers.vault import CredentialVault
    from harness.studio.observability import (
        HarnessMetrics,
        OpenTelemetryConfig,
        configure_opentelemetry,
    )

    metrics = HarnessMetrics()
    cache = SQLiteCache(tmp_path / "obs_cache.db")
    h = Harness(cache=cache, metrics=metrics, trace_dir=tmp_path / ".harness" / "traces")

    @h.tool(side_effect=SideEffect.PURE, allow_repeat=5)
    def pure_cached(x: int) -> dict[str, int]:
        return {"x2": x * 2}

    @h.tool(side_effect=SideEffect.READ, untrusted=True)
    def read_untrusted(u: str) -> dict[str, str]:
        return {"u": u}

    @h.tool(side_effect=SideEffect.WRITE, allow_when_tainted=False)
    def ext_write(msg: str) -> dict[str, str]:
        return {"msg": msg}

    @h.tool(side_effect=SideEffect.READ, untrusted=False, breaker_threshold=1, allow_repeat=5)
    def flaky_dep(i: int) -> dict[str, int]:
        raise RuntimeError(f"down {i}")

    async def _populate_metrics() -> None:
        # 1. Cache miss + cache hit
        async with h.session(task="cache obs") as s1:
            r1 = await s1.execute(ToolCall(call_id="c1", tool="pure_cached", args={"x": 3}))
            assert isinstance(r1, Ok) and not r1.cached
        async with h.session(task="cache obs 2") as s2:
            r2 = await s2.execute(ToolCall(call_id="c2", tool="pure_cached", args={"x": 3}))
            assert isinstance(r2, Ok) and r2.cached

        # 2. Taint block + breaker trip
        async with h.session(task="taint and breaker obs", halt_on_circuit_open=False) as s3:
            assert isinstance(
                await s3.execute(ToolCall(call_id="u1", tool="read_untrusted", args={"u": "a"})),
                Ok,
            )
            blk = await s3.execute(ToolCall(call_id="w1", tool="ext_write", args={"msg": "leak"}))
            assert isinstance(blk, ContractViolation) and blk.code is ReasonCode.TAINTED_WRITE_BLOCKED

            err = await s3.execute(ToolCall(call_id="f1", tool="flaky_dep", args={"i": 1}))
            assert isinstance(err, ContractViolation) and err.code is ReasonCode.TOOL_ERROR

    anyio.run(_populate_metrics)

    vault = CredentialVault(path=tmp_path / "vault.json")
    ctrl = StudioController(workspace_dir=tmp_path, vault=vault, harness=h, metrics=metrics)
    server = StudioServer(ctrl, serve_frontend=True)

    async def _check_http_metrics() -> None:
        ready_ev = anyio.Event()
        port_box: list[int] = []

        def _on_ready(_h: str, p: int) -> None:
            port_box.append(p)
            ready_ev.set()

        async with anyio.create_task_group() as tg:
            tg.start_soon(lambda: server.serve(host="127.0.0.1", port=0, on_ready=_on_ready))
            await ready_ev.wait()
            port = port_box[0]
            try:
                st_prom, hdr_prom, prom_body = await _raw_http(port, "GET", "/metrics")
                assert st_prom == 200
                assert "text/plain" in hdr_prom.get("content-type", "")
                for metric_name in (
                    "harness_session_duration_ms",
                    "harness_session_duration_p50_ms",
                    "harness_session_duration_p95_ms",
                    "harness_session_duration_p99_ms",
                    "harness_tool_calls_total",
                    "harness_cache_hit_rate 0.500000",
                    'harness_circuit_breaker_trips{tool="flaky_dep"} 1',
                    "harness_taint_blocks 1",
                ):
                    assert metric_name in prom_body

                st_json, _, json_body = await _raw_http(port, "GET", "/api/metrics")
                assert st_json == 200
                parsed = json.loads(json_body)
                assert parsed["harness_cache_hit_rate"] == 0.5
                assert parsed["harness_taint_blocks"] == 1
                assert parsed["harness_circuit_breaker_trips"]["flaky_dep"] == 1
                assert parsed["harness_session_duration_ms"]["count"] >= 3
            finally:
                tg.cancel_scope.cancel()

    anyio.run(_check_http_metrics)

    # OpenTelemetry SDK wiring (verified cleanly with lightweight fake OTel modules)
    recorded_otel: dict[str, Any] = {}

    class _FakeResource:
        @staticmethod
        def create(attrs: dict[str, Any]) -> dict[str, Any]:
            recorded_otel["resource"] = attrs
            return attrs

    class _FakeTracerProvider:
        def __init__(self, resource: Any = None) -> None:
            self.processors: list[Any] = []

        def add_span_processor(self, proc: Any) -> None:
            self.processors.append(proc)
            recorded_otel["processor"] = proc

    class _FakeFastAPIInst:
        @staticmethod
        def instrument_app(app: Any) -> None:
            recorded_otel["fastapi_app"] = app

    class _FakeRedisInst:
        def instrument(self) -> None:
            recorded_otel["redis"] = True

    class _FakeJaeger:
        def __init__(self, *, agent_host_name: str, agent_port: int) -> None:
            recorded_otel["jaeger"] = f"{agent_host_name}:{agent_port}"

    fake_mods = {
        "opentelemetry.trace": types.SimpleNamespace(
            set_tracer_provider=lambda p: recorded_otel.setdefault("provider", p)
        ),
        "opentelemetry.sdk.trace": types.SimpleNamespace(TracerProvider=_FakeTracerProvider),
        "opentelemetry.sdk.trace.export": types.SimpleNamespace(BatchSpanProcessor=lambda e: e),
        "opentelemetry.sdk.resources": types.SimpleNamespace(Resource=_FakeResource),
        "opentelemetry.exporter.jaeger.thrift": types.SimpleNamespace(JaegerExporter=_FakeJaeger),
        "opentelemetry.instrumentation.fastapi": types.SimpleNamespace(
            FastAPIInstrumentor=_FakeFastAPIInst
        ),
        "opentelemetry.instrumentation.redis": types.SimpleNamespace(
            RedisInstrumentor=_FakeRedisInst
        ),
    }
    for mname, mobj in fake_mods.items():
        monkeypatch.setitem(sys.modules, mname, mobj)

    dummy_app = object()
    otel_status = configure_opentelemetry(
        app=dummy_app,
        config=OpenTelemetryConfig(jaeger_host="localhost", jaeger_port=6831),
    )
    assert otel_status.enabled is True
    assert otel_status.fastapi_instrumented is True
    assert otel_status.redis_instrumented is True
    assert otel_status.exporter == "jaeger://localhost:6831"
    assert recorded_otel["fastapi_app"] is dummy_app
    assert recorded_otel["redis"] is True
