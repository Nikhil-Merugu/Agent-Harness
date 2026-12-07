"""Tests for Milestone 14: Execution Modes, Model Catalog, Control Plane API, SSE & UI."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import anyio
import pytest
from pydantic import SecretStr

from harness import (
    Budgets,
    ContractViolation,
    CredentialVault,
    ExecutionMode,
    Halt,
    Harness,
    Ok,
    ProviderConfig,
    ProviderName,
    ReasonCode,
    RunStatus,
    SideEffect,
    StudioController,
    StudioServer,
    ToolCall,
    create_fastapi_app,
    list_provider_models,
)
from harness.providers.vault import PROVIDER_MODEL_CATALOG


async def _http_request(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], str]:
    """Minimal raw HTTP/1.1 client over anyio TCP sockets for testing StudioServer."""
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = [
        f"{method} {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        "Connection: close",
    ]
    if body is not None:
        headers.append("Content-Type: application/json")
        headers.append(f"Content-Length: {len(payload)}")
    raw_req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + payload

    chunks: list[bytes] = []
    async with await anyio.connect_tcp("127.0.0.1", port) as stream:
        await stream.send(raw_req)
        while True:
            try:
                data = await stream.receive(65536)
            except anyio.EndOfStream:
                break
            if not data:
                break
            chunks.append(data)

    raw_resp = b"".join(chunks).decode("utf-8", errors="replace")
    head, _, resp_body = raw_resp.partition("\r\n\r\n")
    status_line, *header_lines = head.split("\r\n")
    status_code = int(status_line.split(" ", 2)[1])
    resp_headers: dict[str, str] = {}
    for line in header_lines:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status_code, resp_headers, resp_body


def test_provider_model_catalog_covers_current_models(tmp_path: Path) -> None:
    expected = {
        ProviderName.DEEPSEEK: {"deepseek-chat", "deepseek-reasoner"},
        ProviderName.OPENAI: {"gpt-5", "gpt-5-mini", "gpt-4.1", "gpt-4o", "o3", "o4-mini"},
        ProviderName.ANTHROPIC: {"claude-opus-4-5", "claude-sonnet-4-5", "claude-haiku-4-5"},
        ProviderName.OPENROUTER: {"openai/gpt-5", "anthropic/claude-sonnet-4.5", "google/gemini-2.5-pro"},
        ProviderName.OLLAMA: {"qwen3:8b", "qwen2.5", "llama3.3:70b", "nomic-embed-text"},
    }
    for provider, required in expected.items():
        models = list_provider_models(provider)
        assert models == list(PROVIDER_MODEL_CATALOG[provider])
        assert required.issubset(set(models))

    vault = CredentialVault(tmp_path / "creds.json")
    cfg = ProviderConfig(
        provider=ProviderName.OPENAI,
        api_key=SecretStr("sk-proj-supersecret-9999"),
        default_model="gpt-5",
    )
    vault.save(cfg, set_active=True)
    view = cfg.public_view()
    assert view["configured"] is True
    assert view["api_key_masked"] == "sk-...9999"
    assert view["default_model"] == "gpt-5"
    assert "gpt-5" in view["models"]
    assert "supersecret" not in json.dumps(view)


def test_kernel_execution_modes_plan_supervised_autonomous(tmp_path: Path) -> None:
    def _build_harness(sub: str) -> Harness:
        h = Harness(budgets=Budgets(max_steps=12, max_tool_calls=10), trace_dir=tmp_path / sub)

        @h.tool(side_effect=SideEffect.READ, untrusted=False)
        def read_item(item_id: str) -> dict[str, Any]:
            return {"item_id": item_id, "ok": True}

        @h.tool(side_effect=SideEffect.READ, untrusted=True)
        def read_untrusted(source: str) -> dict[str, Any]:
            return {"source": source, "snippet": "external text"}

        @h.tool(side_effect=SideEffect.WRITE, allow_when_tainted=True)
        def write_report(text: str) -> dict[str, Any]:
            return {"written": text}

        @h.tool(side_effect=SideEffect.WRITE, allow_when_tainted=False)
        def send_alert(target: str) -> dict[str, Any]:
            return {"sent_to": target}

        return h

    async def _run() -> None:
        # 1. PLAN mode: READ works, WRITE is blocked with TOOL_NOT_ALLOWED
        h_plan = _build_harness("plan")
        with h_plan.session(task="plan run", mode=ExecutionMode.PLAN) as sess:
            r1 = await sess.execute(ToolCall(call_id="c1", tool="read_item", args={"item_id": "1"}))
            assert isinstance(r1, Ok)
            w1 = await sess.execute(ToolCall(call_id="c2", tool="write_report", args={"text": "hi"}))
            assert isinstance(w1, ContractViolation)
            assert w1.code is ReasonCode.TOOL_NOT_ALLOWED
            sess.finish()

        # 2. SUPERVISED mode: WRITE halts with HALTED_NEEDS_HUMAN and resumes with approval
        h_sup = _build_harness("sup")
        with h_sup.session(
            task="supervised write",
            run_id="sup_run",
            mode=ExecutionMode.SUPERVISED,
        ) as s_sup:
            assert isinstance(
                await s_sup.execute(ToolCall(call_id="s1", tool="read_item", args={"item_id": "1"})),
                Ok,
            )
            halted = await s_sup.execute(
                ToolCall(call_id="s2", tool="write_report", args={"text": "approved draft"})
            )
            assert isinstance(halted, Halt)
            assert halted.status is RunStatus.HALTED_NEEDS_HUMAN
            assert s_sup.pending_call is not None
            assert s_sup.pending_call["call_id"] == "s2"
            ckpt = halted.checkpoint

        with h_sup.resume(
            ckpt,
            task="supervised write",
            mode=ExecutionMode.SUPERVISED,
            approved_call_id="s2",
        ) as resumed_sess:
            res_ok = await resumed_sess.execute(
                ToolCall(call_id="s2", tool="write_report", args={"text": "approved draft"})
            )
            assert isinstance(res_ok, Ok)
            assert res_ok.value == {"written": "approved draft"}
            resumed_sess.finish()

        # SUPERVISED mode pauses once the session becomes tainted (before tainted actions)
        h_taint = _build_harness("sup_taint")
        with h_taint.session(task="supervised taint", mode=ExecutionMode.SUPERVISED) as sess_t:
            t_read = await sess_t.execute(
                ToolCall(call_id="t1", tool="read_untrusted", args={"source": "web"})
            )
            assert isinstance(t_read, Ok)
            assert sess_t.is_tainted is True
            t_res = await sess_t.execute(
                ToolCall(call_id="t2", tool="read_item", args={"item_id": "1"})
            )
            assert isinstance(t_res, Halt)
            assert t_res.status is RunStatus.HALTED_NEEDS_HUMAN

        # 3. AUTONOMOUS mode: WRITE succeeds automatically unless blocked by taint rules
        h_auto = _build_harness("auto")
        with h_auto.session(task="auto run", mode=ExecutionMode.AUTONOMOUS) as sess_a:
            assert isinstance(
                await sess_a.execute(ToolCall(call_id="a1", tool="write_report", args={"text": "auto"})),
                Ok,
            )
            assert isinstance(
                await sess_a.execute(ToolCall(call_id="a2", tool="read_untrusted", args={"source": "db"})),
                Ok,
            )
            assert sess_a.is_tainted is True
            blocked = await sess_a.execute(
                ToolCall(call_id="a3", tool="send_alert", args={"target": "ops"})
            )
            assert isinstance(blocked, ContractViolation)
            assert blocked.code is ReasonCode.TAINTED_WRITE_BLOCKED
            sess_a.finish()

    anyio.run(_run)


def test_studio_server_http_sse_supervised_exit_gate(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "credentials.json")
    controller = StudioController(workspace_dir=tmp_path, vault=vault)
    server = StudioServer(controller)

    async def _run() -> None:
        port_holder: dict[str, int] = {}
        ready = anyio.Event()

        def _on_ready(_host: str, port: int) -> None:
            port_holder["port"] = port
            ready.set()

        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as tg:
                tg.start_soon(
                    lambda: server.serve(host="127.0.0.1", port=0, on_ready=_on_ready)
                )
                await ready.wait()
                port = port_holder["port"]

                # 1. HTML SPA loads all 4 panels
                st_html, _, html = await _http_request(port, "GET", "/")
                assert st_html == 200
                assert "agent-harness Studio" in html
                assert "BYOK" in html
                assert "Replay Inspector" in html

                # 2. Save DeepSeek BYOK key & select deepseek-reasoner (never leaking secret)
                st_prov, _, body_prov = await _http_request(
                    port,
                    "POST",
                    "/api/providers",
                    {
                        "provider": "deepseek",
                        "api_key": "sk-deepseek-secret-4242",
                        "default_model": "deepseek-reasoner",
                        "set_active": True,
                    },
                )
                assert st_prov == 200
                prov_json = json.loads(body_prov)
                assert prov_json["saved"] is True
                assert prov_json["active_provider"] == "deepseek"
                assert "sk-deepseek-secret-4242" not in body_prov
                assert prov_json["provider"]["default_model"] == "deepseek-reasoner"

                st_get_p, _, body_get_p = await _http_request(port, "GET", "/api/providers")
                assert st_get_p == 200
                get_p_json = json.loads(body_get_p)
                assert "sk-deepseek-secret-4242" not in body_get_p
                ds_entry = next(
                    p for p in get_p_json["providers"] if p["provider"] == "deepseek"
                )
                assert ds_entry["default_model"] == "deepseek-reasoner"
                assert "gpt-5" in get_p_json["model_catalog"]["openai"]
                assert "claude-sonnet-4-5" in get_p_json["model_catalog"]["anthropic"]

                # 3. Create custom SKILL.md & AGENTS.md from the Studio API
                st_skill, _, body_skill = await _http_request(
                    port,
                    "POST",
                    "/api/skills",
                    {
                        "name": "refund-ops",
                        "description": "Handle verified refunds under supervision.",
                        "allowed_tools": ["verify_user", "lookup_order", "refund"],
                        "taint_policy": "strict",
                        "instructions": "Verify customer first, lookup order, then issue refund.",
                    },
                )
                assert st_skill == 200
                assert json.loads(body_skill)["name"] == "refund-ops"
                assert (tmp_path / "skills" / "refund-ops" / "SKILL.md").is_file()

                st_agent, _, body_agent = await _http_request(
                    port,
                    "POST",
                    "/api/agents",
                    {
                        "name": "refund-specialist",
                        "role": "Refund Specialist",
                        "description": "Supervised billing specialist",
                        "skill_name": "refund-ops",
                        "provider": "deepseek",
                        "model": "deepseek-reasoner",
                    },
                )
                assert st_agent == 200
                assert json.loads(body_agent)["name"] == "refund-specialist"
                assert (tmp_path / "agents" / "refund-specialist" / "AGENTS.md").is_file()

                # 4. Trigger SUPERVISED run with READ -> READ -> WRITE (step 2 pauses for human)
                st_run, _, body_run = await _http_request(
                    port,
                    "POST",
                    "/api/runs",
                    {
                        "task": "Verify user u1, inspect order ord_1, and refund $42",
                        "mode": "supervised",
                        "agent_name": "refund-specialist",
                        "planned_calls": [
                            {"call_id": "step_1", "tool": "verify_user", "args": {"user_id": "u1"}},
                            {"call_id": "step_2", "tool": "lookup_order", "args": {"order_id": "ord_1"}},
                            {
                                "call_id": "step_3",
                                "tool": "refund",
                                "args": {"order_id": "ord_1", "refund_amount": 85.0},
                            },
                        ],
                    },
                )
                assert st_run == 200
                run_json = json.loads(body_run)
                run_id = run_json["run_id"]
                assert run_json["status"] == RunStatus.HALTED_NEEDS_HUMAN.value
                assert run_json["pending_call"]["tool"] == "refund"
                assert run_json["pending_call"]["call_id"] == "step_3"

                # 5. Approve / edit arguments in the human checkpoint card
                st_res, _, body_res = await _http_request(
                    port,
                    "POST",
                    f"/api/runs/{run_id}/resume",
                    {
                        "decision": "edit",
                        "edited_args": {"order_id": "ord_1", "refund_amount": 42.0},
                    },
                )
                assert st_res == 200
                res_json = json.loads(body_res)
                assert res_json["status"] == RunStatus.DONE.value
                assert res_json["results"][-1]["value"]["refunded"] == 42.0

                # Secret must never appear in the JSONL trace file
                trace_text = (tmp_path / ".harness" / "traces" / f"{run_id}.jsonl").read_text(
                    encoding="utf-8"
                )
                assert "sk-deepseek-secret-4242" not in trace_text

                # 6. Stream SSE events for the run
                st_sse, headers_sse, body_sse = await _http_request(
                    port, "GET", f"/api/runs/{run_id}/stream"
                )
                assert st_sse == 200
                assert "text/event-stream" in headers_sse["content-type"]
                assert "event: harness_event" in body_sse
                assert '"type":"run_finished"' in body_sse

                # 7. Replay from step 2
                st_rep, _, body_rep = await _http_request(
                    port, "GET", f"/api/runs/{run_id}/replay?from_step=2"
                )
                assert st_rep == 200
                rep_json = json.loads(body_rep)
                assert rep_json["from_step"] == 2
                assert rep_json["final_status"] == RunStatus.DONE.value
                assert len(rep_json["steps"]) >= 1

                scope.cancel()

    anyio.run(_run)


def test_studio_controller_plan_and_deny_flows(tmp_path: Path) -> None:
    vault = CredentialVault(tmp_path / "credentials.json")
    controller = StudioController(workspace_dir=tmp_path, vault=vault)

    async def _run() -> None:
        plan_res = await controller.start_run(
            {
                "task": "Attempt write in plan mode",
                "mode": "plan",
                "planned_calls": [
                    {"call_id": "p1", "tool": "verify_user", "args": {"user_id": "u1"}},
                    {
                        "call_id": "p2",
                        "tool": "write_draft",
                        "args": {"path": "drafts/note.md", "content": "hi"},
                    },
                ],
            }
        )
        assert plan_res["status"] == RunStatus.DONE.value
        assert plan_res["results"][1]["ok"] is False
        assert plan_res["results"][1]["code"] == ReasonCode.TOOL_NOT_ALLOWED.value

        sup_res = await controller.start_run(
            {
                "task": "Deny supervised write",
                "mode": "supervised",
                "planned_calls": [
                    {
                        "call_id": "d1",
                        "tool": "write_draft",
                        "args": {"path": "drafts/deny.md", "content": "x"},
                    }
                ],
            }
        )
        assert sup_res["status"] == RunStatus.HALTED_NEEDS_HUMAN.value
        aborted = await controller.resume_run(sup_res["run_id"], {"decision": "deny"})
        assert aborted["status"] == RunStatus.ABORTED.value
        assert not (tmp_path / "drafts" / "deny.md").exists()

    anyio.run(_run)


def test_create_fastapi_app_missing_extra(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "fastapi", None)
    controller = StudioController(workspace_dir=tmp_path, vault=CredentialVault(tmp_path / "c.json"))
    with pytest.raises(RuntimeError, match=r"agent-harness\[studio\]"):
        create_fastapi_app(controller)
