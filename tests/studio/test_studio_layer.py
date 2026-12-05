"""Layer 6 tests: BYOK secret redaction, execution modes, and SSE disconnect/reconnect resilience."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import anyio

from harness import CredentialVault, StudioController, StudioServer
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
