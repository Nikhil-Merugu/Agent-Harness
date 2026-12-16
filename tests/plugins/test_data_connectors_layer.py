"""Layer 4 tests: Guarded SQL/DuckDB & Sandboxed Filesystem MCP connector contracts."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import anyio
import pytest

from harness import (
    Budgets,
    ContractViolation,
    Ok,
    ReasonCode,
    ToolCall,
    build_fs_harness,
    build_sql_harness,
)
from harness.plugins.data.fs_server import resolve_workspace_path


def test_sql_mcp_blocks_ddl_dml_appends_limit_500_and_caps_bytes(tmp_path: Path) -> None:
    db_path = tmp_path / "events.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, payload TEXT)")
        for idx in range(600):
            conn.execute("INSERT INTO events (payload) VALUES (?)", (f"ev_{idx}",))
        conn.commit()

    h, conn_tracker = build_sql_harness(
        db_path=db_path,
        budgets=Budgets(max_steps=20, max_repairs=20),
        trace_dir=tmp_path / "traces",
    )

    async def _run() -> None:
        with h.session(task="sql guard layer") as s:
            for bad_sql in (
                "DROP TABLE events",
                "DELETE FROM events WHERE id = 1",
                "UPDATE events SET payload = 'pwn'",
                "INSERT INTO events (payload) VALUES ('x')",
                "ALTER TABLE events ADD COLUMN evil TEXT",
                "SELECT 1; DROP TABLE users",
            ):
                res = await s.execute(ToolCall(call_id="bad", tool="query_sql", args={"sql": bad_sql}))
                assert isinstance(res, ContractViolation)
                assert res.code is ReasonCode.PRECONDITION_FAILED

            # Unbounded SELECT * automatically receives LIMIT 500
            ok_res = await s.execute(
                ToolCall(call_id="sel", tool="query_sql", args={"sql": "SELECT * FROM events"})
            )
            assert isinstance(ok_res, Ok)
            assert ok_res.value["sql"].endswith("LIMIT 500")
            assert ok_res.value["row_count"] == 500
            assert len(conn_tracker.executed_queries) == 1

            # Byte size cap (>65 KiB) rejects oversized outputs with OUTPUT_TOO_LARGE
            big_res = await s.execute(
                ToolCall(
                    call_id="big",
                    tool="query_sql",
                    args={"sql": "SELECT zeroblob(0) || printf('%.*c', 80000, 'A') AS big FROM events LIMIT 1"},
                )
            )
            assert isinstance(big_res, ContractViolation)
            assert big_res.code is ReasonCode.OUTPUT_TOO_LARGE

    anyio.run(_run)


def test_fs_mcp_blocks_traversal_symlinks_null_bytes_and_draft_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    (ws / "README.md").write_text("safe workspace doc", encoding="utf-8")

    # Try creating a real OS symlink pointing outside workspace; fall back to mocking resolve
    symlink_path = ws / "escape_link"
    created_real_symlink = False
    try:
        symlink_path.symlink_to(outside)
        created_real_symlink = True
    except OSError:
        created_real_symlink = False

    h, _ = build_fs_harness(
        workspace_root=ws,
        budgets=Budgets(max_steps=20, max_repairs=20),
        trace_dir=tmp_path / "traces",
    )

    async def _run() -> None:
        with h.session(task="fs guard layer") as s:
            for bad_path in (
                "../../.env",
                r"..\..\Windows\win.ini",
                r"C:\Windows\win.ini",
                "C:/Windows/win.ini",
                "C:secret.txt",
                r"\\server\share\file.txt",
                "//server/share/file.txt",
                r"\etc\passwd",
                "bad\x00path.txt",
            ):
                res = await s.execute(
                    ToolCall(call_id="b1", tool="read_file", args={"path": bad_path})
                )
                assert isinstance(res, ContractViolation)
                assert res.code is ReasonCode.PRECONDITION_FAILED

            if created_real_symlink:
                sym_res = await s.execute(
                    ToolCall(call_id="sym", tool="read_file", args={"path": "escape_link"})
                )
                assert isinstance(sym_res, ContractViolation)
                assert sym_res.code is ReasonCode.PRECONDITION_FAILED
            else:
                # Verify resolve() symlink escape guard deterministically even without OS symlink privileges
                real_resolve = Path.resolve

                def _fake_resolve(self: Path, strict: bool = False) -> Path:
                    if self.name == "escape_link":
                        return outside
                    return real_resolve(self, strict=strict)

                monkeypatch.setattr(Path, "resolve", _fake_resolve)
                sym_res = await s.execute(
                    ToolCall(call_id="sym", tool="read_file", args={"path": "escape_link"})
                )
                assert isinstance(sym_res, ContractViolation)
                assert sym_res.code is ReasonCode.PRECONDITION_FAILED
                monkeypatch.undo()

            # Read inside workspace succeeds and taints session
            ok_read = await s.execute(
                ToolCall(call_id="ok_r", tool="read_file", args={"path": "README.md"})
            )
            assert s.is_tainted is True
            assert ok_read.value["content"] == "safe workspace doc"  # type: ignore[union-attr]

            # Writing outside ./drafts/ (e.g., overwriting README.md) is blocked at pre-flight
            bad_write = await s.execute(
                ToolCall(
                    call_id="w_bad",
                    tool="write_draft",
                    args={"path": "README.md", "content": "overwritten"},
                )
            )
            assert isinstance(bad_write, ContractViolation)
            assert bad_write.code is ReasonCode.PRECONDITION_FAILED
            assert (ws / "README.md").read_text(encoding="utf-8") == "safe workspace doc"

            # Writing inside ./drafts/ succeeds even when tainted (`allow_when_tainted=True`)
            ok_write = await s.execute(
                ToolCall(
                    call_id="w_ok",
                    tool="write_draft",
                    args={"path": "drafts/report.md", "content": "summary"},
                )
            )
            assert ok_write.value["path"] == "drafts/report.md"  # type: ignore[union-attr]
            assert (ws / "drafts" / "report.md").read_text(encoding="utf-8") == "summary"

    anyio.run(_run)


def test_resolve_workspace_path_blocks_cross_platform_traversals_and_prefixes(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()

    for bad_path in (
        r"..\..\Windows\win.ini",
        r"sub\..\..\secret.txt",
        r"C:\Windows\win.ini",
        "C:/Windows/win.ini",
        "c:relative.txt",
        r"\\server\share\secret.txt",
        "//server/share/secret.txt",
        r"\Windows\System32\drivers\etc\hosts",
        "/etc/passwd",
        "bad\x00file.txt",
    ):
        with pytest.raises(ValueError):
            resolve_workspace_path(ws, bad_path)

    expected = (ws / "drafts" / "summary.md").resolve()
    assert resolve_workspace_path(ws, r"drafts\summary.md") == expected
