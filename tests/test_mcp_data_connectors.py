from __future__ import annotations

import sqlite3
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from harness import (
    Budgets,
    ReasonCode,
    SubprocessMCPUpstream,
    build_fs_mcp_server,
    build_sql_mcp_server,
)
from harness.plugins.data.sql_server import (
    DuckDBSqlBackend,
    enforce_sql_limit,
    validate_readonly_sql,
)


def _seed_sqlite_db(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, total REAL)")
        conn.execute("INSERT INTO users VALUES (1, 'Alice'), (2, 'DROP TABLE literal')")
        conn.execute("INSERT INTO orders VALUES (10, 1, 120.5), (11, 2, 45.0)")
        conn.commit()


@pytest.mark.anyio
async def test_sql_connector_guards_ddl_dml_appends_limit_500_and_taints(tmp_path: Path) -> None:
    db_path = tmp_path / "analytics.db"
    _seed_sqlite_db(db_path)

    proxy = build_sql_mcp_server(db_path=db_path, budgets=Budgets(max_repairs=20))
    try:
        listed = await proxy.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert listed is not None
        assert [t["name"] for t in listed["result"]["tools"]] == ["inspect_schema", "query_sql"]

        # Schema inspection works and taints session (`READ`, `untrusted=True`)
        schema_resp = await proxy.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "inspect_schema", "arguments": {}},
            }
        )
        assert schema_resp is not None and not schema_resp["result"]["isError"]
        assert schema_resp["result"]["_meta"]["harness"]["is_tainted"] is True
        assert schema_resp["result"]["structuredContent"]["table_count"] == 2

        # Valid SELECT query executes and auto-appends LIMIT 500
        ok_sql = await proxy.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "query_sql", "arguments": {"sql": "SELECT id, name FROM users;"}},
            }
        )
        assert ok_sql is not None and not ok_sql["result"]["isError"]
        structured = ok_sql["result"]["structuredContent"]
        assert structured["sql"].endswith("LIMIT 500")
        assert structured["row_count"] == 2

        # Existing LIMIT is preserved rather than duplicated
        assert enforce_sql_limit("SELECT id FROM users LIMIT 1") == "SELECT id FROM users LIMIT 1"

        # DDL / DML / ATTACH / stacked statements MUST fail with PRECONDITION_FAILED
        dangerous_queries = [
            "DROP TABLE users",
            "DELETE FROM users WHERE id = 1",
            "UPDATE orders SET total = 0",
            "INSERT INTO users VALUES (3, 'Mallory')",
            "ALTER TABLE users ADD COLUMN role TEXT",
            "ATTACH DATABASE '/tmp/pwn.db' AS pwn",
            "SELECT * FROM users; DROP TABLE users",
            "/* bypass */ DROP TABLE orders",
        ]
        for idx, bad_sql in enumerate(dangerous_queries, start=10):
            resp = await proxy.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {"name": "query_sql", "arguments": {"sql": bad_sql}},
                }
            )
            assert resp is not None
            assert resp["result"]["isError"] is True
            assert (
                resp["result"]["_meta"]["harness"]["reason_code"]
                == ReasonCode.PRECONDITION_FAILED.value
            )

        # String literal containing 'DROP TABLE' is still allowed inside SELECT
        assert validate_readonly_sql("SELECT id FROM users WHERE name = 'DROP TABLE literal'") is None
    finally:
        await proxy.aclose()

    # Verify DB rows remained completely untouched
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone() == (2,)
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone() == (2,)

    # Missing duckdb extra gives explicit installation guidance
    with pytest.raises(RuntimeError, match="agent-harness\\[mcp-data\\]"):
        DuckDBSqlBackend(tmp_path / "missing.duckdb").list_schema()


def test_sql_limit_strips_trailing_comments_and_blocks_duckdb_external_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Trailing comments/semicolons cannot hide or forge LIMIT
    assert enforce_sql_limit("SELECT * FROM orders -- note") == "SELECT * FROM orders LIMIT 500"
    assert (
        enforce_sql_limit("SELECT * FROM orders -- LIMIT 1")
        == "SELECT * FROM orders LIMIT 500"
    )
    assert (
        enforce_sql_limit("SELECT * FROM orders; -- trailing\n")
        == "SELECT * FROM orders LIMIT 500"
    )
    assert (
        enforce_sql_limit("SELECT * FROM orders /* LIMIT 1 */")
        == "SELECT * FROM orders LIMIT 500"
    )
    assert (
        enforce_sql_limit("SELECT '-- keep' FROM orders")
        == "SELECT '-- keep' FROM orders LIMIT 500"
    )
    assert enforce_sql_limit("SELECT id FROM users LIMIT 1 -- keep") == "SELECT id FROM users LIMIT 1"

    # DuckDB file/external reader table functions are rejected by validate_readonly_sql
    for bad_query in (
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_text('/etc/shadow')",
        "SELECT * FROM read_parquet('secret.parquet')",
        "SELECT * FROM glob('/*')",
        "SELECT * FROM sqlite_scan('/tmp/other.db', 'users')",
    ):
        err = validate_readonly_sql(bad_query)
        assert err is not None

    # DuckDBSqlBackend disables external access on every query connection
    executed: list[str] = []

    class _FakeCursor:
        description = (("ok",),)

        def fetchall(self) -> list[tuple[Any, ...]]:
            return [(1,)]

    class _FakeDuckConn:
        def execute(self, sql: str) -> _FakeCursor:
            executed.append(sql)
            return _FakeCursor()

        def close(self) -> None:
            pass

    fake_duck = types.SimpleNamespace(connect=lambda *_a, **_kw: _FakeDuckConn())
    monkeypatch.setitem(sys.modules, "duckdb", fake_duck)
    cols, rows = DuckDBSqlBackend(tmp_path / "ro.duckdb").execute_readonly("SELECT 1 AS ok")
    assert cols == ["ok"]
    assert rows == [[1]]
    assert executed[0] == "SET enable_external_access = false"
    assert executed[1] == "SELECT 1 AS ok"


@pytest.mark.anyio
async def test_fs_connector_blocks_path_traversal_and_scopes_tainted_drafts(tmp_path: Path) -> None:
    outer_env = tmp_path / ".env"
    outer_env.write_text("TOP_SECRET=do_not_read\n", encoding="utf-8")

    workspace = tmp_path / "project" / "ws"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("hello world\nneedle line\n", encoding="utf-8")

    proxy = build_fs_mcp_server(workspace_root=workspace, budgets=Budgets(max_repairs=20))
    try:
        listed = await proxy.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert listed is not None
        assert [t["name"] for t in listed["result"]["tools"]] == [
            "list_dir",
            "read_file",
            "search_text",
            "write_draft",
        ]

        # Reading workspace file succeeds and taints session
        read_ok = await proxy.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "read_file", "arguments": {"path": "notes.txt"}},
            }
        )
        assert read_ok is not None and not read_ok["result"]["isError"]
        assert "needle line" in read_ok["result"]["structuredContent"]["content"]
        assert read_ok["result"]["_meta"]["harness"]["is_tainted"] is True

        # Path traversal & absolute paths are blocked with PRECONDITION_FAILED
        for idx, bad_path in enumerate(
            ["../../.env", "../.env", "/etc/passwd", str(outer_env)],
            start=10,
        ):
            blocked_read = await proxy.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {"name": "read_file", "arguments": {"path": bad_path}},
                }
            )
            assert blocked_read is not None
            assert blocked_read["result"]["isError"] is True
            assert (
                blocked_read["result"]["_meta"]["harness"]["reason_code"]
                == ReasonCode.PRECONDITION_FAILED.value
            )

        # Even while tainted, `write_draft` succeeds ONLY inside `./drafts/`
        draft_ok = await proxy.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "write_draft",
                    "arguments": {"path": "./drafts/summary.md", "content": "# Summary\nOK"},
                },
            }
        )
        assert draft_ok is not None and not draft_ok["result"]["isError"]
        assert (workspace / "drafts" / "summary.md").read_text(encoding="utf-8") == "# Summary\nOK"

        # Writing outside `./drafts/` (even inside workspace or via ../) fails PRECONDITION_FAILED
        for idx, bad_write in enumerate(["notes.txt", "../outside.md", "drafts/../../pwn.txt"], 30):
            blocked_write = await proxy.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {
                        "name": "write_draft",
                        "arguments": {"path": bad_write, "content": "x"},
                    },
                }
            )
            assert blocked_write is not None
            assert blocked_write["result"]["isError"] is True
            assert (
                blocked_write["result"]["_meta"]["harness"]["reason_code"]
                == ReasonCode.PRECONDITION_FAILED.value
            )
    finally:
        await proxy.aclose()


@pytest.mark.anyio
async def test_mcp_client_exit_gate_over_stdio_for_sql_and_fs_servers(tmp_path: Path) -> None:
    """Exit Gate (M12): MCP stdio client hits PRECONDITION_FAILED on DROP TABLE & ../../.env."""
    db_path = tmp_path / "stdio.db"
    _seed_sqlite_db(db_path)

    ws = tmp_path / "deep" / "ws"
    ws.mkdir(parents=True)
    (ws / "readme.md").write_text("safe\n", encoding="utf-8", newline="\n")
    (tmp_path / ".env").write_text("SECRET=123\n", encoding="utf-8")

    sql_client = SubprocessMCPUpstream(
        [sys.executable, "-m", "harness.cli.main", "mcp-sql", "--db", str(db_path)]
    )
    try:
        tools = await sql_client.list_tools()
        assert {t.name for t in tools} == {"inspect_schema", "query_sql"}
        res = await sql_client.call_tool("query_sql", {"sql": "SELECT name FROM users"})
        assert res["sql"].endswith("LIMIT 500")
        with pytest.raises(RuntimeError, match="PRECONDITION_FAILED"):
            await sql_client.call_tool("query_sql", {"sql": "DROP TABLE users"})
    finally:
        await sql_client.close()

    fs_client = SubprocessMCPUpstream(
        [sys.executable, "-m", "harness.cli.main", "mcp-fs", "--workspace", str(ws)]
    )
    try:
        fs_tools = await fs_client.list_tools()
        assert {t.name for t in fs_tools} == {"list_dir", "read_file", "search_text", "write_draft"}
        ok_read = await fs_client.call_tool("read_file", {"path": "readme.md"})
        assert ok_read["content"] == "safe\n"
        with pytest.raises(RuntimeError, match="PRECONDITION_FAILED"):
            await fs_client.call_tool("read_file", {"path": "../../.env"})
    finally:
        await fs_client.close()
