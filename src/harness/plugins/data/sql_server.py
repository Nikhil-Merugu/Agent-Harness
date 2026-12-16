"""Guarded Read-Only SQL / DuckDB MCP Server (`SideEffect.READ`, `untrusted=True`)."""
from __future__ import annotations

import argparse
import contextlib
import importlib
import re
import sqlite3
from pathlib import Path
from typing import Any, Protocol

import anyio

from harness.adapters.mcp_proxy import MCPProxy, MCPProxyPolicy, MCPToolRule
from harness.core.models import Budgets, ContractViolation, ReasonCode, SideEffect, ToolCall
from harness.core.session import Harness

DEFAULT_SQL_LIMIT = 500
FORBIDDEN_SQL_KEYWORDS = frozenset(
    {
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "ATTACH",
        "DETACH",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "MERGE",
        "COPY",
        "EXPORT",
        "IMPORT",
        "VACUUM",
        "PRAGMA",
        "CALL",
        "GRANT",
        "REVOKE",
    }
)
_ALLOWED_LEADING = frozenset({"SELECT", "WITH", "EXPLAIN"})
FORBIDDEN_SQL_FUNCTIONS = frozenset(
    {
        "READ_CSV",
        "READ_CSV_AUTO",
        "READ_PARQUET",
        "READ_JSON",
        "READ_JSON_AUTO",
        "READ_JSON_OBJECTS",
        "READ_NDJSON",
        "READ_NDJSON_AUTO",
        "READ_NDJSON_OBJECTS",
        "READ_TEXT",
        "READ_BLOB",
        "PARQUET_SCAN",
        "CSV_SCAN",
        "JSON_SCAN",
        "GLOB",
        "LS",
        "SQLITE_SCAN",
        "SQLITE_ATTACH",
        "POSTGRES_SCAN",
        "MYSQL_SCAN",
        "ICEBERG_SCAN",
        "DELTA_SCAN",
        "HTTP_GET",
        "LOAD_EXTENSION",
        "INSTALL_EXTENSION",
    }
)
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_LIMIT_TAIL_RE = re.compile(r"\bLIMIT\s+\d+(?:\s+OFFSET\s+\d+)?\s*$", re.IGNORECASE)


def _strip_comments_and_strings(sql: str) -> tuple[str, list[str]]:
    """Strip SQL string literals & comments safely while detecting stray semicolons."""
    out: list[str] = []
    statements_seen_nonempty = 0
    current_has_tokens = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        # Line comment `-- ...`
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            while i < n and sql[i] != "\n":
                i += 1
            continue
        # Block comment `/* ... */`
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
            out.append(" ")
            continue
        # Quoted string or quoted identifier `'...'` or `"..."`
        if ch in ("'", '"'):
            current_has_tokens = True
            quote = ch
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        if ch == ";":
            if current_has_tokens:
                statements_seen_nonempty += 1
            current_has_tokens = False
            out.append(";")
            i += 1
            continue
        if not ch.isspace():
            current_has_tokens = True
        out.append(ch)
        i += 1

    if current_has_tokens:
        statements_seen_nonempty += 1

    cleaned = "".join(out)
    # Return non-empty semicolon-separated fragments for multi-statement guard
    parts = [p.strip() for p in cleaned.split(";") if p.strip()]
    if statements_seen_nonempty > 1 or len(parts) > 1:
        return cleaned, parts
    return cleaned, parts


def _sqlglot_validate(sql: str) -> str | None:
    """Optional deeper AST check when `sqlglot` (`agent-harness[mcp-data]`) is installed."""
    try:
        sqlglot = importlib.import_module("sqlglot")
        exp = sqlglot.exp
    except ImportError:
        return None

    try:
        parsed = sqlglot.parse(sql, read="duckdb")
    except Exception as exc:  # noqa: BLE001
        return f"SQL syntax parse failed: {exc}"
    if len(parsed) != 1 or parsed[0] is None:
        return "Exactly one SQL SELECT statement is permitted"

    root = parsed[0]
    allowed_roots = (exp.Select, exp.Union, exp.Subquery)
    if not isinstance(root, allowed_roots):
        return f"Read-only SQL connector rejects statement type {type(root).__name__}"

    forbidden_nodes = tuple(
        cls
        for cls in (
            getattr(exp, name, None)
            for name in ("Drop", "Delete", "Update", "Insert", "Alter", "Create", "Command")
        )
        if cls is not None
    )
    for node in root.walk():
        if forbidden_nodes and isinstance(node, forbidden_nodes):
            return f"Forbidden SQL AST node detected: {type(node).__name__}"
        if isinstance(node, exp.Func):
            fn_name = str(getattr(node, "name", "") or node.sql_name()).upper()
            if fn_name in FORBIDDEN_SQL_FUNCTIONS:
                return f"Forbidden external-access SQL function detected: {fn_name}"
    return None


def _strip_trailing_sql_trivia(sql: str) -> str:
    """Strip trailing whitespace, SQL comments (`--`, `/* */`), and semicolons safely."""
    last_code_end = 0
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            while i < n and sql[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            last_code_end = i
            continue
        if ch == ";":
            i += 1
            continue
        if not ch.isspace():
            last_code_end = i + 1
        i += 1
    return sql[:last_code_end]


def validate_readonly_sql(sql: str) -> str | None:
    """Validate that `sql` is a single read-only query; returns violation message or `None`."""
    if not sql or not sql.strip():
        return "SQL query must not be empty"

    stripped, parts = _strip_comments_and_strings(sql)
    if len(parts) != 1:
        return "Multiple SQL statements are forbidden in read-only connector"

    tokens = [tok.upper() for tok in _TOKEN_RE.findall(stripped)]
    if not tokens:
        return "SQL query contains no valid statement tokens"
    if tokens[0] not in _ALLOWED_LEADING:
        return f"Only SELECT queries are allowed, got leading keyword {tokens[0]!r}"
    if tokens[0] == "EXPLAIN" and (len(tokens) < 2 or tokens[1] not in {"SELECT", "WITH"}):
        return "EXPLAIN is only permitted on SELECT/WITH queries"

    for tok in tokens:
        if tok in FORBIDDEN_SQL_KEYWORDS:
            return f"Forbidden DDL/DML SQL keyword detected: {tok}"

    for fn_name in _CALL_RE.findall(stripped):
        upper_fn = fn_name.upper()
        if upper_fn in FORBIDDEN_SQL_FUNCTIONS:
            return f"Forbidden external-access SQL function detected: {upper_fn}"

    ast_err = _sqlglot_validate(sql)
    if ast_err is not None:
        return ast_err
    return None


def enforce_sql_limit(sql: str, *, default_limit: int = DEFAULT_SQL_LIMIT) -> str:
    """Strip trailing comments/semicolons and auto-append `LIMIT 500` when absent."""
    clean = _strip_trailing_sql_trivia(sql)
    if _LIMIT_TAIL_RE.search(clean):
        return clean
    return f"{clean} LIMIT {default_limit}"


def _sql_readonly_preflight(call: ToolCall, _state: dict[str, Any]) -> ContractViolation | None:
    raw_sql = str(call.args.get("sql", ""))
    err = validate_readonly_sql(raw_sql)
    if err is not None:
        return ContractViolation(
            code=ReasonCode.PRECONDITION_FAILED,
            tool=call.tool,
            message=err,
            hint="Use a single read-only SELECT query without DDL/DML statements.",
        )
    return None


class SqlDatabaseBackend(Protocol):
    def execute_readonly(self, sql: str) -> tuple[list[str], list[list[Any]]]: ...
    def list_schema(self) -> list[dict[str, Any]]: ...


class SQLiteSqlBackend:
    """Zero-dependency SQLite relational backend used by default or `.sqlite`/`.db` paths."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)

    def _connect(self) -> sqlite3.Connection:
        if self._db_path == ":memory:":
            return sqlite3.connect(":memory:")
        uri = Path(self._db_path).resolve().as_uri() + "?mode=ro"
        return sqlite3.connect(uri, uri=True)

    def execute_readonly(self, sql: str) -> tuple[list[str], list[list[Any]]]:
        with contextlib.closing(self._connect()) as conn:
            cur = conn.execute(sql)
            cols = [str(desc[0]) for desc in (cur.description or ())]
            rows = [list(row) for row in cur.fetchall()]
            return cols, rows

    def list_schema(self) -> list[dict[str, Any]]:
        with contextlib.closing(self._connect()) as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for (tbl_name,) in tables:
                col_rows = conn.execute(f'PRAGMA table_info("{tbl_name}")').fetchall()
                out.append(
                    {
                        "table": str(tbl_name),
                        "columns": [
                            {"name": str(r[1]), "type": str(r[2]), "notnull": bool(r[3])}
                            for r in col_rows
                        ],
                    }
                )
            return out


class DuckDBSqlBackend:
    """DuckDB relational backend (`agent-harness[mcp-data]`)."""

    def __init__(self, db_path: str | Path, *, read_only: bool = True) -> None:
        self._db_path = str(db_path)
        self._read_only = read_only

    @staticmethod
    def _load_duckdb() -> Any:
        try:
            duckdb = importlib.import_module("duckdb")
        except ImportError as exc:
            raise RuntimeError(
                "DuckDB SQL connector requires optional extra: pip install 'agent-harness[mcp-data]'"
            ) from exc
        return duckdb

    def execute_readonly(self, sql: str) -> tuple[list[str], list[list[Any]]]:
        duckdb = self._load_duckdb()
        ro = self._read_only and self._db_path != ":memory:"
        conn = duckdb.connect(self._db_path, read_only=ro)
        try:
            conn.execute("SET enable_external_access = false")
            cur = conn.execute(sql)
            cols = [str(desc[0]) for desc in (cur.description or ())]
            rows = [list(row) for row in cur.fetchall()]
            return cols, rows
        finally:
            conn.close()

    def list_schema(self) -> list[dict[str, Any]]:
        duckdb = self._load_duckdb()
        ro = self._read_only and self._db_path != ":memory:"
        conn = duckdb.connect(self._db_path, read_only=ro)
        try:
            rows = conn.execute(
                "SELECT table_name, column_name, data_type "
                "FROM information_schema.columns "
                "WHERE table_schema = 'main' "
                "ORDER BY table_name, ordinal_position"
            ).fetchall()
            grouped: dict[str, list[dict[str, Any]]] = {}
            for tbl, col, dtype in rows:
                grouped.setdefault(str(tbl), []).append(
                    {"name": str(col), "type": str(dtype), "notnull": False}
                )
            return [{"table": k, "columns": v} for k, v in grouped.items()]
        finally:
            conn.close()


class ReadOnlySqlConnector:
    """Guarded SQL connector tracking executed queries and enforcing read-only + LIMIT 500."""

    def __init__(
        self,
        backend: SqlDatabaseBackend,
        *,
        default_limit: int = DEFAULT_SQL_LIMIT,
    ) -> None:
        self.backend = backend
        self.default_limit = default_limit
        self.executed_queries: list[str] = []

    def query_sql(self, sql: str) -> dict[str, Any]:
        limited_sql = enforce_sql_limit(sql, default_limit=self.default_limit)
        self.executed_queries.append(limited_sql)
        cols, rows = self.backend.execute_readonly(limited_sql)
        return {
            "sql": limited_sql,
            "columns": cols,
            "rows": rows,
            "row_count": len(rows),
        }

    def inspect_schema(self) -> dict[str, Any]:
        tables = self.backend.list_schema()
        return {"tables": tables, "table_count": len(tables)}


def build_sql_harness(
    *,
    db_path: str | Path | None = None,
    engine: str = "sqlite",
    backend: SqlDatabaseBackend | None = None,
    budgets: Budgets | None = None,
    trace_dir: str | Path | None = None,
    default_limit: int = DEFAULT_SQL_LIMIT,
) -> tuple[Harness, ReadOnlySqlConnector]:
    """Build a `Harness` pre-wired with `query_sql` and `inspect_schema` (`READ`, `untrusted=True`)."""
    resolved_backend: SqlDatabaseBackend
    if backend is not None:
        resolved_backend = backend
    elif engine.lower().strip() == "duckdb" or (
        db_path is not None and str(db_path).lower().endswith(".duckdb")
    ):
        resolved_backend = DuckDBSqlBackend(db_path or ":memory:")
    else:
        resolved_backend = SQLiteSqlBackend(db_path or ":memory:")

    connector = ReadOnlySqlConnector(resolved_backend, default_limit=default_limit)
    h = Harness(budgets=budgets or Budgets(), trace_dir=trace_dir)

    @h.tool(
        name="query_sql",
        side_effect=SideEffect.READ,
        untrusted=True,
        pre_flight=[_sql_readonly_preflight],
    )
    def query_sql(sql: str) -> dict[str, Any]:
        """Execute a read-only SELECT query with automatic LIMIT 500 protection."""
        return connector.query_sql(sql)

    @h.tool(
        name="inspect_schema",
        side_effect=SideEffect.READ,
        untrusted=True,
    )
    def inspect_schema() -> dict[str, Any]:
        """List available database tables and columns."""
        return connector.inspect_schema()

    return h, connector


def build_sql_mcp_server(
    *,
    db_path: str | Path | None = None,
    engine: str = "sqlite",
    backend: SqlDatabaseBackend | None = None,
    budgets: Budgets | None = None,
    trace_dir: str | Path | None = None,
    run_id: str | None = None,
    use_mcp_sdk: bool = False,
) -> Any:
    """Return an `MCPProxy` (default) or `mcp>=2.0` `FastMCP`/`MCPServer` instance."""
    h, _ = build_sql_harness(
        db_path=db_path,
        engine=engine,
        backend=backend,
        budgets=budgets,
        trace_dir=trace_dir,
    )
    if use_mcp_sdk:
        try:
            fastmcp_mod = importlib.import_module("mcp.server.fastmcp")
        except ImportError as exc:
            raise RuntimeError(
                "MCPServer SDK builder requires optional extra: pip install 'agent-harness[mcp-data]'"
            ) from exc
        mcp_srv = fastmcp_mod.FastMCP("harness-sql-connector")
        session = h.session(run_id=run_id, task="sql-mcp-connector")
        register_tool = mcp_srv.tool()

        async def _query_sql(sql: str) -> dict[str, Any]:
            res = await session.execute(
                ToolCall(call_id="mcp_sql", tool="query_sql", args={"sql": sql})
            )
            if hasattr(res, "value"):
                return dict(res.value)
            raise RuntimeError(res.render() if hasattr(res, "render") else str(res))

        async def _inspect_schema() -> dict[str, Any]:
            res = await session.execute(
                ToolCall(call_id="mcp_schema", tool="inspect_schema", args={})
            )
            if hasattr(res, "value"):
                return dict(res.value)
            raise RuntimeError(res.render() if hasattr(res, "render") else str(res))

        register_tool(_query_sql)
        register_tool(_inspect_schema)
        return mcp_srv

    policy = MCPProxyPolicy(
        budgets=budgets or Budgets(),
        trace_dir=str(trace_dir) if trace_dir is not None else None,
        tools={
            "query_sql": MCPToolRule(side_effect=SideEffect.READ, untrusted=True),
            "inspect_schema": MCPToolRule(side_effect=SideEffect.READ, untrusted=True),
        },
    )
    return MCPProxy(harness=h, policy=policy, run_id=run_id, task="sql-mcp-connector")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run guarded Read-Only SQL/DuckDB MCP Server.")
    parser.add_argument("--db", default=":memory:", help="Path to SQLite or DuckDB database.")
    parser.add_argument("--engine", default="sqlite", choices=["sqlite", "duckdb"])
    parser.add_argument("--transport", default="stdio", choices=["stdio", "sse"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--trace-dir", default=None)
    args = parser.parse_args()

    proxy = build_sql_mcp_server(
        db_path=args.db,
        engine=args.engine,
        trace_dir=args.trace_dir,
    )

    async def _serve() -> None:
        if args.transport == "stdio":
            await proxy.serve_stdio()
        else:
            await proxy.serve_sse(host=args.host, port=args.port)

    anyio.run(_serve)


if __name__ == "__main__":
    main()
