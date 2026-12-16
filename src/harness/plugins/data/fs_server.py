"""Sandboxed Workspace Filesystem MCP Server (`read`/`search`/`list` untrusted; `write_draft` `./drafts/`)."""
from __future__ import annotations

import argparse
import importlib
import re
from pathlib import Path
from typing import Any

import anyio

from harness.adapters.mcp_proxy import MCPProxy, MCPProxyPolicy, MCPToolRule
from harness.core.models import Budgets, ContractViolation, ReasonCode, SideEffect, ToolCall
from harness.core.session import Harness

_DEFAULT_MAX_FILE_BYTES = 131_072
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def resolve_workspace_path(workspace_root: str | Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `workspace_root`, blocking `../` and absolute escapes."""
    if "\x00" in rel_path:
        raise ValueError("Null bytes are not permitted in workspace paths")
    normalized = rel_path.replace("\\", "/")
    if normalized.startswith(("//", "/")) or _WIN_DRIVE_RE.match(normalized):
        raise ValueError(f"Absolute paths are forbidden: {rel_path!r}")
    raw_p = Path(normalized)
    if raw_p.is_absolute():
        raise ValueError(f"Absolute paths are forbidden: {rel_path!r}")
    root = Path(workspace_root).resolve()
    candidate = (root / raw_p).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Path traversal outside workspace root is forbidden: {rel_path!r}")
    return candidate


def resolve_draft_path(workspace_root: str | Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `<workspace_root>/drafts/` for tainted draft writes."""
    candidate = resolve_workspace_path(workspace_root, rel_path)
    root = Path(workspace_root).resolve()
    drafts_root = (root / "drafts").resolve()
    if not candidate.is_relative_to(drafts_root) or candidate == drafts_root:
        raise ValueError(
            f"write_draft path {rel_path!r} must target a file inside './drafts/'"
        )
    return candidate


def _make_workspace_preflight(workspace_root: Path) -> Any:
    def _check(call: ToolCall, _state: dict[str, Any]) -> ContractViolation | None:
        rel = str(call.args.get("path", "."))
        try:
            resolve_workspace_path(workspace_root, rel)
        except ValueError as exc:
            return ContractViolation(
                code=ReasonCode.PRECONDITION_FAILED,
                tool=call.tool,
                message=str(exc),
                hint="Pass a relative path contained within the workspace root.",
            )
        return None

    return _check


def _make_draft_preflight(workspace_root: Path) -> Any:
    def _check(call: ToolCall, _state: dict[str, Any]) -> ContractViolation | None:
        rel = str(call.args.get("path", ""))
        try:
            resolve_draft_path(workspace_root, rel)
        except ValueError as exc:
            return ContractViolation(
                code=ReasonCode.PRECONDITION_FAILED,
                tool=call.tool,
                message=str(exc),
                hint="Write drafts only under './drafts/<filename>'.",
            )
        return None

    return _check


class WorkspaceFsConnector:
    """Sandboxed workspace filesystem connector with operation telemetry."""

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.reads: list[Path] = []
        self.writes: list[Path] = []

    def read_file(self, path: str) -> dict[str, Any]:
        target = resolve_workspace_path(self.workspace_root, path)
        self.reads.append(target)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        raw = target.read_bytes()
        if len(raw) > _DEFAULT_MAX_FILE_BYTES:
            raw = raw[:_DEFAULT_MAX_FILE_BYTES]
        text = raw.decode("utf-8", errors="replace")
        return {
            "path": str(target.relative_to(self.workspace_root).as_posix()),
            "content": text,
            "bytes": len(raw),
        }

    def list_dir(self, path: str = ".") -> dict[str, Any]:
        target = resolve_workspace_path(self.workspace_root, path)
        self.reads.append(target)
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        entries = [
            {"name": child.name, "type": "dir" if child.is_dir() else "file"}
            for child in sorted(target.iterdir(), key=lambda p: p.name)
        ]
        return {
            "path": str(target.relative_to(self.workspace_root).as_posix()),
            "entries": entries,
        }

    def search_text(self, pattern: str, path: str = ".") -> dict[str, Any]:
        target = resolve_workspace_path(self.workspace_root, path)
        self.reads.append(target)
        if not pattern:
            return {"pattern": pattern, "matches": []}

        matches: list[dict[str, Any]] = []
        candidates = [target] if target.is_file() else sorted(target.rglob("*"))
        for file_path in candidates:
            if not file_path.is_file():
                continue
            resolved = file_path.resolve()
            if not resolved.is_relative_to(self.workspace_root):
                continue
            text = resolved.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(text.splitlines(), start=1):
                if pattern in line:
                    matches.append(
                        {
                            "file": str(resolved.relative_to(self.workspace_root).as_posix()),
                            "line": idx,
                            "text": line[:200],
                        }
                    )
                    if len(matches) >= 100:
                        return {"pattern": pattern, "matches": matches}
        return {"pattern": pattern, "matches": matches}

    def write_draft(self, path: str, content: str) -> dict[str, Any]:
        target = resolve_draft_path(self.workspace_root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        self.writes.append(target)
        return {
            "path": str(target.relative_to(self.workspace_root).as_posix()),
            "written_bytes": len(content.encode("utf-8")),
        }


def build_fs_harness(
    *,
    workspace_root: str | Path = ".",
    budgets: Budgets | None = None,
    trace_dir: str | Path | None = None,
) -> tuple[Harness, WorkspaceFsConnector]:
    """Build a `Harness` pre-wired with sandboxed workspace filesystem tools."""
    root = Path(workspace_root).resolve()
    connector = WorkspaceFsConnector(root)
    h = Harness(budgets=budgets or Budgets(), trace_dir=trace_dir)
    ws_guard = _make_workspace_preflight(root)
    draft_guard = _make_draft_preflight(root)

    @h.tool(
        name="read_file",
        side_effect=SideEffect.READ,
        untrusted=True,
        pre_flight=[ws_guard],
    )
    def read_file(path: str) -> dict[str, Any]:
        """Read a UTF-8 file inside the workspace root."""
        return connector.read_file(path)

    @h.tool(
        name="list_dir",
        side_effect=SideEffect.READ,
        untrusted=True,
        pre_flight=[ws_guard],
    )
    def list_dir(path: str = ".") -> dict[str, Any]:
        """List directory entries inside the workspace root."""
        return connector.list_dir(path)

    @h.tool(
        name="search_text",
        side_effect=SideEffect.READ,
        untrusted=True,
        pre_flight=[ws_guard],
    )
    def search_text(pattern: str, path: str = ".") -> dict[str, Any]:
        """Search literal text across files inside the workspace root."""
        return connector.search_text(pattern, path)

    @h.tool(
        name="write_draft",
        side_effect=SideEffect.WRITE,
        allow_when_tainted=True,
        pre_flight=[draft_guard],
    )
    def write_draft(path: str, content: str) -> dict[str, Any]:
        """Write a draft file strictly inside `./drafts/`."""
        return connector.write_draft(path, content)

    return h, connector


def build_fs_mcp_server(
    *,
    workspace_root: str | Path = ".",
    budgets: Budgets | None = None,
    trace_dir: str | Path | None = None,
    run_id: str | None = None,
    use_mcp_sdk: bool = False,
) -> Any:
    """Return an `MCPProxy` (default) or `mcp>=2.0` `FastMCP`/`MCPServer` instance."""
    h, _ = build_fs_harness(
        workspace_root=workspace_root,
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
        mcp_srv = fastmcp_mod.FastMCP("harness-fs-connector")
        session = h.session(run_id=run_id, task="fs-mcp-connector")
        register_tool = mcp_srv.tool()

        async def _exec(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
            res = await session.execute(ToolCall(call_id=f"fs_{tool_name}", tool=tool_name, args=args))
            if hasattr(res, "value"):
                return dict(res.value)
            raise RuntimeError(res.render() if hasattr(res, "render") else str(res))

        async def read_file(path: str) -> dict[str, Any]:
            return await _exec("read_file", {"path": path})

        async def list_dir(path: str = ".") -> dict[str, Any]:
            return await _exec("list_dir", {"path": path})

        async def search_text(pattern: str, path: str = ".") -> dict[str, Any]:
            return await _exec("search_text", {"pattern": pattern, "path": path})

        async def write_draft(path: str, content: str) -> dict[str, Any]:
            return await _exec("write_draft", {"path": path, "content": content})

        for fn in (read_file, list_dir, search_text, write_draft):
            register_tool(fn)

        return mcp_srv

    policy = MCPProxyPolicy(
        budgets=budgets or Budgets(),
        trace_dir=str(trace_dir) if trace_dir is not None else None,
        tools={
            "read_file": MCPToolRule(side_effect=SideEffect.READ, untrusted=True),
            "list_dir": MCPToolRule(side_effect=SideEffect.READ, untrusted=True),
            "search_text": MCPToolRule(side_effect=SideEffect.READ, untrusted=True),
            "write_draft": MCPToolRule(side_effect=SideEffect.WRITE, allow_when_tainted=True),
        },
    )
    return MCPProxy(harness=h, policy=policy, run_id=run_id, task="fs-mcp-connector")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sandboxed Workspace Filesystem MCP Server.")
    parser.add_argument("--workspace", default=".", help="Workspace root directory.")
    parser.add_argument("--transport", default="stdio", choices=["stdio", "sse"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--trace-dir", default=None)
    args = parser.parse_args()

    proxy = build_fs_mcp_server(
        workspace_root=args.workspace,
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
