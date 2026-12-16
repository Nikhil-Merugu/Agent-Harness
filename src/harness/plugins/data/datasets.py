"""Workspace file, folder, and dataset (CSV/Parquet/DuckDB/SQLite) mounter for MCP/Studio."""
from __future__ import annotations

import base64
import contextlib
import csv
import importlib
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from harness.plugins.data.fs_server import WorkspaceFsConnector, resolve_workspace_path
from harness.plugins.data.sql_server import (
    DuckDBSqlBackend,
    ReadOnlySqlConnector,
    SqlDatabaseBackend,
    SQLiteSqlBackend,
)

_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_.+-])@([A-Za-z0-9_./\\-]+)")
_DATASET_EXTS = frozenset({".csv", ".parquet", ".duckdb", ".sqlite", ".db"})


def extract_at_mentions(text: str) -> list[str]:
    """Extract `@path/to/file` mentions from chat prompts without matching emails."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in _MENTION_RE.findall(text or ""):
        clean = raw.rstrip(".,;:!?)]}\"'")
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _safe_table_name(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_").lower()
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}" if cleaned else "dataset"
    return cleaned


def _infer_sqlite_value(raw: str | None) -> tuple[str, Any]:
    if raw is None or raw == "":
        return "TEXT", None
    s = raw.strip()
    if re.fullmatch(r"-?[0-9]+", s):
        return "INTEGER", int(s)
    if re.fullmatch(r"-?(?:[0-9]+\.[0-9]*|\.[0-9]+)", s):
        return "REAL", float(s)
    return "TEXT", raw


def _sqlite_table_row_count(db_path: Path, table_name: str) -> int:
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
        return int(row[0]) if row else 0


def _ensure_default_sqlite_db(db_path: Path) -> None:
    if db_path.is_file():
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS orders (order_id TEXT PRIMARY KEY, customer TEXT, total REAL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS customers (user_id TEXT PRIMARY KEY, name TEXT, tier TEXT)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO orders VALUES ('ord_1', 'alice', 120.0), ('ord_2', 'bob', 45.5)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO customers VALUES ('u_42', 'Alice', 'pro'), ('u_99', 'Bob', 'free')"
        )
        conn.commit()


class WorkspaceDatasetManager:
    """Mounts workspace files, folders, CSV, Parquet, DuckDB & SQLite cleanly into SQL/FS connectors."""

    def __init__(self, workspace_dir: str | Path) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.harness_dir = self.workspace_dir / ".harness"
        self.sqlite_path = self.harness_dir / "studio_datasets.sqlite"
        self.duckdb_path = self.harness_dir / "studio_datasets.duckdb"
        self.fs_connector = WorkspaceFsConnector(self.workspace_dir)

        _ensure_default_sqlite_db(self.sqlite_path)
        self._active_engine: str = "sqlite"
        self._active_db_path: Path = self.sqlite_path
        self.sql_connector = ReadOnlySqlConnector(SQLiteSqlBackend(self.sqlite_path))
        self._mounted_datasets: dict[str, dict[str, Any]] = {}
        self._mounted_files: dict[str, dict[str, Any]] = {}

    @property
    def active_engine(self) -> str:
        return self._active_engine

    @property
    def active_db_path(self) -> Path:
        return self._active_db_path

    def _has_duckdb(self) -> bool:
        try:
            importlib.import_module("duckdb")
        except ImportError:
            return False
        return True

    def _switch_backend(self, engine: str, db_path: Path) -> None:
        backend: SqlDatabaseBackend = (
            DuckDBSqlBackend(db_path, read_only=True)
            if engine == "duckdb"
            else SQLiteSqlBackend(db_path)
        )
        self._active_engine = engine
        self._active_db_path = db_path
        self.sql_connector = ReadOnlySqlConnector(backend)

    def _mount_csv_sqlite(self, csv_path: Path, table_name: str) -> int:
        _ensure_default_sqlite_db(self.sqlite_path)
        with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            if not fieldnames:
                raise ValueError(f"CSV file {csv_path.name!r} has no header columns")
            rows = list(reader)

        safe_cols = [re.sub(r"[^A-Za-z0-9_]+", "_", c).strip("_") or f"col_{i}" for i, c in enumerate(fieldnames)]
        col_types: list[str] = []
        for idx, orig in enumerate(fieldnames):
            seen_types = {_infer_sqlite_value(r.get(orig))[0] for r in rows[:50] if (r.get(orig) or "") != ""}
            if not seen_types or "TEXT" in seen_types:
                col_types.append("TEXT")
            elif "REAL" in seen_types:
                col_types.append("REAL")
            else:
                col_types.append("INTEGER")
            _ = idx

        col_defs = ", ".join(f'"{c}" {t}' for c, t in zip(safe_cols, col_types, strict=True))
        placeholders = ", ".join("?" for _ in safe_cols)
        with contextlib.closing(sqlite3.connect(self.sqlite_path)) as conn:
            conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
            conn.execute(f'CREATE TABLE "{table_name}" ({col_defs})')
            parsed_rows = [
                [_infer_sqlite_value(r.get(orig))[1] for orig in fieldnames]
                for r in rows
            ]
            if parsed_rows:
                conn.executemany(f'INSERT INTO "{table_name}" VALUES ({placeholders})', parsed_rows)
            conn.commit()
        if self._active_engine != "sqlite" or self._active_db_path != self.sqlite_path:
            self._switch_backend("sqlite", self.sqlite_path)
        return len(rows)

    def _mount_duckdb_relation(self, src_path: Path, table_name: str, *, fmt: str) -> int:
        duckdb = importlib.import_module("duckdb")
        self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        escaped = str(src_path.resolve()).replace("'", "''")
        loader = "read_csv_auto" if fmt == "csv" else "read_parquet"
        conn = duckdb.connect(str(self.duckdb_path))
        try:
            conn.execute(
                f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM {loader}(\'{escaped}\')'
            )
            cnt_row = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
            row_count = int(cnt_row[0]) if cnt_row else 0
        finally:
            conn.close()
        self._switch_backend("duckdb", self.duckdb_path)
        return row_count

    def _mount_one_path(self, rel_or_mention: str, *, strict: bool) -> tuple[list[str], list[str]]:
        try:
            target = resolve_workspace_path(self.workspace_dir, rel_or_mention)
        except ValueError:
            if strict:
                raise
            # Reject explicit traversal signatures even when typed as @../../secret
            if ".." in rel_or_mention or "/" in rel_or_mention or "\\" in rel_or_mention or "\x00" in rel_or_mention:
                raise
            return [], []

        if not target.exists():
            if strict:
                raise FileNotFoundError(f"Workspace path not found: {rel_or_mention!r}")
            return [], []

        rel_posix = target.relative_to(self.workspace_dir).as_posix()
        suffix = target.suffix.lower()

        if target.is_dir():
            listed = self.fs_connector.list_dir(rel_posix)
            self._mounted_files[rel_posix] = {
                "path": rel_posix,
                "kind": "directory",
                "entries": listed["entries"][:50],
                "entry_count": len(listed["entries"]),
            }
            ds_added: list[str] = []
            f_added: list[str] = [rel_posix]
            # Also auto-mount any top-level dataset files inside the dropped folder
            for child in sorted(target.iterdir()):
                if child.is_file() and child.suffix.lower() in _DATASET_EXTS:
                    c_ds, c_f = self._mount_one_path(
                        child.relative_to(self.workspace_dir).as_posix(), strict=False
                    )
                    ds_added.extend(c_ds)
                    f_added.extend(c_f)
            return ds_added, f_added

        if suffix == ".csv":
            tname = _safe_table_name(target.stem)
            if self._has_duckdb():
                row_count = self._mount_duckdb_relation(target, tname, fmt="csv")
                engine = "duckdb"
            else:
                row_count = self._mount_csv_sqlite(target, tname)
                engine = "sqlite"
            schema_tables = {t["table"]: t["columns"] for t in self.sql_connector.inspect_schema()["tables"]}
            self._mounted_datasets[tname] = {
                "table": tname,
                "source_path": rel_posix,
                "format": "csv",
                "engine": engine,
                "row_count": row_count,
                "columns": schema_tables.get(tname, []),
            }
            return [tname], []

        if suffix == ".parquet":
            if not self._has_duckdb():
                raise RuntimeError(
                    "Mounting .parquet files requires optional extra: pip install 'agent-harness[mcp-data]'"
                )
            tname = _safe_table_name(target.stem)
            row_count = self._mount_duckdb_relation(target, tname, fmt="parquet")
            schema_tables = {t["table"]: t["columns"] for t in self.sql_connector.inspect_schema()["tables"]}
            self._mounted_datasets[tname] = {
                "table": tname,
                "source_path": rel_posix,
                "format": "parquet",
                "engine": "duckdb",
                "row_count": row_count,
                "columns": schema_tables.get(tname, []),
            }
            return [tname], []

        if suffix == ".duckdb":
            if not self._has_duckdb():
                raise RuntimeError(
                    "Mounting .duckdb files requires optional extra: pip install 'agent-harness[mcp-data]'"
                )
            self._switch_backend("duckdb", target)
            added: list[str] = []
            for tbl in self.sql_connector.inspect_schema()["tables"]:
                self._mounted_datasets[tbl["table"]] = {
                    "table": tbl["table"],
                    "source_path": rel_posix,
                    "format": "duckdb",
                    "engine": "duckdb",
                    "columns": tbl["columns"],
                }
                added.append(str(tbl["table"]))
            return added, []

        if suffix in {".sqlite", ".db"}:
            self._switch_backend("sqlite", target)
            added = []
            for tbl in self.sql_connector.inspect_schema()["tables"]:
                self._mounted_datasets[tbl["table"]] = {
                    "table": tbl["table"],
                    "source_path": rel_posix,
                    "format": "sqlite",
                    "engine": "sqlite",
                    "row_count": _sqlite_table_row_count(target, tbl["table"]),
                    "columns": tbl["columns"],
                }
                added.append(str(tbl["table"]))
            return added, []

        # Any regular code/text workspace file mounts into mcp-fs connector
        info = self.fs_connector.read_file(rel_posix)
        self._mounted_files[rel_posix] = {
            "path": rel_posix,
            "kind": "file",
            "bytes": info["bytes"],
            "lines": len(str(info["content"]).splitlines()),
            "preview": str(info["content"])[:400],
        }
        return [], [rel_posix]

    def mount(
        self,
        targets: Sequence[str] = (),
        *,
        extract_mentions_from: str = "",
    ) -> dict[str, Any]:
        """Mount explicit paths/attachments and `@mentions` into the SQL & FS connectors."""
        cur_ds: list[str] = []
        cur_files: list[str] = []
        for item in targets:
            clean = str(item).strip()
            if clean:
                ds, fl = self._mount_one_path(clean, strict=True)
                cur_ds.extend(ds)
                cur_files.extend(fl)
        for mention in extract_at_mentions(extract_mentions_from):
            ds, fl = self._mount_one_path(mention, strict=False)
            cur_ds.extend(ds)
            cur_files.extend(fl)
        snap = self.snapshot()
        snap["current_datasets"] = [
            self._mounted_datasets[t] for t in dict.fromkeys(cur_ds) if t in self._mounted_datasets
        ]
        snap["current_files"] = [
            self._mounted_files[f] for f in dict.fromkeys(cur_files) if f in self._mounted_files
        ]
        return snap

    def save_upload(
        self,
        *,
        filename: str,
        content_b64: str | None = None,
        content_text: str | None = None,
        relative_dir: str = ".harness/uploads",
    ) -> dict[str, Any]:
        """Save a browser drag-and-drop file safely inside the workspace and mount it."""
        clean_name = filename.replace("\\", "/").lstrip("/")
        if not clean_name or "\x00" in clean_name:
            raise ValueError(f"Invalid upload filename: {filename!r}")
        rel_target = f"{relative_dir.strip('/')}/{clean_name}"
        dest = resolve_workspace_path(self.workspace_dir, rel_target)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if content_b64 is not None:
            dest.write_bytes(base64.b64decode(content_b64))
        elif content_text is not None:
            dest.write_text(content_text, encoding="utf-8")
        else:
            raise ValueError("Provide either 'content_b64' or 'content_text'")
        rel_posix = dest.relative_to(self.workspace_dir).as_posix()
        snap = self.mount([rel_posix])
        return {"uploaded_path": rel_posix, "bytes": dest.stat().st_size, **snap}

    def snapshot(self) -> dict[str, Any]:
        schema = self.sql_connector.inspect_schema()
        return {
            "engine": self._active_engine,
            "db_path": str(self._active_db_path),
            "mounted_datasets": list(self._mounted_datasets.values()),
            "mounted_files": list(self._mounted_files.values()),
            "sql_schema": schema["tables"],
        }


__all__ = ["WorkspaceDatasetManager", "extract_at_mentions"]
