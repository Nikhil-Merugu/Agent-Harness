"""SQLite (WAL mode) canonical tool cache and checkpoint index.

Designed for single-server deployments: all mutations serialize behind a
process-local writer mutex and `BEGIN IMMEDIATE` transactions with WAL PRAGMAs
(`busy_timeout=5000`, `cache_size=-64000`, `synchronous=NORMAL`). For distributed
multi-node deployments, configure `RedisCache` via `agent-harness[redis]`.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from harness.cache.base import CacheEntry
from harness.core.hashing import canonical_json
from harness.core.models import SideEffect

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tool_cache (
    cache_key       TEXT PRIMARY KEY,
    tool_name       TEXT NOT NULL,
    tool_version    TEXT NOT NULL,
    side_effect     TEXT NOT NULL,
    output_json     TEXT NOT NULL,
    created_at_ms   INTEGER NOT NULL,
    expires_at_ms   INTEGER,
    hit_count       INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_tool_cache_expires
    ON tool_cache (expires_at_ms)
    WHERE expires_at_ms IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_tool_cache_tool
    ON tool_cache (tool_name, tool_version);

CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id   TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL,
    step_index      INTEGER NOT NULL,
    status          TEXT NOT NULL,
    reason_code     TEXT NOT NULL,
    state_hash      TEXT NOT NULL,
    payload_json    TEXT NOT NULL,
    created_at_ms   INTEGER NOT NULL,
    resumed_at_ms   INTEGER
);

CREATE INDEX IF NOT EXISTS idx_checkpoints_run_id
    ON checkpoints (run_id, step_index);
"""


class SQLiteCache:
    """Fast single-node SQLite cache (WAL mode + `BEGIN IMMEDIATE`) implementing `CacheBackend`."""

    def __init__(
        self,
        path: str | Path = ".harness/harness.db",
        *,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._lock = threading.Lock()
        db_str = str(path)
        if db_str != ":memory:":
            Path(db_str).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            db_str,
            check_same_thread=False,
            timeout=30.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA cache_size=-64000;")
            if db_str != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(_SCHEMA_SQL)

    @contextmanager
    def _immediate_tx(self) -> Iterator[None]:
        """Run a write transaction with `BEGIN IMMEDIATE` (caller must hold `self._lock`)."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    @contextmanager
    def _write_tx(self) -> Iterator[None]:
        """Serialize SQLite writes behind the writer mutex and `BEGIN IMMEDIATE`."""
        with self._lock, self._immediate_tx():
            yield

    async def get(self, key: str) -> CacheEntry | None:
        now_ms = self._clock_ms()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT cache_key, tool_name, tool_version, side_effect,
                       output_json, created_at_ms, expires_at_ms
                FROM tool_cache
                WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()
            if row is None:
                return None

            expires_at_ms: int | None = row["expires_at_ms"]
            if expires_at_ms is not None and now_ms >= expires_at_ms:
                with self._immediate_tx():
                    self._conn.execute("DELETE FROM tool_cache WHERE cache_key = ?", (key,))
                return None

            with self._immediate_tx():
                self._conn.execute(
                    "UPDATE tool_cache SET hit_count = hit_count + 1 WHERE cache_key = ?",
                    (key,),
                )

            return CacheEntry(
                cache_key=row["cache_key"],
                tool_name=row["tool_name"],
                tool_version=row["tool_version"],
                side_effect=SideEffect(row["side_effect"]),
                output=json.loads(row["output_json"]),
                created_at_ms=int(row["created_at_ms"]),
                expires_at_ms=expires_at_ms,
            )

    async def set(self, entry: CacheEntry) -> None:
        encoded = canonical_json(entry.output)
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO tool_cache (
                    cache_key, tool_name, tool_version, side_effect,
                    output_json, created_at_ms, expires_at_ms, hit_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                    tool_name = excluded.tool_name,
                    tool_version = excluded.tool_version,
                    side_effect = excluded.side_effect,
                    output_json = excluded.output_json,
                    created_at_ms = excluded.created_at_ms,
                    expires_at_ms = excluded.expires_at_ms,
                    hit_count = 0
                """,
                (
                    entry.cache_key,
                    entry.tool_name,
                    entry.tool_version,
                    entry.side_effect.value,
                    encoded,
                    entry.created_at_ms,
                    entry.expires_at_ms,
                ),
            )

    async def delete(self, key: str) -> None:
        with self._write_tx():
            self._conn.execute("DELETE FROM tool_cache WHERE cache_key = ?", (key,))

    async def clear(self) -> None:
        with self._write_tx():
            self._conn.execute("DELETE FROM tool_cache")

    async def close(self) -> None:
        with self._lock:
            self._conn.close()

    def ping(self) -> bool:
        """Lightweight liveness check used by `/health` readiness probes."""
        with self._lock:
            row = self._conn.execute("SELECT 1").fetchone()
            return row is not None and int(row[0]) == 1

    def hit_count(self, key: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT hit_count FROM tool_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            return int(row["hit_count"]) if row is not None else 0

    def save_checkpoint(
        self,
        *,
        checkpoint_id: str,
        run_id: str,
        step_index: int,
        status: str,
        reason_code: str | None = None,
        state_hash: str,
        payload: dict[str, Any],
    ) -> None:
        now_ms = self._clock_ms()
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO checkpoints (
                    checkpoint_id, run_id, step_index, status, reason_code,
                    state_hash, payload_json, created_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_id,
                    run_id,
                    step_index,
                    status,
                    reason_code or "NONE",
                    state_hash,
                    canonical_json(payload),
                    now_ms,
                ),
            )

    def load_checkpoint(self, checkpoint_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            ).fetchone()
            if row is None:
                return None
            data: dict[str, Any] = json.loads(row["payload_json"])
            return data
