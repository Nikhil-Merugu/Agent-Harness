"""Queryable SQLite + in-memory compliance audit store for HITL approval decisions."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from harness.approvals.models import ApprovalCheckpoint, ApprovalDecision

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS approval_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL,
    deadline_ms INTEGER,
    payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approval_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    checkpoint_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    decided_by TEXT NOT NULL,
    decided_at_ms INTEGER NOT NULL,
    comment TEXT NOT NULL,
    escalated_to TEXT,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decisions_ckpt ON approval_decisions(checkpoint_id);
CREATE INDEX IF NOT EXISTS idx_decisions_agent ON approval_decisions(agent_id);
"""


class ApprovalAuditStore:
    """Thread-safe queryable tracker storing approval checkpoints and compliance audit records."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else None
        self._lock = threading.Lock()
        self._checkpoints: dict[str, ApprovalCheckpoint] = {}
        self._status: dict[str, str] = {}
        self._decisions: list[ApprovalDecision] = []
        self._conn: sqlite3.Connection | None = None
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def record_checkpoint(self, checkpoint: ApprovalCheckpoint, *, status: str = "pending") -> None:
        with self._lock:
            self._checkpoints[checkpoint.checkpoint_id] = checkpoint
            self._status[checkpoint.checkpoint_id] = status
            if self._conn is not None:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO approval_checkpoints
                    (checkpoint_id, agent_id, run_id, status, created_at_ms, deadline_ms, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        checkpoint.checkpoint_id,
                        checkpoint.agent_id,
                        checkpoint.run_id,
                        status,
                        checkpoint.created_at_ms,
                        checkpoint.deadline_ms,
                        checkpoint.model_dump_json(),
                    ),
                )
                self._conn.commit()

    def update_status(self, checkpoint_id: str, status: str) -> None:
        with self._lock:
            self._status[checkpoint_id] = status
            if self._conn is not None:
                self._conn.execute(
                    "UPDATE approval_checkpoints SET status = ? WHERE checkpoint_id = ?",
                    (status, checkpoint_id),
                )
                self._conn.commit()

    def record_decision(self, decision: ApprovalDecision) -> None:
        with self._lock:
            self._decisions.append(decision)
            self._status[decision.checkpoint_id] = decision.decision
            if self._conn is not None:
                self._conn.execute(
                    """
                    INSERT INTO approval_decisions
                    (checkpoint_id, agent_id, run_id, decision, decided_by, decided_at_ms, comment, escalated_to, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision.checkpoint_id,
                        decision.agent_id,
                        decision.run_id,
                        decision.decision,
                        decision.decided_by,
                        decision.decided_at_ms,
                        decision.comment,
                        decision.escalated_to,
                        decision.model_dump_json(),
                    ),
                )
                self._conn.execute(
                    "UPDATE approval_checkpoints SET status = ? WHERE checkpoint_id = ?",
                    (decision.decision, decision.checkpoint_id),
                )
                self._conn.commit()

    def get_checkpoint(self, checkpoint_id: str) -> ApprovalCheckpoint | None:
        with self._lock:
            if checkpoint_id in self._checkpoints:
                return self._checkpoints[checkpoint_id]
            if self._conn is not None:
                row = self._conn.execute(
                    "SELECT payload_json FROM approval_checkpoints WHERE checkpoint_id = ?",
                    (checkpoint_id,),
                ).fetchone()
                if row is not None:
                    return ApprovalCheckpoint.model_validate_json(str(row[0]))
            return None

    def list_pending(self, *, agent_id: str | None = None) -> list[ApprovalCheckpoint]:
        with self._lock:
            if self._conn is not None:
                rows = self._conn.execute(
                    "SELECT payload_json, agent_id FROM approval_checkpoints WHERE status = 'pending'"
                ).fetchall()
                items = [ApprovalCheckpoint.model_validate_json(str(r[0])) for r in rows]
            else:
                items = [
                    cp
                    for cid, cp in self._checkpoints.items()
                    if self._status.get(cid) == "pending"
                ]
            if agent_id is not None:
                items = [c for c in items if c.agent_id == agent_id]
            return sorted(items, key=lambda c: c.created_at_ms)

    def query_decisions(
        self,
        *,
        checkpoint_id: str | None = None,
        agent_id: str | None = None,
        run_id: str | None = None,
        decided_by: str | None = None,
        decision: str | None = None,
    ) -> list[ApprovalDecision]:
        """Query persisted approval decisions by checkpoint, agent, run, actor, or outcome."""
        with self._lock:
            if self._conn is not None:
                clauses: list[str] = []
                params: list[Any] = []
                if checkpoint_id is not None:
                    clauses.append("checkpoint_id = ?")
                    params.append(checkpoint_id)
                if agent_id is not None:
                    clauses.append("agent_id = ?")
                    params.append(agent_id)
                if run_id is not None:
                    clauses.append("run_id = ?")
                    params.append(run_id)
                if decided_by is not None:
                    clauses.append("decided_by = ?")
                    params.append(decided_by)
                if decision is not None:
                    clauses.append("decision = ?")
                    params.append(decision)
                where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
                rows = self._conn.execute(
                    f"SELECT payload_json FROM approval_decisions {where} ORDER BY id ASC",
                    params,
                ).fetchall()
                return [ApprovalDecision.model_validate_json(str(r[0])) for r in rows]

            out = list(self._decisions)
            if checkpoint_id is not None:
                out = [d for d in out if d.checkpoint_id == checkpoint_id]
            if agent_id is not None:
                out = [d for d in out if d.agent_id == agent_id]
            if run_id is not None:
                out = [d for d in out if d.run_id == run_id]
            if decided_by is not None:
                out = [d for d in out if d.decided_by == decided_by]
            if decision is not None:
                out = [d for d in out if d.decision == decision]
            return out

    def export_audit_json(self) -> str:
        return json.dumps([d.model_dump(mode="json") for d in self.query_decisions()], indent=2)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


__all__ = ["ApprovalAuditStore"]
