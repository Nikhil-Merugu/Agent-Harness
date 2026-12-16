"""Coroutine-waking HITL ApprovalWorkflowManager with deadline escalation & audit log."""
from __future__ import annotations

import asyncio
import contextlib
import functools
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import anyio

from harness.approvals.models import (
    ApprovalCheckpoint,
    ApprovalChoice,
    ApprovalDecision,
    PendingAction,
)
from harness.approvals.notifiers import ApprovalNotifier, InAppNotifier
from harness.approvals.store import ApprovalAuditStore

_T = TypeVar("_T")


def _run_coro_sync(fn: Callable[[], Awaitable[_T]]) -> _T:
    async def _runner() -> _T:
        return await fn()

    try:
        return anyio.run(_runner)
    except RuntimeError:
        import asyncio
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, _runner()).result()


@dataclass
class _WaiterEntry:
    event: anyio.Event
    loop: asyncio.AbstractEventLoop | None = None


def _current_asyncio_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


class ApprovalWorkflowManager:
    """Manages HITL checkpoint lifecycles, notifications, coroutine wakeups, & escalations."""

    def __init__(
        self,
        *,
        store: ApprovalAuditStore | None = None,
        db_path: str | Path | None = None,
        notifiers: Sequence[ApprovalNotifier] = (),
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self.store = store or ApprovalAuditStore(db_path=db_path)
        self.notifiers: list[ApprovalNotifier] = (
            list(notifiers) if notifiers else [InAppNotifier()]
        )
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._lock = threading.Lock()
        self._waiters: dict[str, _WaiterEntry] = {}
        self._decisions: dict[str, ApprovalDecision] = {}

    @staticmethod
    def _wake_waiter(entry: _WaiterEntry) -> None:
        loop = entry.loop
        if loop is not None:
            if _current_asyncio_loop() is loop:
                entry.event.set()
                return
            if not loop.is_closed():
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(entry.event.set)
                return
        try:
            anyio.from_thread.run_sync(entry.event.set)
        except RuntimeError:
            entry.event.set()

    async def create_checkpoint(
        self,
        *,
        agent_id: str,
        tool: str,
        args: dict[str, Any],
        reason: str,
        run_id: str = "",
        call_id: str | None = None,
        description: str = "",
        suggested_action: str | None = None,
        alternatives: Sequence[ApprovalChoice] = (),
        deadline_ms: int | None = None,
        escalation_target: str | None = None,
        timeout_action: Literal["fail", "escalate"] = "escalate",
        checkpoint_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ApprovalCheckpoint:
        """Persist a new `ApprovalCheckpoint` and fan out rich notifications."""
        cid = checkpoint_id or f"chk_{uuid.uuid4().hex[:12]}"
        cp = ApprovalCheckpoint(
            checkpoint_id=cid,
            agent_id=agent_id,
            run_id=run_id,
            pending_action=PendingAction(
                tool=tool,
                args=dict(args),
                call_id=call_id,
                description=description,
            ),
            reason=reason,
            suggested_action=suggested_action,
            alternatives=tuple(alternatives),
            deadline_ms=deadline_ms,
            created_at_ms=self._clock_ms(),
            escalation_target=escalation_target,
            timeout_action=timeout_action,
            metadata=dict(metadata or {}),
        )
        self.store.record_checkpoint(cp, status="pending")
        with self._lock:
            self._waiters[cid] = _WaiterEntry(
                event=anyio.Event(),
                loop=_current_asyncio_loop(),
            )
        for notifier in self.notifiers:
            await notifier.notify(cp)
        return cp

    async def wait_for_decision(
        self,
        checkpoint: ApprovalCheckpoint,
        *,
        escalation_grace_ms: int | None = None,
    ) -> ApprovalDecision:
        """Suspend awaiting `submit_decision()`, enforcing `deadline_ms` escalation/timeout."""
        cid = checkpoint.checkpoint_id
        current_loop = _current_asyncio_loop()
        with self._lock:
            if cid in self._decisions:
                self._waiters.pop(cid, None)
                return self._decisions[cid]
            entry = self._waiters.get(cid)
            if (
                entry is None
                or (entry.loop is not None and entry.loop.is_closed())
                or (current_loop is not None and entry.loop is not current_loop)
            ):
                entry = _WaiterEntry(event=anyio.Event(), loop=current_loop)
                self._waiters[cid] = entry
            event = entry.event

        if checkpoint.deadline_ms is None:
            await event.wait()
            with self._lock:
                self._waiters.pop(cid, None)
                return self._decisions[cid]

        timeout_s = max(0.001, checkpoint.deadline_ms / 1000.0)
        with anyio.move_on_after(timeout_s) as scope:
            await event.wait()

        with self._lock:
            if not scope.cancelled_caught and cid in self._decisions:
                self._waiters.pop(cid, None)
                return self._decisions[cid]

        # Deadline elapsed without decision
        if checkpoint.timeout_action == "escalate" and checkpoint.escalation_target:
            esc_record = ApprovalDecision(
                checkpoint_id=cid,
                agent_id=checkpoint.agent_id,
                run_id=checkpoint.run_id,
                decision="escalated",
                decided_by="system:deadline_monitor",
                decided_at_ms=self._clock_ms(),
                comment=f"No response within {checkpoint.deadline_ms}ms; escalated to {checkpoint.escalation_target}",
                original_args=dict(checkpoint.pending_action.args),
                resolved_args=dict(checkpoint.pending_action.args),
                escalated_to=checkpoint.escalation_target,
            )
            self.store.record_decision(esc_record)
            for notifier in self.notifiers:
                await notifier.notify(checkpoint, escalated_to=checkpoint.escalation_target)

            if escalation_grace_ms is not None and escalation_grace_ms > 0:
                with anyio.move_on_after(max(0.001, escalation_grace_ms / 1000.0)) as esc_scope:
                    await event.wait()
                with self._lock:
                    if not esc_scope.cancelled_caught and cid in self._decisions:
                        self._waiters.pop(cid, None)
                        return self._decisions[cid]

            with self._lock:
                self._waiters.pop(cid, None)
                if cid in self._decisions:
                    return self._decisions[cid]
                self._decisions[cid] = esc_record
            return esc_record

        timeout_record = ApprovalDecision(
            checkpoint_id=cid,
            agent_id=checkpoint.agent_id,
            run_id=checkpoint.run_id,
            decision="timed_out",
            decided_by="system:deadline_monitor",
            decided_at_ms=self._clock_ms(),
            comment=f"Timed out after {checkpoint.deadline_ms}ms without approval",
            original_args=dict(checkpoint.pending_action.args),
            resolved_args=dict(checkpoint.pending_action.args),
        )
        with self._lock:
            self._waiters.pop(cid, None)
            if cid in self._decisions:
                return self._decisions[cid]
            self._decisions[cid] = timeout_record
        self.store.record_decision(timeout_record)
        return timeout_record

    async def request_approval(
        self,
        *,
        agent_id: str,
        tool: str,
        args: dict[str, Any],
        reason: str,
        run_id: str = "",
        call_id: str | None = None,
        description: str = "",
        suggested_action: str | None = None,
        alternatives: Sequence[ApprovalChoice] = (),
        deadline_ms: int | None = None,
        escalation_target: str | None = None,
        timeout_action: Literal["fail", "escalate"] = "escalate",
        escalation_grace_ms: int | None = None,
    ) -> ApprovalDecision:
        """Create checkpoint, dispatch notifications, and wait until resolved or escalated."""
        cp = await self.create_checkpoint(
            agent_id=agent_id,
            tool=tool,
            args=args,
            reason=reason,
            run_id=run_id,
            call_id=call_id,
            description=description,
            suggested_action=suggested_action,
            alternatives=alternatives,
            deadline_ms=deadline_ms,
            escalation_target=escalation_target,
            timeout_action=timeout_action,
        )
        return await self.wait_for_decision(cp, escalation_grace_ms=escalation_grace_ms)

    def submit_decision(
        self,
        checkpoint_id: str,
        *,
        decision: Literal["approve", "edit", "deny"] | None = None,
        decided_by: str = "human",
        comment: str = "",
        edited_args: dict[str, Any] | None = None,
        alternative_id: str | None = None,
    ) -> ApprovalDecision:
        """Record a human decision (optionally editing args or picking an alternative) & wake waiter."""
        cp = self.store.get_checkpoint(checkpoint_id)
        if cp is None:
            raise KeyError(f"Unknown approval checkpoint {checkpoint_id!r}")

        resolved_decision = decision or "approve"
        resolved_args = dict(cp.pending_action.args)
        if alternative_id is not None:
            matched = next((a for a in cp.alternatives if a.id == alternative_id), None)
            if matched is None:
                raise ValueError(
                    f"Unknown alternative_id {alternative_id!r} for checkpoint {checkpoint_id}"
                )
            resolved_decision = matched.decision
            if matched.edited_args is not None:
                resolved_args = dict(matched.edited_args)
        elif edited_args is not None:
            resolved_args = dict(edited_args)
            if decision is None:
                resolved_decision = "edit"

        rec = ApprovalDecision(
            checkpoint_id=checkpoint_id,
            agent_id=cp.agent_id,
            run_id=cp.run_id,
            decision=resolved_decision,
            decided_by=decided_by,
            decided_at_ms=self._clock_ms(),
            comment=comment,
            original_args=dict(cp.pending_action.args),
            resolved_args=resolved_args,
            selected_alternative_id=alternative_id,
        )
        with self._lock:
            self._decisions[checkpoint_id] = rec
            entry = self._waiters.get(checkpoint_id)
        self.store.record_decision(rec)
        if entry is not None:
            self._wake_waiter(entry)
        return rec

    def list_pending(self, *, agent_id: str | None = None) -> list[ApprovalCheckpoint]:
        return self.store.list_pending(agent_id=agent_id)

    def query_decisions(self, **filters: Any) -> list[ApprovalDecision]:
        return self.store.query_decisions(**filters)

    def create_checkpoint_sync(self, **kwargs: Any) -> ApprovalCheckpoint:
        return _run_coro_sync(functools.partial(self.create_checkpoint, **kwargs))


__all__ = ["ApprovalWorkflowManager"]
