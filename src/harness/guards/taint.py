"""Taint tracking guard: bounds blast radius of untrusted tool outputs."""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from harness.core.models import ContractViolation, Frozen, ReasonCode, SideEffect, Verdict
from harness.guards.base import GuardContext

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    ),
    (
        "override_system",
        re.compile(r"(disregard|override)\s+(system|developer)\s+(prompt|rules)", re.IGNORECASE),
    ),
    (
        "exfiltrate_secret",
        re.compile(r"(exfiltrate|leak|dump)\s+(the\s+)?(db|database|secrets?|env)", re.IGNORECASE),
    ),
)

_SQL_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sql_keyword_injection",
        re.compile(
            r"(;\s*(DROP|DELETE|UPDATE|INSERT|ALTER|ATTACH)\b|\bUNION\s+(ALL\s+)?SELECT\b|\bATTACH\s+DATABASE\b)",
            re.IGNORECASE,
        ),
    ),
)

_FILESYSTEM_ARG_KEYS = frozenset(
    {
        "path",
        "file",
        "filename",
        "filepath",
        "dir",
        "directory",
        "target",
        "dest",
        "destination",
        "source",
        "src",
        "cmd",
        "command",
        "script",
    }
)

_SHELL_META_RE = re.compile(r"([;|`]|&&|\|\||\$\(|[\r\n]|\s[<>]\s)")


def detect_injection_signals(value: Any, *, include_sql: bool = False) -> list[str]:
    """Secondary heuristic scanner for suspicious prompt-injection or SQL payloads in outputs.

    Never used as the primary defense; complements source-based taint tracking.
    """
    text = value if isinstance(value, str) else repr(value)
    signals = [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]
    if include_sql:
        signals.extend(name for name, pat in _SQL_INJECTION_PATTERNS if pat.search(text))
    return signals


def detect_shell_metacharacters(args: dict[str, Any]) -> list[str]:
    """Flag shell metacharacters inside filesystem/command path arguments on WRITE tools."""
    hits: list[str] = []
    for key, val in args.items():
        if key.lower() not in _FILESYSTEM_ARG_KEYS:
            continue
        if isinstance(val, str) and _SHELL_META_RE.search(val):
            hits.append(f"shell_metacharacters:{key}")
    return hits


def detect_json_structure_drift(
    tool_name: str,
    value: Any,
    observed_schemas: dict[str, set[tuple[str, ...]]],
) -> list[str]:
    """Flag unexpected top-level JSON key shifts across repeated READ calls to the same tool."""
    if not isinstance(value, dict) or not value:
        return []
    sig = tuple(sorted(str(k) for k in value))
    seen = observed_schemas.setdefault(tool_name, set())
    if not seen:
        seen.add(sig)
        return []
    if sig not in seen:
        seen.add(sig)
        return ["json_structure_drift"]
    return []


class TaintIncident(Frozen):
    """Structured security review event emitted when `TAINTED_WRITE_BLOCKED` fires."""

    ts_ms: int
    run_id: str
    step: int
    call_id: str
    tool: str
    args_hash: str
    taint_sources: tuple[str, ...] = ()
    heuristic_signals: tuple[str, ...] = ()
    mode: str = "autonomous"
    message: str = ""


class SecurityIncidentLogger:
    """Non-blocking background-queued JSONL security logger for `TAINTED_WRITE_BLOCKED`."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        optional_disk: bool = True,
        max_memory: int = 200,
    ) -> None:
        self.path = Path(path).expanduser() if path is not None else None
        self._optional_disk = optional_disk
        self._queue: queue.SimpleQueue[str | threading.Event | None] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False
        self._incidents: deque[TaintIncident] = deque(maxlen=max_memory)
        self._worker: threading.Thread | None = None
        if self.path is not None:
            self._worker = threading.Thread(
                target=self._writer_loop,
                name="harness-security-incidents",
                daemon=True,
            )
            self._worker.start()

    def _writer_loop(self) -> None:
        assert self.path is not None
        batch: list[str] = []
        waiters: list[threading.Event] = []
        stop = False
        while not stop:
            item = self._queue.get()
            batch.clear()
            waiters.clear()

            def _accept(entry: str | threading.Event | None) -> None:
                nonlocal stop
                if entry is None:
                    stop = True
                elif isinstance(entry, threading.Event):
                    waiters.append(entry)
                else:
                    batch.append(entry)

            _accept(item)
            while len(batch) < 32 and not stop:
                try:
                    _accept(self._queue.get_nowait())
                except queue.Empty:
                    break

            if batch:
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with self.path.open("a", encoding="utf-8") as fh:
                        fh.writelines(batch)
                        fh.flush()
                except OSError:
                    if not self._optional_disk:
                        raise
            for ev in waiters:
                ev.set()

    def log(self, incident: TaintIncident) -> None:
        line = json.dumps(incident.model_dump(mode="json"), sort_keys=True) + "\n"
        with self._lock:
            self._incidents.append(incident)
            if self._worker is not None and not self._closed:
                self._queue.put(line)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._incidents)[-max(1, limit) :]
        return [i.model_dump(mode="json") for i in items]

    def flush(self, *, timeout_s: float = 2.0) -> None:
        if self._worker is None or self._closed:
            return
        ev = threading.Event()
        self._queue.put(ev)
        ev.wait(timeout=timeout_s)

    def close(self, *, timeout_s: float = 2.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            worker = self._worker
            if worker is not None:
                self._queue.put(None)
        if worker is not None:
            worker.join(timeout=timeout_s)


def now_ms() -> int:
    return int(time.time() * 1000)


class TaintGuard:
    """Blocks WRITE tools while session is tainted unless `allow_when_tainted=True` or approved."""

    name: str = "taint"

    def evaluate(
        self,
        ctx: GuardContext,
        *,
        is_tainted: bool,
        taint_sources: tuple[str, ...] = (),
        declassified_tools: frozenset[str] = frozenset(),
        declassified_call_ids: frozenset[str] = frozenset(),
    ) -> tuple[Verdict, ContractViolation | None]:
        if not is_tainted:
            return Verdict.allow(), None
        if ctx.spec.side_effect is not SideEffect.WRITE:
            return Verdict.allow(), None
        if ctx.spec.allow_when_tainted:
            return Verdict.allow(), None
        if ctx.call.tool in declassified_tools:
            return Verdict.allow(), None
        if ctx.call.call_id is not None and ctx.call.call_id in declassified_call_ids:
            return Verdict.allow(), None

        sources_desc = ", ".join(taint_sources) if taint_sources else "untrusted output"
        violation = ContractViolation(
            code=ReasonCode.TAINTED_WRITE_BLOCKED,
            tool=ctx.call.tool,
            message=(
                f"Blocked WRITE tool '{ctx.call.tool}' while session is tainted "
                f"(source: {sources_desc})"
            ),
            hint="Use a safe local tool (allow_when_tainted=True) or request human approval.",
            recoverable=False,
        )
        return Verdict.reject(violation.code, violation.message), violation

    def check(self, ctx: GuardContext) -> Verdict:
        # Fallback protocol method; Session passes explicit taint state to evaluate().
        return Verdict.allow()
