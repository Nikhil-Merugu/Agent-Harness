from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Protocol, Self, TypeVar, cast

from pydantic import BaseModel, ValidationError

from harness.core.models import _validate_identifier
from harness.trace.events import Event, _Base, event_adapter

E = TypeVar("E", bound=_Base)

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _sanitize_trace_value(value: Any, *, seen: set[int] | None = None) -> Any:
    """Coerce unserializable outputs (e.g. raw bytes, lone surrogates) into JSON-safe values."""
    if seen is None:
        seen = set()
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, BaseModel):
        return _sanitize_trace_value(value.model_dump(), seen=seen)

    obj_id = id(value)
    if obj_id in seen:
        return "<circular>"

    if isinstance(value, dict):
        seen.add(obj_id)
        try:
            return {
                _sanitize_trace_value(str(k), seen=seen): _sanitize_trace_value(v, seen=seen)
                for k, v in value.items()
            }
        finally:
            seen.remove(obj_id)
    if isinstance(value, (list, tuple, set, frozenset)):
        seen.add(obj_id)
        try:
            return [_sanitize_trace_value(v, seen=seen) for v in value]
        finally:
            seen.remove(obj_id)
    return _sanitize_trace_value(repr(value), seen=seen)


def _safe_json_line(event: Event) -> str:
    try:
        return event.model_dump_json()
    except (ValueError, TypeError):
        updates: dict[str, Any] = {}
        if hasattr(event, "outcome") and getattr(event.outcome, "output", None) is not None:
            updates["outcome"] = event.outcome.model_copy(
                update={"output": _sanitize_trace_value(event.outcome.output)}
            )
        if hasattr(event, "final_output") and event.final_output is not None:
            updates["final_output"] = _sanitize_trace_value(event.final_output)
        if not updates:
            raise
        sanitized = event.model_copy(update=updates)
        return sanitized.model_dump_json()


class TraceSink(Protocol):
    def write(self, event: Event) -> None: ...
    def close(self) -> None: ...


class MemorySink:
    """For tests and the eval runner: keep an isolated deep copy of the trace in memory."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def write(self, event: Event) -> None:
        self.events.append(event.model_copy(deep=True))

    def close(self) -> None:
        pass


class JsonlSink:
    """JSONL trace sink. Flushed per line; set `fsync=True` for disk durability."""

    def __init__(
        self,
        path: Path,
        *,
        mode: Literal["a", "w"] = "a",
        fsync: bool = False,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fsync = fsync
        self._fh = path.open(mode, encoding="utf-8")

    @classmethod
    def for_run(
        cls,
        directory: Path,
        run_id: str,
        *,
        mode: Literal["a", "w"] = "a",
        fsync: bool = False,
    ) -> JsonlSink:
        _validate_identifier(run_id)
        if ".." in run_id or not _SAFE_RUN_ID_RE.match(run_id):
            raise ValueError(f"Unsafe run_id for filename: {run_id!r}")
        return cls(directory / f"{run_id}.jsonl", mode=mode, fsync=fsync)

    def write(self, event: Event) -> None:
        if self._fh.closed:
            raise ValueError("Cannot write to a closed JsonlSink")
        self._fh.write(_safe_json_line(event) + "\n")
        self._fh.flush()
        if self._fsync:
            os.fsync(self._fh.fileno())

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


class Tracer:
    """Assigns seq/ts and fans events out to a sink. Clock is injectable for tests."""

    def __init__(
        self,
        run_id: str,
        sink: TraceSink,
        clock: Callable[[], float] = time.time,
        start_seq: int = 0,
    ) -> None:
        _validate_identifier(run_id)
        if start_seq < 0:
            raise ValueError(f"start_seq must be >= 0, got {start_seq}")
        self.run_id = run_id
        self._sink = sink
        self._clock = clock
        self._seq = start_seq

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def clock(self) -> Callable[[], float]:
        return self._clock

    @classmethod
    def resume(
        cls,
        run_id: str,
        sink: TraceSink,
        prior_events: Sequence[Event],
        clock: Callable[[], float] = time.time,
    ) -> Tracer:
        """Resume a run's tracer without duplicating `seq` numbers."""
        next_seq = max((e.seq for e in prior_events if e.run_id == run_id), default=-1) + 1
        return cls(run_id=run_id, sink=sink, clock=clock, start_seq=next_seq)

    def emit(self, event_cls: type[E], **fields: Any) -> E:
        ev = event_cls(run_id=self.run_id, seq=self._seq, ts=self._clock(), **fields)
        self._sink.write(cast(Event, ev))
        self._seq += 1
        return ev

    def close(self) -> None:
        self._sink.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


def read_trace(
    path: Path,
    run_id: str | None = None,
    *,
    tolerate_truncated_tail: bool = True,
) -> list[Event]:
    with path.open(encoding="utf-8") as fh:
        raw_lines = [line for line in fh if line.strip()]

    events: list[Event] = []
    last_idx = len(raw_lines) - 1
    for idx, line in enumerate(raw_lines):
        try:
            events.append(event_adapter.validate_json(line))
        except ValidationError as exc:
            is_torn_tail = (
                tolerate_truncated_tail
                and idx == last_idx
                and any(err.get("type") == "json_invalid" for err in exc.errors())
            )
            if is_torn_tail:
                break
            raise

    if run_id is not None:
        return [ev for ev in events if ev.run_id == run_id]
    return events
