from __future__ import annotations

import contextlib
import functools
import json
import math
import os
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Protocol, Self, TypeVar, cast

import anyio
from pydantic import BaseModel, ValidationError

from harness.core.models import _validate_identifier
from harness.trace.events import Event, ToolFinished, _Base, event_adapter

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
        if isinstance(event, ToolFinished) and event.outcome.output is not None:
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


def _coerce_dlq(dlq: TraceDeadLetterQueue | Path | str | None) -> TraceDeadLetterQueue | None:
    if dlq is None:
        return None
    if isinstance(dlq, TraceDeadLetterQueue):
        return dlq
    return TraceDeadLetterQueue(dlq)


class TraceDeadLetterQueue:
    """Thread-safe dead letter queue preserving trace events when primary sinks fail."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_in_memory: int = 1000,
    ) -> None:
        if max_in_memory < 1:
            raise ValueError(f"max_in_memory must be >= 1, got {max_in_memory}")
        self.path: Path | None = Path(path) if path is not None else None
        self._max_in_memory = max_in_memory
        self._lock = threading.Lock()
        self._unpersisted: deque[dict[str, Any]] = deque(maxlen=max_in_memory)
        self.failed_count: int = 0

    def record(
        self,
        payload: Event | str,
        *,
        error: BaseException | str,
        run_id: str | None = None,
        seq: int | None = None,
    ) -> dict[str, Any]:
        """Persist a failed trace event to disk and/or bounded memory buffer."""
        err_msg = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
        parsed_event: dict[str, Any] | None = None
        raw_line: str | None = None

        if isinstance(payload, str):
            line = payload.rstrip("\r\n")
            raw_line = line
            try:
                decoded = json.loads(line)
                if isinstance(decoded, dict):
                    parsed_event = decoded
                    run_id = run_id or (str(decoded["run_id"]) if "run_id" in decoded else None)
                    if seq is None and isinstance(decoded.get("seq"), int):
                        seq = int(decoded["seq"])
            except Exception:  # noqa: BLE001 - keep raw string if not JSON
                parsed_event = None
        else:
            run_id = run_id or payload.run_id
            seq = payload.seq if seq is None else seq
            try:
                parsed_event = json.loads(_safe_json_line(payload))
            except Exception as ser_exc:  # noqa: BLE001
                raw_line = repr(payload)
                err_msg = f"{err_msg} (dlq serialize fallback: {ser_exc})"

        entry: dict[str, Any] = {
            "ts": time.time(),
            "run_id": run_id,
            "seq": seq,
            "error": err_msg,
            "event": parsed_event,
        }
        if raw_line is not None and parsed_event is None:
            entry["raw_line"] = raw_line

        serialized = json.dumps(entry, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            self.failed_count += 1
            if self.path is not None:
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with self.path.open("a", encoding="utf-8") as fh:
                        fh.write(serialized + "\n")
                        fh.flush()
                    return entry
                except OSError:
                    pass
            self._unpersisted.append(entry)
        return entry

    def _read_disk_entries(self) -> list[dict[str, Any]]:
        if self.path is None or not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except ValueError:
                    continue
        except OSError:
            return []
        return rows

    def entries(self) -> list[dict[str, Any]]:
        """Return all persisted and buffered failed trace envelopes in order."""
        with self._lock:
            return [*self._read_disk_entries(), *self._unpersisted]

    def pending_count(self) -> int:
        return len(self.entries())

    def replay_to_sink(self, sink: TraceSink) -> int:
        """Attempt to replay dead-lettered events onto `sink`; returns count replayed."""
        with self._lock:
            all_entries = [*self._read_disk_entries(), *self._unpersisted]
            if not all_entries:
                return 0
            remaining: list[dict[str, Any]] = []
            replayed = 0
            for idx, entry in enumerate(all_entries):
                ev_payload = entry.get("event")
                raw = entry.get("raw_line")
                try:
                    if isinstance(ev_payload, dict):
                        ev = event_adapter.validate_python(ev_payload)
                    elif isinstance(raw, str):
                        ev = event_adapter.validate_json(raw)
                    else:
                        remaining.append(entry)
                        continue
                    sink.write(ev)
                    replayed += 1
                except Exception:  # noqa: BLE001
                    remaining.extend(all_entries[idx:])
                    break

            self._unpersisted.clear()
            if self.path is not None:
                try:
                    if remaining:
                        self.path.parent.mkdir(parents=True, exist_ok=True)
                        with self.path.open("w", encoding="utf-8") as fh:
                            for rem in remaining:
                                fh.write(
                                    json.dumps(rem, separators=(",", ":"), ensure_ascii=False)
                                    + "\n"
                                )
                            fh.flush()
                    elif self.path.exists():
                        self.path.unlink()
                    return replayed
                except OSError:
                    pass
            for rem in remaining:
                self._unpersisted.append(rem)
            return replayed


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
        dlq: TraceDeadLetterQueue | Path | str | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fsync = fsync
        self.dlq = _coerce_dlq(dlq)
        self._fh = path.open(mode, encoding="utf-8")

    @classmethod
    def for_run(
        cls,
        directory: Path,
        run_id: str,
        *,
        mode: Literal["a", "w"] = "a",
        fsync: bool = False,
        dlq: TraceDeadLetterQueue | Path | str | None = None,
    ) -> JsonlSink:
        _validate_identifier(run_id)
        if ".." in run_id or not _SAFE_RUN_ID_RE.match(run_id):
            raise ValueError(f"Unsafe run_id for filename: {run_id!r}")
        return cls(directory / f"{run_id}.jsonl", mode=mode, fsync=fsync, dlq=dlq)

    def write(self, event: Event) -> None:
        if self._fh.closed:
            raise ValueError("Cannot write to a closed JsonlSink")
        try:
            self._fh.write(_safe_json_line(event) + "\n")
            self._fh.flush()
            if self._fsync:
                os.fsync(self._fh.fileno())
        except (OSError, ValueError, TypeError) as exc:
            if self.dlq is not None:
                self.dlq.record(event, error=exc)
                return
            raise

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


@dataclass(frozen=True)
class _FlushReq:
    event: threading.Event = field(default_factory=threading.Event)


@dataclass(frozen=True)
class _CloseReq:
    event: threading.Event = field(default_factory=threading.Event)


class AsyncJsonlSink:
    """Non-blocking background-batched JSONL trace sink implementing `TraceSink`.

    `write()` enqueues serialized JSONL lines onto a lock-free queue without
    performing disk I/O on the caller or asyncio event-loop thread, while a
    dedicated background writer coalesces bursts into batched `writelines()` +
    `flush()` calls and drains completely on `flush()` / `close()` / `aclose()`.
    """

    def __init__(
        self,
        path: Path,
        *,
        mode: Literal["a", "w"] = "a",
        fsync: bool = False,
        batch_size: int = 64,
        dlq: TraceDeadLetterQueue | Path | str | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fsync = fsync
        self._batch_size = batch_size
        self.dlq = _coerce_dlq(dlq)
        self._fh = path.open(mode, encoding="utf-8")
        self._queue: queue.SimpleQueue[str | _FlushReq | _CloseReq] = queue.SimpleQueue()
        self._state_lock = threading.Lock()
        self._closed = False
        self._error: BaseException | None = None
        self._worker = threading.Thread(
            target=self._writer_loop,
            name=f"harness-trace-{path.stem}",
            daemon=True,
        )
        self._worker.start()

    @classmethod
    def for_run(
        cls,
        directory: Path,
        run_id: str,
        *,
        mode: Literal["a", "w"] = "a",
        fsync: bool = False,
        batch_size: int = 64,
        dlq: TraceDeadLetterQueue | Path | str | None = None,
    ) -> AsyncJsonlSink:
        _validate_identifier(run_id)
        if ".." in run_id or not _SAFE_RUN_ID_RE.match(run_id):
            raise ValueError(f"Unsafe run_id for filename: {run_id!r}")
        return cls(
            directory / f"{run_id}.jsonl",
            mode=mode,
            fsync=fsync,
            batch_size=batch_size,
            dlq=dlq,
        )

    def _writer_loop(self) -> None:
        batch: list[str] = []
        close_ev: threading.Event | None = None
        flush_waiters: list[threading.Event] = []
        try:
            while True:
                item = self._queue.get()
                batch.clear()
                flush_waiters.clear()
                close_ev = None

                def _accept(entry: str | _FlushReq | _CloseReq) -> None:
                    nonlocal close_ev
                    if isinstance(entry, _FlushReq):
                        flush_waiters.append(entry.event)
                    elif isinstance(entry, _CloseReq):
                        close_ev = entry.event
                    else:
                        batch.append(entry)

                _accept(item)
                while len(batch) < self._batch_size and close_ev is None:
                    try:
                        _accept(self._queue.get_nowait())
                    except queue.Empty:
                        break

                if close_ev is not None:
                    while True:
                        try:
                            _accept(self._queue.get_nowait())
                        except queue.Empty:
                            break

                if batch:
                    self._fh.writelines(batch)
                    self._fh.flush()
                    if self._fsync:
                        os.fsync(self._fh.fileno())

                for waiter in flush_waiters:
                    waiter.set()

                if close_ev is not None:
                    if not self._fh.closed:
                        self._fh.close()
                    close_ev.set()
                    return
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
            if self.dlq is not None:
                for line in batch:
                    self.dlq.record(line, error=exc)
                while True:
                    try:
                        queued = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if isinstance(queued, _FlushReq):
                        flush_waiters.append(queued.event)
                    elif isinstance(queued, _CloseReq):
                        close_ev = queued.event
                    else:
                        self.dlq.record(queued, error=exc)
                with contextlib.suppress(Exception):
                    if not self._fh.closed:
                        self._fh.close()
            for waiter in flush_waiters:
                waiter.set()
            if close_ev is not None:
                close_ev.set()

    def write(self, event: Event) -> None:
        if self._error is not None:
            if self.dlq is not None:
                self.dlq.record(event, error=self._error)
                return
            raise RuntimeError("AsyncJsonlSink background writer failed") from self._error
        with self._state_lock:
            if self._closed:
                raise ValueError("Cannot write to a closed AsyncJsonlSink")
            try:
                line = _safe_json_line(event) + "\n"
            except (ValueError, TypeError) as exc:
                if self.dlq is not None:
                    self.dlq.record(event, error=exc)
                    return
                raise
            self._queue.put(line)

    def flush(self, *, timeout_s: float = 5.0) -> None:
        if self._error is not None:
            if self.dlq is not None:
                return
            raise RuntimeError("AsyncJsonlSink background writer failed") from self._error
        with self._state_lock:
            if self._closed:
                return
            req = _FlushReq()
            self._queue.put(req)
        req.event.wait(timeout=timeout_s)
        if self._error is not None and self.dlq is None:
            raise RuntimeError("AsyncJsonlSink background writer failed") from self._error

    async def aflush(self, *, timeout_s: float = 5.0) -> None:
        await anyio.to_thread.run_sync(functools.partial(self.flush, timeout_s=timeout_s))

    def close(self, *, timeout_s: float = 5.0) -> None:
        req: _CloseReq | None = None
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            if self._worker.is_alive():
                req = _CloseReq()
                self._queue.put(req)
        if req is not None:
            req.event.wait(timeout=timeout_s)
        self._worker.join(timeout=timeout_s)
        if self._error is not None and self.dlq is None:
            raise RuntimeError("AsyncJsonlSink background writer failed") from self._error

    async def aclose(self, *, timeout_s: float = 5.0) -> None:
        await anyio.to_thread.run_sync(functools.partial(self.close, timeout_s=timeout_s))

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()


class Tracer:
    """Assigns seq/ts and fans events out to a sink. Clock is injectable for tests."""

    def __init__(
        self,
        run_id: str,
        sink: TraceSink,
        clock: Callable[[], float] = time.time,
        start_seq: int = 0,
        dlq: TraceDeadLetterQueue | Path | str | None = None,
    ) -> None:
        _validate_identifier(run_id)
        if start_seq < 0:
            raise ValueError(f"start_seq must be >= 0, got {start_seq}")
        self.run_id = run_id
        self._sink = sink
        self._clock = clock
        self._seq = start_seq
        resolved_dlq = _coerce_dlq(dlq)
        if resolved_dlq is None:
            sink_dlq = getattr(sink, "dlq", None)
            if isinstance(sink_dlq, TraceDeadLetterQueue):
                resolved_dlq = sink_dlq
        self.dlq: TraceDeadLetterQueue | None = resolved_dlq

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
        dlq: TraceDeadLetterQueue | Path | str | None = None,
    ) -> Tracer:
        """Resume a run's tracer without duplicating `seq` numbers."""
        next_seq = max((e.seq for e in prior_events if e.run_id == run_id), default=-1) + 1
        return cls(run_id=run_id, sink=sink, clock=clock, start_seq=next_seq, dlq=dlq)

    def emit(self, event_cls: type[E], **fields: Any) -> E:
        ev = event_cls(run_id=self.run_id, seq=self._seq, ts=self._clock(), **fields)
        try:
            self._sink.write(cast(Event, ev))
        except Exception as exc:
            if self.dlq is None:
                raise
            self.dlq.record(cast(Event, ev), error=exc)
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


async def read_trace_async(
    path: Path,
    run_id: str | None = None,
    *,
    tolerate_truncated_tail: bool = True,
) -> list[Event]:
    """Read and validate a JSONL trace file off the asyncio event loop."""
    return await anyio.to_thread.run_sync(
        functools.partial(
            read_trace,
            path,
            run_id=run_id,
            tolerate_truncated_tail=tolerate_truncated_tail,
        )
    )
