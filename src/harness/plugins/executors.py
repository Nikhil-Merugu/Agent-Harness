"""Tool Executor Plugins (`thread_pool`, `process_pool`, `distributed`, `lambda`, `container`)."""
from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import importlib
import inspect
import json
import multiprocessing
import pickle
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import anyio
import anyio.to_thread
from pydantic import Field

from harness.core.models import Frozen, ReasonCode, ToolOutcome
from harness.plugins.base import Plugin, PluginType
from harness.tools.executor import _validate_json_output
from harness.tools.registry import ToolSpec


def _invoke_tool_sync(fn: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    """Top-level helper executable inside `ProcessPoolExecutor` workers."""
    return fn(**kwargs)


class ToolExecutionResult(Frozen):
    """Normalized execution envelope returned by every `ToolExecutorPlugin`."""

    ok: bool
    output: Any = None
    error: ReasonCode | None = None
    error_detail: str | None = None
    latency_ms: float = 0.0
    executor_name: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_tool_outcome(self) -> ToolOutcome:
        return ToolOutcome(
            ok=self.ok,
            output=self.output if self.ok else None,
            error=None if self.ok else (self.error or ReasonCode.TOOL_ERROR),
            error_detail="" if self.ok else (self.error_detail or ""),
        )


def _normalize_output(
    *,
    tool: ToolSpec,
    output: Any,
    latency_ms: float,
    executor_name: str,
    metadata: dict[str, Any] | None = None,
) -> ToolExecutionResult:
    if isinstance(output, str):
        size = len(output.encode("utf-8", errors="replace"))
        if size > tool.max_output_bytes:
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.OUTPUT_TOO_LARGE,
                error_detail=(
                    f"Output size ({size} bytes) exceeds limit ({tool.max_output_bytes} bytes)"
                ),
                latency_ms=latency_ms,
                executor_name=executor_name,
                metadata=metadata or {},
            )
    try:
        normalized = _validate_json_output(output, max_bytes=tool.max_output_bytes)
    except ValueError as exc:
        if "max_bytes" in str(exc):
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.OUTPUT_TOO_LARGE,
                error_detail=str(exc),
                latency_ms=latency_ms,
                executor_name=executor_name,
                metadata=metadata or {},
            )
        return ToolExecutionResult(
            ok=False,
            error=ReasonCode.TOOL_ERROR,
            error_detail=f"Tool output is not JSON-serializable: {exc}",
            latency_ms=latency_ms,
            executor_name=executor_name,
            metadata=metadata or {},
        )
    except TypeError as exc:
        return ToolExecutionResult(
            ok=False,
            error=ReasonCode.TOOL_ERROR,
            error_detail=f"Tool output is not JSON-serializable: {exc}",
            latency_ms=latency_ms,
            executor_name=executor_name,
            metadata=metadata or {},
        )

    return ToolExecutionResult(
        ok=True,
        output=normalized,
        latency_ms=latency_ms,
        executor_name=executor_name,
        metadata=metadata or {},
    )


class ToolExecutorPlugin(Plugin, ABC):
    """Abstract base class for pluggable tool execution strategies."""

    plugin_type: PluginType = PluginType.EXECUTOR
    name: str = "executor"

    @abstractmethod
    async def execute(
        self,
        tool: ToolSpec,
        args: dict[str, Any],
        timeout_ms: int,
        session_state: dict[str, Any],
    ) -> ToolExecutionResult:
        """Execute `tool` with validated `args` and return a normalized `ToolExecutionResult`."""


class ThreadPoolExecutorPlugin(ToolExecutorPlugin):
    """Default executor running async tools directly and sync tools in a bounded thread pool."""

    name: str = "thread_pool"

    def __init__(
        self,
        *,
        max_workers: int = 16,
        name: str = "thread_pool",
        enabled: bool = True,
        priority: int = 10,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self.max_workers = max_workers
        self._limiter: anyio.CapacityLimiter | None = None

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "max_workers" in cfg:
            self.max_workers = max(1, int(cfg["max_workers"]))
        self._limiter = anyio.CapacityLimiter(self.max_workers)

    async def shutdown(self) -> None:
        self._limiter = None

    async def health_check(self) -> dict[str, Any]:
        return {"status": "healthy", "executor": self.name, "max_workers": self.max_workers}

    async def execute(
        self,
        tool: ToolSpec,
        args: dict[str, Any],
        timeout_ms: int,
        session_state: dict[str, Any],
    ) -> ToolExecutionResult:
        del session_state
        limiter = self._limiter or anyio.CapacityLimiter(self.max_workers)
        t0 = time.monotonic()
        try:
            with anyio.fail_after(max(1, timeout_ms) / 1000.0):
                if inspect.iscoroutinefunction(tool.fn):
                    raw = await tool.fn(**args)
                else:
                    bound = functools.partial(tool.fn, **args)
                    raw = await anyio.to_thread.run_sync(
                        bound, abandon_on_cancel=True, limiter=limiter
                    )
        except TimeoutError:
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.TOOL_TIMEOUT,
                error_detail=f"Tool '{tool.name}' timed out after {timeout_ms}ms",
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.TOOL_ERROR,
                error_detail=f"{type(exc).__name__}: {exc}",
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
            )

        return _normalize_output(
            tool=tool,
            output=raw,
            latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
            executor_name=self.name,
        )


class ProcessPoolExecutorPlugin(ToolExecutorPlugin):
    """CPU-bound executor running picklable sync tools in `ProcessPoolExecutor`."""

    name: str = "process_pool"

    def __init__(
        self,
        *,
        max_workers: int = 2,
        fallback_to_thread: bool = False,
        name: str = "process_pool",
        enabled: bool = True,
        priority: int = 20,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.max_workers = max(1, max_workers)
        self.fallback_to_thread = fallback_to_thread
        self._pool: concurrent.futures.ProcessPoolExecutor | None = None

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "max_workers" in cfg:
            self.max_workers = max(1, int(cfg["max_workers"]))
        if "fallback_to_thread" in cfg:
            self.fallback_to_thread = bool(cfg["fallback_to_thread"])
        if self._pool is None:
            self._pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.max_workers,
                mp_context=multiprocessing.get_context("spawn"),
            )

    async def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    async def health_check(self) -> dict[str, Any]:
        return {
            "status": "healthy",
            "executor": self.name,
            "max_workers": self.max_workers,
            "pool_active": self._pool is not None,
        }

    async def execute(
        self,
        tool: ToolSpec,
        args: dict[str, Any],
        timeout_ms: int,
        session_state: dict[str, Any],
    ) -> ToolExecutionResult:
        del session_state
        t0 = time.monotonic()
        if inspect.iscoroutinefunction(tool.fn):
            try:
                with anyio.fail_after(max(1, timeout_ms) / 1000.0):
                    raw = await tool.fn(**args)
            except TimeoutError:
                return ToolExecutionResult(
                    ok=False,
                    error=ReasonCode.TOOL_TIMEOUT,
                    error_detail=f"Tool '{tool.name}' timed out after {timeout_ms}ms",
                    latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                    executor_name=self.name,
                )
            except Exception as exc:  # noqa: BLE001
                return ToolExecutionResult(
                    ok=False,
                    error=ReasonCode.TOOL_ERROR,
                    error_detail=f"{type(exc).__name__}: {exc}",
                    latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                    executor_name=self.name,
                )
            return _normalize_output(
                tool=tool,
                output=raw,
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
            )

        if self._pool is None:
            await self.initialize()
        assert self._pool is not None

        try:
            pickle.dumps((tool.fn, args))
        except Exception as exc:  # noqa: BLE001
            if not self.fallback_to_thread:
                return ToolExecutionResult(
                    ok=False,
                    error=ReasonCode.TOOL_ERROR,
                    error_detail=f"ProcessPoolExecutor requires picklable function/args: {exc}",
                    latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                    executor_name=self.name,
                )
            try:
                with anyio.fail_after(max(1, timeout_ms) / 1000.0):
                    raw = await anyio.to_thread.run_sync(functools.partial(tool.fn, **args))
            except Exception as fb_exc:  # noqa: BLE001
                return ToolExecutionResult(
                    ok=False,
                    error=ReasonCode.TOOL_ERROR,
                    error_detail=f"{type(fb_exc).__name__}: {fb_exc}",
                    latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                    executor_name=self.name,
                )
            return _normalize_output(
                tool=tool,
                output=raw,
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
                metadata={"process_fallback": True},
            )

        loop = asyncio.get_running_loop()
        try:
            with anyio.fail_after(max(1, timeout_ms) / 1000.0):
                raw = await loop.run_in_executor(self._pool, _invoke_tool_sync, tool.fn, args)
        except TimeoutError:
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.TOOL_TIMEOUT,
                error_detail=f"Tool '{tool.name}' timed out after {timeout_ms}ms",
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.TOOL_ERROR,
                error_detail=f"{type(exc).__name__}: {exc}",
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
            )

        return _normalize_output(
            tool=tool,
            output=raw,
            latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
            executor_name=self.name,
            metadata={"isolated_process": True},
        )


DistributedSubmitFn = Callable[[str, dict[str, Any], int, dict[str, Any]], Any]


class DistributedExecutorPlugin(ToolExecutorPlugin):
    """Broker-backed remote worker queue executor (Celery, RQ, or custom dispatcher)."""

    name: str = "distributed"

    def __init__(
        self,
        *,
        backend: str = "celery",
        broker_url: str = "redis://localhost:6379/0",
        queue: str = "harness-tools",
        submit_fn: DistributedSubmitFn | None = None,
        name: str = "distributed",
        enabled: bool = True,
        priority: int = 30,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.backend = backend
        self.broker_url = broker_url
        self.queue = queue
        self._submit_fn = submit_fn
        self._client: Any = None

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "backend" in cfg:
            self.backend = str(cfg["backend"])
        if "broker_url" in cfg:
            self.broker_url = str(cfg["broker_url"])
        if "queue" in cfg:
            self.queue = str(cfg["queue"])
        if self._submit_fn is not None:
            return
        if self.backend == "celery":
            try:
                celery_mod = importlib.import_module("celery")
                self._client = celery_mod.Celery("harness", broker=self.broker_url)
            except ImportError:
                self._client = None
        elif self.backend == "rq":
            try:
                rq_mod = importlib.import_module("rq")
                redis_mod = importlib.import_module("redis")
                self._client = rq_mod.Queue(
                    self.queue, connection=redis_mod.Redis.from_url(self.broker_url)
                )
            except ImportError:
                self._client = None

    async def shutdown(self) -> None:
        self._client = None

    async def health_check(self) -> dict[str, Any]:
        ready = self._submit_fn is not None or self._client is not None
        return {
            "status": "healthy" if ready else "degraded",
            "executor": self.name,
            "backend": self.backend,
            "queue": self.queue,
        }

    async def execute(
        self,
        tool: ToolSpec,
        args: dict[str, Any],
        timeout_ms: int,
        session_state: dict[str, Any],
    ) -> ToolExecutionResult:
        t0 = time.monotonic()
        timeout_s = max(1, timeout_ms) / 1000.0
        try:
            with anyio.fail_after(timeout_s):
                if self._submit_fn is not None:
                    raw = self._submit_fn(tool.name, args, timeout_ms, session_state)
                    if inspect.isawaitable(raw):
                        raw = await raw
                elif self._client is not None and self.backend == "celery":
                    async_res = self._client.send_task(
                        tool.name, kwargs=args, queue=self.queue
                    )
                    raw = await anyio.to_thread.run_sync(
                        functools.partial(async_res.get, timeout=timeout_s)
                    )
                else:
                    raise RuntimeError(
                        f"Distributed executor backend {self.backend!r} requires celery/rq or submit_fn"
                    )
        except TimeoutError:
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.TOOL_TIMEOUT,
                error_detail=f"Distributed tool '{tool.name}' timed out after {timeout_ms}ms",
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.TOOL_ERROR,
                error_detail=f"{type(exc).__name__}: {exc}",
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
            )

        return _normalize_output(
            tool=tool,
            output=raw,
            latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
            executor_name=self.name,
            metadata={"backend": self.backend, "queue": self.queue},
        )


LambdaInvokeFn = Callable[[str, dict[str, Any]], Any]


class LambdaExecutorPlugin(ToolExecutorPlugin):
    """Serverless executor invoking AWS Lambda or custom serverless function handlers."""

    name: str = "lambda"

    def __init__(
        self,
        *,
        function_prefix: str = "harness-",
        region_name: str = "us-east-1",
        invoke_fn: LambdaInvokeFn | None = None,
        name: str = "lambda",
        enabled: bool = True,
        priority: int = 40,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.function_prefix = function_prefix
        self.region_name = region_name
        self._invoke_fn = invoke_fn
        self._boto_client: Any = None

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "function_prefix" in cfg:
            self.function_prefix = str(cfg["function_prefix"])
        if "region_name" in cfg:
            self.region_name = str(cfg["region_name"])
        if self._invoke_fn is None:
            try:
                boto3 = importlib.import_module("boto3")
                self._boto_client = boto3.client("lambda", region_name=self.region_name)
            except ImportError:
                self._boto_client = None

    async def shutdown(self) -> None:
        self._boto_client = None

    async def health_check(self) -> dict[str, Any]:
        ready = self._invoke_fn is not None or self._boto_client is not None
        return {
            "status": "healthy" if ready else "degraded",
            "executor": self.name,
            "region": self.region_name,
        }

    async def execute(
        self,
        tool: ToolSpec,
        args: dict[str, Any],
        timeout_ms: int,
        session_state: dict[str, Any],
    ) -> ToolExecutionResult:
        t0 = time.monotonic()
        fn_name = f"{self.function_prefix}{tool.name}"
        payload = {"tool": tool.name, "args": args, "session_state": session_state}
        try:
            with anyio.fail_after(max(1, timeout_ms) / 1000.0):
                if self._invoke_fn is not None:
                    raw = self._invoke_fn(fn_name, payload)
                    if inspect.isawaitable(raw):
                        raw = await raw
                elif self._boto_client is not None:
                    resp = await anyio.to_thread.run_sync(
                        functools.partial(
                            self._boto_client.invoke,
                            FunctionName=fn_name,
                            InvocationType="RequestResponse",
                            Payload=json.dumps(payload).encode("utf-8"),
                        )
                    )
                    if resp.get("FunctionError"):
                        raise RuntimeError(f"Lambda FunctionError: {resp.get('FunctionError')}")
                    raw = json.loads(resp["Payload"].read().decode("utf-8"))
                else:
                    raise RuntimeError("LambdaExecutorPlugin requires boto3 or invoke_fn")
        except TimeoutError:
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.TOOL_TIMEOUT,
                error_detail=f"Lambda '{fn_name}' timed out after {timeout_ms}ms",
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.TOOL_ERROR,
                error_detail=f"{type(exc).__name__}: {exc}",
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
            )

        return _normalize_output(
            tool=tool,
            output=raw,
            latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
            executor_name=self.name,
            metadata={"function_name": fn_name},
        )


ContainerRunnerFn = Callable[[str, str, dict[str, Any], int], Any]


class ContainerExecutorPlugin(ToolExecutorPlugin):
    """Isolated container sandbox executor (`docker run --network=none` or custom runner)."""

    name: str = "container"

    def __init__(
        self,
        *,
        image: str = "python:3.11-slim",
        network_disabled: bool = True,
        mem_limit: str = "256m",
        runner: ContainerRunnerFn | None = None,
        name: str = "container",
        enabled: bool = True,
        priority: int = 50,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.image = image
        self.network_disabled = network_disabled
        self.mem_limit = mem_limit
        self._runner = runner

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "image" in cfg:
            self.image = str(cfg["image"])
        if "network_disabled" in cfg:
            self.network_disabled = bool(cfg["network_disabled"])
        if "mem_limit" in cfg:
            self.mem_limit = str(cfg["mem_limit"])

    async def shutdown(self) -> None:
        return None

    async def health_check(self) -> dict[str, Any]:
        return {
            "status": "healthy",
            "executor": self.name,
            "image": self.image,
            "network_disabled": self.network_disabled,
        }

    async def execute(
        self,
        tool: ToolSpec,
        args: dict[str, Any],
        timeout_ms: int,
        session_state: dict[str, Any],
    ) -> ToolExecutionResult:
        del session_state
        t0 = time.monotonic()
        try:
            with anyio.fail_after(max(1, timeout_ms) / 1000.0):
                if self._runner is not None:
                    raw = self._runner(self.image, tool.name, args, timeout_ms)
                    if inspect.isawaitable(raw):
                        raw = await raw
                else:
                    cmd = ["docker", "run", "--rm", "-i", f"--memory={self.mem_limit}"]
                    if self.network_disabled:
                        cmd.append("--network=none")
                    cmd.extend([self.image, "python", "-m", tool.name])
                    res = await anyio.run_process(
                        cmd, input=json.dumps(args).encode("utf-8")
                    )
                    if res.returncode != 0:
                        err_txt = res.stderr.decode("utf-8", errors="replace").strip()
                        raise RuntimeError(err_txt or f"Container exit code {res.returncode}")
                    out_txt = res.stdout.decode("utf-8", errors="replace").strip()
                    raw = json.loads(out_txt) if out_txt else None
        except TimeoutError:
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.TOOL_TIMEOUT,
                error_detail=f"Container tool '{tool.name}' timed out after {timeout_ms}ms",
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolExecutionResult(
                ok=False,
                error=ReasonCode.TOOL_ERROR,
                error_detail=f"{type(exc).__name__}: {exc}",
                latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
                executor_name=self.name,
            )

        return _normalize_output(
            tool=tool,
            output=raw,
            latency_ms=max(0.0, (time.monotonic() - t0) * 1000.0),
            executor_name=self.name,
            metadata={"image": self.image, "network_disabled": self.network_disabled},
        )


__all__ = [
    "ContainerExecutorPlugin",
    "ContainerRunnerFn",
    "DistributedExecutorPlugin",
    "DistributedSubmitFn",
    "LambdaExecutorPlugin",
    "LambdaInvokeFn",
    "ProcessPoolExecutorPlugin",
    "ThreadPoolExecutorPlugin",
    "ToolExecutionResult",
    "ToolExecutorPlugin",
]
