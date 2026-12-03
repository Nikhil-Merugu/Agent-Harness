"""Tool executor: enforces anyio timeouts, normalizes exceptions, validates outputs."""
from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable
from typing import Any

import anyio
import anyio.to_thread
from pydantic import BaseModel

from harness.core.hashing import canonical_json
from harness.core.models import ReasonCode, ToolOutcome
from harness.tools.registry import ToolSpec


def _validate_json_output(output: Any, *, max_bytes: int) -> Any:
    """Verify output is JSON-serializable and within size limits."""
    normalized = output.model_dump(mode="python") if isinstance(output, BaseModel) else output
    canonical_json(normalized, max_bytes=max_bytes)
    return normalized


class ToolExecutor:
    """Runs sync and async tool functions safely under anyio timeout and retry rules."""

    def __init__(
        self,
        *,
        retry_backoff_ms: float = 0.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if retry_backoff_ms < 0:
            raise ValueError(f"retry_backoff_ms must be >= 0, got {retry_backoff_ms}")
        self._retry_backoff_ms = retry_backoff_ms
        self._monotonic = monotonic

    async def run(self, spec: ToolSpec, validated_args: dict[str, Any]) -> tuple[ToolOutcome, float]:
        max_attempts = 1 + (spec.retries if spec.is_retryable else 0)
        start = self._monotonic()
        last_outcome = ToolOutcome(
            ok=False,
            error=ReasonCode.TOOL_ERROR,
            error_detail="Tool did not execute",
        )

        for attempt in range(max_attempts):
            last_outcome = await self._run_once(spec, validated_args)
            if last_outcome.ok or last_outcome.error is ReasonCode.OUTPUT_TOO_LARGE:
                break
            if attempt + 1 < max_attempts and self._retry_backoff_ms > 0:
                await anyio.sleep(self._retry_backoff_ms / 1000.0)

        elapsed_ms = max(0.0, (self._monotonic() - start) * 1000.0)
        return last_outcome, elapsed_ms

    async def _run_once(self, spec: ToolSpec, validated_args: dict[str, Any]) -> ToolOutcome:
        timeout_s = spec.timeout_ms / 1000.0
        try:
            with anyio.fail_after(timeout_s):
                if inspect.iscoroutinefunction(spec.fn):
                    output = await spec.fn(**validated_args)
                else:
                    bound = functools.partial(spec.fn, **validated_args)
                    output = await anyio.to_thread.run_sync(bound, abandon_on_cancel=True)
        except TimeoutError:
            return ToolOutcome(
                ok=False,
                error=ReasonCode.TOOL_TIMEOUT,
                error_detail=f"Tool '{spec.name}' timed out after {spec.timeout_ms}ms",
            )
        except Exception as exc:  # noqa: BLE001 - tool isolation boundary
            return ToolOutcome(
                ok=False,
                error=ReasonCode.TOOL_ERROR,
                error_detail=f"{type(exc).__name__}: {exc}",
            )

        if isinstance(output, str):
            size = len(output.encode("utf-8", errors="replace"))
            if size > spec.max_output_bytes:
                return ToolOutcome(
                    ok=False,
                    error=ReasonCode.OUTPUT_TOO_LARGE,
                    error_detail=(
                        f"Output size ({size} bytes) exceeds limit ({spec.max_output_bytes} bytes)"
                    ),
                )

        try:
            _validate_json_output(output, max_bytes=spec.max_output_bytes)
        except ValueError as exc:
            if "max_bytes" in str(exc):
                return ToolOutcome(
                    ok=False,
                    error=ReasonCode.OUTPUT_TOO_LARGE,
                    error_detail=str(exc),
                )
            return ToolOutcome(
                ok=False,
                error=ReasonCode.TOOL_ERROR,
                error_detail=f"Tool output is not JSON-serializable: {exc}",
            )
        except TypeError as exc:
            return ToolOutcome(
                ok=False,
                error=ReasonCode.TOOL_ERROR,
                error_detail=f"Tool output is not JSON-serializable: {exc}",
            )

        return ToolOutcome(ok=True, output=output)
