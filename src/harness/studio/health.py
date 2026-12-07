"""Production `/health` readiness & liveness checks for Kubernetes and orchestrators."""
from __future__ import annotations

import importlib
import time
from pathlib import Path
from typing import Any

import anyio

from harness.cache.base import CacheBackend
from harness.cache.sqlite import SQLiteCache


async def check_cache(
    cache: CacheBackend | None,
    *,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Probe the configured tool cache (`SQLiteCache`, `RedisCache`, or `MemoryCache`)."""
    if cache is None:
        return {"status": "healthy", "configured": False, "backend": "none"}

    backend = type(cache).__name__
    t0 = time.perf_counter()
    try:
        with anyio.fail_after(timeout_s):
            if isinstance(cache, SQLiteCache):
                ok = await anyio.to_thread.run_sync(cache.ping)
                if not ok:
                    return {
                        "status": "unhealthy",
                        "configured": True,
                        "backend": backend,
                        "error": "SQLite SELECT 1 returned false",
                    }
            else:
                await cache.get("__harness_healthcheck__")
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "unhealthy",
            "configured": True,
            "backend": backend,
            "error": str(exc),
        }

    return {
        "status": "healthy",
        "configured": True,
        "backend": backend,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


async def check_mem0(
    adapter: Any | None = None,
    *,
    workspace_dir: Path | None = None,
    settings: Any | None = None,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Check Mem0 persistent memory & vector store availability."""
    backend_mode = getattr(settings, "mem0_backend", "local") if settings is not None else "local"
    qdrant_url = getattr(settings, "qdrant_url", None) if settings is not None else None

    if adapter is not None:
        try:
            with anyio.fail_after(timeout_s):
                ping_fn = getattr(adapter, "ping", None)
                if callable(ping_fn):
                    res = ping_fn()
                    if hasattr(res, "__await__"):
                        res = await res
                    if res is False:
                        return {
                            "status": "unhealthy",
                            "configured": True,
                            "backend": backend_mode,
                            "error": "Mem0 adapter ping returned false",
                        }
                mem_obj = getattr(adapter, "_memory", None) or getattr(adapter, "memory", None)
                if mem_obj is None and getattr(adapter, "config", None) is None:
                    return {
                        "status": "degraded",
                        "configured": True,
                        "backend": backend_mode,
                        "detail": "Mem0 client lazy-uninitialized",
                    }
            return {
                "status": "healthy",
                "configured": True,
                "backend": backend_mode,
                "qdrant_url": qdrant_url,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "degraded",
                "configured": True,
                "backend": backend_mode,
                "error": str(exc),
            }

    local_dir = (workspace_dir / ".harness" / "mem0_qdrant") if workspace_dir is not None else None
    configured = bool(qdrant_url or (local_dir is not None and local_dir.exists()))
    return {
        "status": "healthy",
        "configured": configured,
        "backend": backend_mode,
        "qdrant_url": qdrant_url,
    }


async def check_mcp_proxy(
    mcp_proxy: Any | None = None,
    *,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Check attached `MCPProxy` upstream connectivity and degraded fallback state."""
    if mcp_proxy is None:
        return {
            "status": "healthy",
            "configured": False,
            "upstream_status": "not_configured",
        }
    try:
        with anyio.fail_after(timeout_s):
            res = await mcp_proxy.health_check()
        return {"configured": True, **dict(res)}
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "unhealthy",
            "configured": True,
            "upstream_status": "unavailable",
            "error": str(exc),
        }


async def check_trace_dlq(
    dlq: Any | None = None,
    *,
    trace_dir: Path | None = None,
) -> dict[str, Any]:
    """Inspect trace dead letter queue backlog for storage/serialization issues."""
    if dlq is None:
        return {"status": "healthy", "configured": False, "pending_entries": 0}
    try:
        pending = await anyio.to_thread.run_sync(dlq.pending_count)
        failed_total = int(getattr(dlq, "failed_count", pending))
        return {
            "status": "degraded" if pending > 0 else "healthy",
            "configured": True,
            "pending_entries": pending,
            "failed_count": failed_total,
            "path": str(dlq.path) if getattr(dlq, "path", None) is not None else None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "degraded",
            "configured": True,
            "error": str(exc),
            "trace_dir": str(trace_dir) if trace_dir is not None else None,
        }


async def evaluate_health(
    controller: Any,
    *,
    serve_frontend: bool = True,
    timeout_s: float = 2.0,
) -> tuple[int, dict[str, Any]]:
    """Evaluate all subsystems concurrently and return `(http_status_code, health_payload)`."""
    results: dict[str, dict[str, Any]] = {}
    active_provider = "none"

    async def _probe_cache() -> None:
        results["cache"] = await check_cache(controller._harness.cache, timeout_s=timeout_s)

    async def _probe_mem0() -> None:
        results["mem0"] = await check_mem0(
            getattr(controller, "mem0", None),
            workspace_dir=getattr(controller, "workspace_dir", None),
            settings=getattr(controller, "settings", None),
            timeout_s=timeout_s,
        )

    async def _probe_mcp() -> None:
        results["mcp_proxy"] = await check_mcp_proxy(
            getattr(controller, "mcp_proxy", None),
            timeout_s=timeout_s,
        )

    async def _probe_dlq() -> None:
        results["trace_dlq"] = await check_trace_dlq(
            getattr(controller, "trace_dlq", None),
            trace_dir=getattr(controller, "trace_dir", None),
        )

    async def _probe_provider() -> None:
        nonlocal active_provider
        active_provider = await anyio.to_thread.run_sync(
            lambda: controller.vault.active_provider().value
        )

    async with anyio.create_task_group() as tg:
        tg.start_soon(_probe_cache)
        tg.start_soon(_probe_mem0)
        tg.start_soon(_probe_mcp)
        tg.start_soon(_probe_dlq)
        tg.start_soon(_probe_provider)

    statuses = {
        results["cache"]["status"],
        results["mem0"]["status"],
        results["mcp_proxy"]["status"],
        results["trace_dlq"]["status"],
    }
    if "unhealthy" in statuses:
        overall = "unhealthy"
        code = 503
    elif "degraded" in statuses:
        overall = "degraded"
        code = 200
    else:
        overall = "healthy"
        code = 200

    return code, {
        "status": overall,
        "serve_frontend": serve_frontend,
        "active_provider": active_provider,
        "cache": results["cache"],
        "mem0": results["mem0"],
        "mcp_proxy": results["mcp_proxy"],
        "trace_dlq": results["trace_dlq"],
    }


def register_health_routes(
    app: Any,
    controller: Any,
    *,
    serve_frontend: bool = True,
) -> None:
    """Attach `/health` route onto a FastAPI application."""
    responses_mod = importlib.import_module("fastapi.responses")
    JSONResponse = responses_mod.JSONResponse

    async def health() -> Any:
        code, payload = await evaluate_health(controller, serve_frontend=serve_frontend)
        return JSONResponse(status_code=code, content=payload)

    app.add_api_route("/health", health, methods=["GET"])


__all__ = [
    "check_cache",
    "check_mcp_proxy",
    "check_mem0",
    "check_trace_dlq",
    "evaluate_health",
    "register_health_routes",
]
