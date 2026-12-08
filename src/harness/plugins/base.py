"""Core v3.0 Plugin base interface, dependency-ordered registry, and async lifecycle hooks."""
from __future__ import annotations

import asyncio
import builtins
import contextlib
import heapq
import inspect
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import Any, Literal


class PluginType(StrEnum):
    """Supported extension categories within the harness plugin system."""

    CACHE = "cache"
    EXECUTOR = "executor"
    GUARD = "guard"
    MEMORY = "memory"
    TRACE_WRITER = "trace_writer"
    PROVIDER = "provider"
    CUSTOM = "custom"


class LifecycleHook(StrEnum):
    """Lifecycle events emitted by `Session` / `PluginRegistry`."""

    SESSION_STARTED = "session_started"
    GUARD_TRIGGERED = "guard_triggered"
    TOOL_EXECUTED = "tool_executed"
    RUN_COMPLETED = "run_completed"


HookCallback = Callable[..., Any]


class PluginDependencyError(ValueError):
    """Raised when a plugin declares a missing or unknown dependency."""


class PluginCycleError(ValueError):
    """Raised when plugin dependencies form a cycle."""


class Plugin(ABC):
    """Abstract base class implemented by every `agent-harness` v3.0+ plugin."""

    plugin_type: PluginType = PluginType.CUSTOM
    name: str = "plugin"
    version: str = "1.0.0"
    dependencies: tuple[str, ...] = ()
    enabled: bool = True
    priority: int = 100

    def __init__(
        self,
        *,
        name: str | None = None,
        version: str | None = None,
        dependencies: Sequence[str] | None = None,
        enabled: bool = True,
        priority: int | None = None,
    ) -> None:
        if name is not None:
            self.name = name
        if version is not None:
            self.version = version
        if dependencies is not None:
            self.dependencies = tuple(dependencies)
        self.enabled = enabled
        if priority is not None:
            self.priority = priority
        self._config: dict[str, Any] = {}
        self._initialized: bool = False

    @property
    def plugin_id(self) -> str:
        return f"{self.plugin_type.value}:{self.name}"

    @abstractmethod
    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        """Initialize plugin resources (pools, clients, models, connections)."""

    @abstractmethod
    async def shutdown(self) -> None:
        """Release plugin resources gracefully during teardown."""

    @abstractmethod
    async def health_check(self) -> dict[str, Any]:
        """Return health status dict (`status`: 'healthy' | 'degraded' | 'unhealthy')."""

    async def reconfigure(self, config: dict[str, Any] | None = None) -> bool:
        """Hot-reload configuration without full shutdown where supported."""
        self._config = dict(config or {})
        return False


class PluginRegistry:
    """Central registry with topological dependency ordering and sync/async lifecycle hooks."""

    def __init__(self) -> None:
        self._plugins: dict[tuple[PluginType, str], Plugin] = {}
        self._hooks: dict[LifecycleHook, builtins.list[HookCallback]] = defaultdict(list)
        self._init_order: builtins.list[tuple[PluginType, str]] = []

    def register(self, plugin: Plugin, *, replace: bool = False) -> Plugin:
        key = (plugin.plugin_type, plugin.name)
        if not replace and key in self._plugins:
            raise ValueError(
                f"Plugin '{plugin.plugin_type.value}:{plugin.name}' is already registered"
            )
        self._plugins[key] = plugin
        return plugin

    def unregister(self, plugin_type: PluginType | str, name: str) -> Plugin | None:
        ptype = PluginType(plugin_type)
        key = (ptype, name)
        if key in self._init_order:
            self._init_order.remove(key)
        return self._plugins.pop(key, None)

    def get(self, plugin_type: PluginType | str, name: str) -> Plugin | None:
        return self._plugins.get((PluginType(plugin_type), name))

    def require(self, plugin_type: PluginType | str, name: str) -> Plugin:
        found = self.get(plugin_type, name)
        if found is None:
            raise KeyError(f"Plugin '{PluginType(plugin_type).value}:{name}' is not registered")
        return found

    def list(
        self,
        plugin_type: PluginType | str | None = None,
        *,
        enabled_only: bool = False,
    ) -> builtins.list[Plugin]:
        ptype = PluginType(plugin_type) if plugin_type is not None else None
        items = [
            p
            for (pt, _name), p in self._plugins.items()
            if (ptype is None or pt is ptype) and (not enabled_only or p.enabled)
        ]
        items.sort(key=lambda p: (p.priority, p.plugin_type.value, p.name))
        return items

    def _resolve_dep_key(
        self,
        dep: str,
        by_type_name: dict[tuple[PluginType, str], Plugin],
        by_name: dict[str, builtins.list[tuple[PluginType, str]]],
        dependent_label: str,
    ) -> tuple[PluginType, str]:
        if ":" in dep:
            raw_t, raw_n = dep.split(":", 1)
            try:
                ptype = PluginType(raw_t.strip())
            except ValueError as exc:
                raise PluginDependencyError(
                    f"Plugin '{dependent_label}' declares invalid dependency type in {dep!r}"
                ) from exc
            key = (ptype, raw_n.strip())
            if key not in by_type_name:
                raise PluginDependencyError(
                    f"Plugin '{dependent_label}' depends on missing plugin {dep!r}"
                )
            return key

        matches = by_name.get(dep.strip(), [])
        if not matches:
            raise PluginDependencyError(
                f"Plugin '{dependent_label}' depends on missing plugin {dep!r}"
            )
        if len(matches) > 1:
            raise PluginDependencyError(
                f"Plugin '{dependent_label}' has ambiguous dependency {dep!r}; use '<type>:<name>'"
            )
        return matches[0]

    def resolve_order(
        self,
        *,
        enabled_only: bool = True,
    ) -> builtins.list[Plugin]:
        """Return plugins sorted in valid topological initialization order (priority tie-broken)."""
        selected = {
            key: plugin
            for key, plugin in self._plugins.items()
            if not enabled_only or plugin.enabled
        }
        by_name: dict[str, builtins.list[tuple[PluginType, str]]] = defaultdict(list)
        for key in selected:
            by_name[key[1]].append(key)

        in_degree: dict[tuple[PluginType, str], int] = {key: 0 for key in selected}
        dependents: dict[tuple[PluginType, str], builtins.list[tuple[PluginType, str]]] = defaultdict(list)

        for key, plugin in selected.items():
            for raw_dep in plugin.dependencies:
                dep_key = self._resolve_dep_key(
                    raw_dep, selected, by_name, dependent_label=plugin.plugin_id
                )
                if dep_key == key:
                    raise PluginCycleError(f"Plugin '{plugin.plugin_id}' cannot depend on itself")
                in_degree[key] += 1
                dependents[dep_key].append(key)

        # Min-heap keyed by (priority, plugin_type, name) for deterministic Kahn's topological sort
        heap: builtins.list[tuple[int, str, str]] = [
            (selected[k].priority, k[0].value, k[1]) for k, deg in in_degree.items() if deg == 0
        ]
        heapq.heapify(heap)

        ordered: builtins.list[Plugin] = []
        while heap:
            _prio, t_str, name = heapq.heappop(heap)
            k = (PluginType(t_str), name)
            ordered.append(selected[k])
            for nxt in dependents.get(k, ()):
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    p_nxt = selected[nxt]
                    heapq.heappush(heap, (p_nxt.priority, nxt[0].value, nxt[1]))

        if len(ordered) != len(selected):
            remaining = sorted(
                selected[k].plugin_id for k, deg in in_degree.items() if deg > 0
            )
            raise PluginCycleError(f"Cyclic plugin dependencies detected: {', '.join(remaining)}")

        return ordered

    async def initialize_all(
        self,
        configs: dict[str, dict[str, Any]] | None = None,
    ) -> builtins.list[Plugin]:
        """Initialize all enabled plugins in dependency-resolved order."""
        cfg_map = configs or {}
        ordered = self.resolve_order(enabled_only=True)
        for plugin in ordered:
            key = (plugin.plugin_type, plugin.name)
            if plugin._initialized:
                continue
            cfg = cfg_map.get(plugin.plugin_id) or cfg_map.get(plugin.name) or plugin._config
            await plugin.initialize(cfg)
            plugin._config = dict(cfg)
            plugin._initialized = True
            if key not in self._init_order:
                self._init_order.append(key)
        return ordered

    async def shutdown_all(self) -> None:
        """Shutdown initialized plugins cleanly in reverse initialization order."""
        order = builtins.list(reversed(self._init_order))
        self._init_order.clear()
        for key in order:
            plugin = self._plugins.get(key)
            if plugin is None:
                continue
            with contextlib.suppress(Exception):
                await plugin.shutdown()
            plugin._initialized = False

    async def health_check_all(self) -> dict[str, Any]:
        """Run `health_check()` across all enabled plugins and summarize health status."""
        results: dict[str, dict[str, Any]] = {}
        overall: Literal["healthy", "degraded", "unhealthy"] = "healthy"
        for plugin in self.list(enabled_only=True):
            try:
                res = dict(await plugin.health_check())
            except Exception as exc:  # noqa: BLE001
                res = {"status": "unhealthy", "error": str(exc)}
            st = str(res.get("status", "healthy"))
            if st == "unhealthy":
                overall = "unhealthy"
            elif st == "degraded" and overall == "healthy":
                overall = "degraded"
            results[plugin.plugin_id] = res
        return {"status": overall, "plugins": results}

    def on(self, event: LifecycleHook | str, callback: HookCallback) -> None:
        """Subscribe a sync or async listener to a lifecycle hook event."""
        hook = LifecycleHook(event)
        listeners = self._hooks[hook]
        if callback not in listeners:
            listeners.append(callback)

    def off(self, event: LifecycleHook | str, callback: HookCallback) -> None:
        hook = LifecycleHook(event)
        listeners = self._hooks[hook]
        if callback in listeners:
            listeners.remove(callback)

    async def emit_hook(
        self,
        event: LifecycleHook | str,
        payload: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> int:
        """Dispatch a lifecycle hook to all registered sync and async listeners."""
        hook = LifecycleHook(event)
        data: dict[str, Any] = dict(payload or {})
        data.update(kwargs)
        listeners = builtins.list(self._hooks.get(hook, ()))
        invoked = 0
        for cb in listeners:
            out = cb(hook, data)
            if inspect.isawaitable(out):
                await out
            invoked += 1
        return invoked

    def emit_hook_sync(
        self,
        event: LifecycleHook | str,
        payload: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> int:
        """Best-effort sync dispatcher when invoked outside or at sync teardown boundaries."""
        hook = LifecycleHook(event)
        data: dict[str, Any] = dict(payload or {})
        data.update(kwargs)
        listeners = builtins.list(self._hooks.get(hook, ()))
        if not listeners:
            return 0
        try:
            asyncio.get_running_loop()
            in_running_loop = True
        except RuntimeError:
            in_running_loop = False

        if not in_running_loop:
            return int(asyncio.run(self.emit_hook(hook, data)))

        invoked = 0
        for cb in listeners:
            out = cb(hook, data)
            if inspect.isawaitable(out):
                # Close unawaited coroutine only if caller used sync hook inside active loop
                if hasattr(out, "close"):
                    with contextlib.suppress(Exception):
                        out.close()
                continue
            invoked += 1
        return invoked


__all__ = [
    "HookCallback",
    "LifecycleHook",
    "Plugin",
    "PluginCycleError",
    "PluginDependencyError",
    "PluginRegistry",
    "PluginType",
]
