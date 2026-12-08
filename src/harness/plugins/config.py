"""Declarative YAML plugin configuration, `${ENV_VAR}` resolution, validation & hot-reload."""
from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness.cache import CacheBackend, MemoryCache, RedisCache, SQLiteCache
from harness.plugins.base import Plugin, PluginRegistry, PluginType
from harness.plugins.executors import (
    ContainerExecutorPlugin,
    DistributedExecutorPlugin,
    LambdaExecutorPlugin,
    ProcessPoolExecutorPlugin,
    ThreadPoolExecutorPlugin,
    ToolExecutorPlugin,
)
from harness.plugins.guards import (
    CostGuard,
    DataPolicyGuard,
    GuardPlugin,
    LLMClassifierGuard,
    RateLimitGuard,
    SemanticSimilarityGuard,
)
from harness.plugins.memory import (
    ChromaMemoryPlugin,
    CloudMem0MemoryPlugin,
    LocalMem0MemoryPlugin,
    MemoryPlugin,
    PgVectorMemoryPlugin,
    PineconeMemoryPlugin,
    RedisVectorMemoryPlugin,
    WeaviateMemoryPlugin,
)
from harness.plugins.trace_writers import (
    CloudflareLogpushTraceWriterPlugin,
    DatadogTraceWriterPlugin,
    JsonlTraceWriterPlugin,
    KafkaTraceWriterPlugin,
    LokiTraceWriterPlugin,
    MultiplexTraceWriter,
    S3TraceWriterPlugin,
    TraceWriterPlugin,
    WebhookTraceWriterPlugin,
)

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class EnvSubstitutionError(ValueError):
    """Raised when a strict `${ENV_VAR}` placeholder has no value in `os.environ`."""


def substitute_env_vars(
    value: Any,
    *,
    environ: Mapping[str, str] | None = None,
    strict: bool = False,
) -> Any:
    """Recursively expand `${VAR}` and `${VAR:-default}` placeholders in parsed YAML data."""
    env = os.environ if environ is None else environ
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default = match.group(2)
            if var_name in env and env[var_name] != "":
                return env[var_name]
            if default is not None:
                return default
            if strict:
                raise EnvSubstitutionError(f"Missing required environment variable ${{{var_name}}}")
            return match.group(0)

        return _ENV_VAR_RE.sub(_repl, value)
    if isinstance(value, list):
        return [substitute_env_vars(item, environ=env, strict=strict) for item in value]
    if isinstance(value, dict):
        return {
            k: substitute_env_vars(v, environ=env, strict=strict)
            for k, v in value.items()
        }
    return value


class CacheBackendPlugin(Plugin):
    """Adapts `SQLiteCache`, `RedisCache`, or `MemoryCache` as a lifecycle-managed `Plugin`."""

    plugin_type: PluginType = PluginType.CACHE
    name: str = "sqlite"

    def __init__(
        self,
        *,
        name: str = "sqlite",
        url: str | None = None,
        path: str = ".harness/cache.db",
        enabled: bool = True,
        priority: int = 5,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.url = url
        self.path = path
        self.backend: CacheBackend | None = None

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if "url" in cfg:
            self.url = str(cfg["url"])
        if "path" in cfg:
            self.path = str(cfg["path"])
        if self.name == "memory" or (self.url == "memory://"):
            self.backend = MemoryCache()
        elif self.name == "redis" or (self.url and self.url.startswith(("redis://", "rediss://"))):
            self.backend = RedisCache(self.url or "redis://localhost:6379/0")
        else:
            raw = self.url[len("sqlite:///") :] if self.url and self.url.startswith("sqlite:///") else self.path
            self.backend = SQLiteCache(raw)

    async def shutdown(self) -> None:
        if self.backend is not None:
            await self.backend.close()
            self.backend = None

    async def reconfigure(self, config: dict[str, Any] | None = None) -> bool:
        """Preserve open cache pool during hot-reload when URL/path is unchanged."""
        cfg = config or {}
        next_url = str(cfg["url"]) if "url" in cfg else self.url
        next_path = str(cfg["path"]) if "path" in cfg else self.path
        if self.backend is not None and next_url == self.url and next_path == self.path:
            self._config = dict(cfg)
            return True
        return False

    async def health_check(self) -> dict[str, Any]:
        return {
            "status": "healthy" if self.backend is not None else "degraded",
            "cache": self.name,
            "backend": type(self.backend).__name__ if self.backend else None,
        }


class PluginEntryConfig(BaseModel):
    """Single plugin declaration inside `harness` YAML config."""

    model_config = ConfigDict(extra="forbid")

    type: PluginType
    name: str = Field(min_length=1)
    enabled: bool = True
    priority: int = 100
    dependencies: list[str] = Field(default_factory=list)
    version: str = "1.0.0"
    min_version: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


class HarnessPluginsYAMLConfig(BaseModel):
    """Validated top-level YAML configuration (`plugins` + specialized role slots)."""

    model_config = ConfigDict(extra="forbid")

    version: str = "3.0"
    plugins: list[PluginEntryConfig] = Field(default_factory=list)
    cache_primary: PluginEntryConfig | None = None
    cache_fallback: PluginEntryConfig | None = None
    tool_executor: PluginEntryConfig | None = None
    guards: list[PluginEntryConfig] = Field(default_factory=list)
    memory: PluginEntryConfig | None = None
    trace: list[PluginEntryConfig] = Field(default_factory=list)
    providers: dict[str, Any] = Field(default_factory=dict)

    def iter_all_entries(self) -> list[tuple[str, PluginEntryConfig]]:
        out: list[tuple[str, PluginEntryConfig]] = []
        if self.cache_primary is not None:
            out.append(("cache_primary", self.cache_primary))
        if self.cache_fallback is not None:
            out.append(("cache_fallback", self.cache_fallback))
        if self.tool_executor is not None:
            out.append(("tool_executor", self.tool_executor))
        if self.memory is not None:
            out.append(("memory", self.memory))
        for g in self.guards:
            out.append(("guards", g))
        for t in self.trace:
            out.append(("trace", t))
        for p in self.plugins:
            out.append(("plugins", p))
        return out


PluginFactory = Callable[[PluginEntryConfig], Plugin]


def default_plugin_factories() -> dict[tuple[PluginType, str], PluginFactory]:
    """Return built-in factory registry for all first-party v3.0 plugins."""
    return {
        # Cache plugins
        (PluginType.CACHE, "sqlite"): lambda e: CacheBackendPlugin(
            name="sqlite",
            url=e.config.get("url"),
            path=str(e.config.get("path", ".harness/cache.db")),
            enabled=e.enabled,
            priority=e.priority,
        ),
        (PluginType.CACHE, "redis"): lambda e: CacheBackendPlugin(
            name="redis",
            url=str(e.config.get("url", "redis://localhost:6379/0")),
            enabled=e.enabled,
            priority=e.priority,
        ),
        (PluginType.CACHE, "memory"): lambda e: CacheBackendPlugin(
            name="memory",
            enabled=e.enabled,
            priority=e.priority,
        ),
        # Executor plugins
        (PluginType.EXECUTOR, "thread_pool"): lambda e: ThreadPoolExecutorPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.EXECUTOR, "process_pool"): lambda e: ProcessPoolExecutorPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.EXECUTOR, "distributed"): lambda e: DistributedExecutorPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.EXECUTOR, "lambda"): lambda e: LambdaExecutorPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.EXECUTOR, "container"): lambda e: ContainerExecutorPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        # Guard plugins
        (PluginType.GUARD, "data_policy"): lambda e: DataPolicyGuard(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.GUARD, "cost_guard"): lambda e: CostGuard(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.GUARD, "rate_limit"): lambda e: RateLimitGuard(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.GUARD, "semantic_similarity"): lambda e: SemanticSimilarityGuard(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.GUARD, "llm_classifier"): lambda e: LLMClassifierGuard(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        # Memory plugins
        (PluginType.MEMORY, "local_mem0"): lambda e: LocalMem0MemoryPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, connection_params=e.config
        ),
        (PluginType.MEMORY, "cloud_mem0"): lambda e: CloudMem0MemoryPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, connection_params=e.config
        ),
        (PluginType.MEMORY, "chroma"): lambda e: ChromaMemoryPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, connection_params=e.config
        ),
        (PluginType.MEMORY, "pgvector"): lambda e: PgVectorMemoryPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, connection_params=e.config
        ),
        (PluginType.MEMORY, "pinecone"): lambda e: PineconeMemoryPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, connection_params=e.config
        ),
        (PluginType.MEMORY, "weaviate"): lambda e: WeaviateMemoryPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, connection_params=e.config
        ),
        (PluginType.MEMORY, "redis_vector"): lambda e: RedisVectorMemoryPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, connection_params=e.config
        ),
        # Trace writer plugins
        (PluginType.TRACE_WRITER, "jsonl"): lambda e: JsonlTraceWriterPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.TRACE_WRITER, "s3"): lambda e: S3TraceWriterPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.TRACE_WRITER, "datadog"): lambda e: DatadogTraceWriterPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.TRACE_WRITER, "cloudflare_logpush"): lambda e: CloudflareLogpushTraceWriterPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.TRACE_WRITER, "loki"): lambda e: LokiTraceWriterPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.TRACE_WRITER, "kafka"): lambda e: KafkaTraceWriterPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
        (PluginType.TRACE_WRITER, "webhook"): lambda e: WebhookTraceWriterPlugin(
            name=e.name, enabled=e.enabled, priority=e.priority, **e.config
        ),
    }


_REQUIRED_PLUGIN_CONFIG_KEYS: dict[tuple[PluginType, str], tuple[str, ...]] = {
    (PluginType.TRACE_WRITER, "s3"): ("bucket",),
    (PluginType.TRACE_WRITER, "cloudflare_logpush"): ("endpoint",),
    (PluginType.TRACE_WRITER, "webhook"): ("endpoint",),
    (PluginType.TRACE_WRITER, "kafka"): ("topic",),
}


def _parse_version_tuple(raw: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in raw.strip().lstrip("v").split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


@dataclass(frozen=True)
class ConfigValidationResult:
    valid: bool
    plugin_count: int
    init_order: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "plugin_count": self.plugin_count,
            "init_order": list(self.init_order),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def load_plugin_yaml_config(
    path: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
    strict_env: bool = False,
) -> HarnessPluginsYAMLConfig:
    """Parse YAML, expand `${ENV_VAR}` placeholders, and validate schema strictly."""
    raw_text = Path(path).read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw_text) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Plugin config {path} must define a YAML mapping")
    expanded = substitute_env_vars(loaded, environ=environ, strict=strict_env)
    return HarnessPluginsYAMLConfig.model_validate(expanded)


def validate_plugin_config_file(
    path: str | Path,
    *,
    factories: Mapping[tuple[PluginType, str], PluginFactory] | None = None,
    environ: Mapping[str, str] | None = None,
    strict_env: bool = False,
) -> ConfigValidationResult:
    """Validate declarative YAML syntax, plugin availability, required fields, versions, & DAG."""
    errors: list[str] = []
    warnings: list[str] = []
    factory_map = dict(default_plugin_factories())
    if factories:
        factory_map.update(factories)

    try:
        cfg = load_plugin_yaml_config(path, environ=environ, strict_env=strict_env)
    except (OSError, TypeError, yaml.YAMLError, EnvSubstitutionError, ValidationError) as exc:
        return ConfigValidationResult(valid=False, plugin_count=0, errors=[str(exc)])

    registry = PluginRegistry()
    seen_entries = cfg.iter_all_entries()

    for slot, entry in seen_entries:
        key = (entry.type, entry.name)
        factory = factory_map.get(key)
        if factory is None:
            errors.append(
                f"[{slot}] Unknown plugin '{entry.type.value}:{entry.name}'"
            )
            continue

        if entry.enabled:
            for req_key in _REQUIRED_PLUGIN_CONFIG_KEYS.get(key, ()):
                val = entry.config.get(req_key)
                if val is None or (isinstance(val, str) and not val.strip()):
                    errors.append(
                        f"[{slot}] Plugin '{entry.type.value}:{entry.name}' missing required config field {req_key!r}"
                    )

        try:
            instance = factory(entry)
            instance.dependencies = tuple(entry.dependencies)
            instance.version = entry.version
            if entry.min_version and _parse_version_tuple(instance.version) < _parse_version_tuple(
                entry.min_version
            ):
                errors.append(
                    f"[{slot}] Plugin '{entry.type.value}:{entry.name}' version {instance.version} "
                    f"< required min_version {entry.min_version}"
                )
            registry.register(instance, replace=True)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"[{slot}] Invalid configuration for '{entry.type.value}:{entry.name}': {exc}")

    init_order: list[str] = []
    if not errors:
        try:
            ordered = registry.resolve_order(enabled_only=True)
            init_order = [p.plugin_id for p in ordered]
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

    return ConfigValidationResult(
        valid=len(errors) == 0,
        plugin_count=len(seen_entries),
        init_order=init_order,
        errors=errors,
        warnings=warnings,
    )


class PluginManager:
    """Manages lifecycle initialization, role extraction, & hot-reload from declarative YAML."""

    def __init__(
        self,
        config: HarnessPluginsYAMLConfig,
        *,
        source_path: Path | None = None,
        factories: Mapping[tuple[PluginType, str], PluginFactory] | None = None,
    ) -> None:
        self.config = config
        self.source_path = source_path
        self._factories = dict(default_plugin_factories())
        if factories:
            self._factories.update(factories)
        self.registry = PluginRegistry()
        self.cache_primary: CacheBackend | None = None
        self.cache_fallback: CacheBackend | None = None
        self.tool_executor: ToolExecutorPlugin | None = None
        self.guard_plugins: list[GuardPlugin] = []
        self.memory_plugin: MemoryPlugin | None = None
        self.trace_multiplexer: MultiplexTraceWriter | None = None

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        factories: Mapping[tuple[PluginType, str], PluginFactory] | None = None,
        environ: Mapping[str, str] | None = None,
        strict_env: bool = False,
    ) -> PluginManager:
        resolved = Path(path)
        cfg = load_plugin_yaml_config(resolved, environ=environ, strict_env=strict_env)
        return cls(cfg, source_path=resolved, factories=factories)

    def _instantiate_entry(self, entry: PluginEntryConfig) -> Plugin:
        key = (entry.type, entry.name)
        factory = self._factories.get(key)
        if factory is None:
            raise ValueError(f"Unknown plugin '{entry.type.value}:{entry.name}'")
        plugin = factory(entry)
        plugin.dependencies = tuple(entry.dependencies)
        plugin.version = entry.version
        plugin._config = dict(entry.config)
        return plugin

    async def start(self) -> PluginRegistry:
        """Instantiate and initialize all configured plugins in topological dependency order."""
        self.registry = PluginRegistry()
        configs_by_id: dict[str, dict[str, Any]] = {}

        slot_instances: dict[str, list[Plugin]] = {
            "cache_primary": [],
            "cache_fallback": [],
            "tool_executor": [],
            "guards": [],
            "memory": [],
            "trace": [],
            "plugins": [],
        }

        for slot, entry in self.config.iter_all_entries():
            plugin = self._instantiate_entry(entry)
            self.registry.register(plugin, replace=True)
            configs_by_id[plugin.plugin_id] = dict(entry.config)
            slot_instances[slot].append(plugin)

        await self.registry.initialize_all(configs_by_id)

        # Resolve role bindings cleanly from initialized plugins
        if slot_instances["cache_primary"]:
            prim = slot_instances["cache_primary"][0]
            if isinstance(prim, CacheBackendPlugin):
                self.cache_primary = prim.backend
        elif (
            (caches := list(self.registry.list(PluginType.CACHE, enabled_only=True)))
            and isinstance(caches[0], CacheBackendPlugin)
        ):
            self.cache_primary = caches[0].backend

        if slot_instances["cache_fallback"]:
            fb = slot_instances["cache_fallback"][0]
            if isinstance(fb, CacheBackendPlugin):
                self.cache_fallback = fb.backend

        if slot_instances["tool_executor"]:
            ex = slot_instances["tool_executor"][0]
            if isinstance(ex, ToolExecutorPlugin) and ex.enabled:
                self.tool_executor = ex
        elif (
            (executors := list(self.registry.list(PluginType.EXECUTOR, enabled_only=True)))
            and isinstance(executors[0], ToolExecutorPlugin)
        ):
            self.tool_executor = executors[0]

        self.guard_plugins = sorted(
            [
                p
                for p in self.registry.list(PluginType.GUARD, enabled_only=True)
                if isinstance(p, GuardPlugin)
            ],
            key=lambda g: (g.priority, g.name),
        )

        if slot_instances["memory"]:
            mem = slot_instances["memory"][0]
            if isinstance(mem, MemoryPlugin) and mem.enabled:
                self.memory_plugin = mem
        elif (
            (mems := list(self.registry.list(PluginType.MEMORY, enabled_only=True)))
            and isinstance(mems[0], MemoryPlugin)
        ):
            self.memory_plugin = mems[0]

        writers = [
            p
            for p in self.registry.list(PluginType.TRACE_WRITER, enabled_only=True)
            if isinstance(p, TraceWriterPlugin)
        ]
        if writers:
            self.trace_multiplexer = MultiplexTraceWriter(writers=writers)

        return self.registry

    async def hot_reload(
        self,
        path: str | Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        strict_env: bool = False,
    ) -> dict[str, Any]:
        """Reload YAML config, reconfigure supporting plugins live, & update guard ordering."""
        target = Path(path) if path is not None else self.source_path
        if target is None:
            raise ValueError("hot_reload requires a YAML source_path")
        new_cfg = load_plugin_yaml_config(target, environ=environ, strict_env=strict_env)
        self.config = new_cfg

        reconfigured: list[str] = []
        replaced: list[str] = []
        for _slot, entry in new_cfg.iter_all_entries():
            existing = self.registry.get(entry.type, entry.name)
            if existing is not None:
                existing.enabled = entry.enabled
                existing.priority = entry.priority
                existing.dependencies = tuple(entry.dependencies)
                ok = await existing.reconfigure(entry.config)
                if ok:
                    reconfigured.append(existing.plugin_id)
                    continue
                await existing.shutdown()
            fresh = self._instantiate_entry(entry)
            self.registry.register(fresh, replace=True)
            if fresh.enabled:
                await fresh.initialize(entry.config)
                fresh._initialized = True
            replaced.append(fresh.plugin_id)

        self.guard_plugins = sorted(
            [
                p
                for p in self.registry.list(PluginType.GUARD, enabled_only=True)
                if isinstance(p, GuardPlugin)
            ],
            key=lambda g: (g.priority, g.name),
        )
        return {"reconfigured": reconfigured, "reloaded": replaced}

    async def shutdown(self) -> None:
        if self.trace_multiplexer is not None:
            await self.trace_multiplexer.flush()
        await self.registry.shutdown_all()


def build_plugin_registry_from_entries(entries: Sequence[PluginEntryConfig]) -> PluginRegistry:
    """Helper constructing a validated `PluginRegistry` directly from parsed entries."""
    reg = PluginRegistry()
    factories = default_plugin_factories()
    for entry in entries:
        factory = factories.get((entry.type, entry.name))
        if factory is None:
            raise ValueError(f"Unknown plugin '{entry.type.value}:{entry.name}'")
        inst = factory(entry)
        inst.dependencies = tuple(entry.dependencies)
        inst.version = entry.version
        inst._config = dict(entry.config)
        reg.register(inst, replace=True)
    return reg


__all__ = [
    "CacheBackendPlugin",
    "ConfigValidationResult",
    "EnvSubstitutionError",
    "HarnessPluginsYAMLConfig",
    "PluginEntryConfig",
    "PluginFactory",
    "PluginManager",
    "build_plugin_registry_from_entries",
    "default_plugin_factories",
    "load_plugin_yaml_config",
    "substitute_env_vars",
    "validate_plugin_config_file",
]
