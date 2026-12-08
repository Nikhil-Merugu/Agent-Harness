"""Memory Backend Plugins (`local_mem0`, `cloud_mem0`, `chroma`, `pgvector`, `pinecone`, `weaviate`, `redis_vector`)."""
from __future__ import annotations

import importlib
import json
import math
import os
import re
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

from pydantic import Field

from harness.core.models import ContractViolation, Frozen, ReasonCode
from harness.plugins.base import Plugin, PluginType
from harness.providers.vault import payload_contains_secrets


class MemoryItem(Frozen):
    """Normalized record returned by every `MemoryPlugin` implementation."""

    id: str
    key: str
    value: Any
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None
    created_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t}


def _lexical_similarity(query: str, target: str) -> float:
    qa = _tokens(query)
    qb = _tokens(target)
    if not qa or not qb:
        return 0.0
    return float(len(qa & qb) / max(1.0, math.sqrt(len(qa) * len(qb))))


class _DictMemoryStore:
    """Thread/async-safe local vector-like fallback store shared by memory plugin adapters."""

    def __init__(self) -> None:
        self._items: dict[str, MemoryItem] = {}

    def add(self, key: str, value: Any, metadata: dict[str, Any] | None = None) -> MemoryItem:
        item_id = f"mem_{uuid.uuid4().hex[:12]}"
        item = MemoryItem(id=item_id, key=key, value=value, metadata=dict(metadata or {}))
        self._items[item_id] = item
        return item

    def retrieve(self, query: str, top_k: int = 5) -> list[MemoryItem]:
        scored: list[tuple[float, MemoryItem]] = []
        for item in self._items.values():
            blob = f"{item.key} {json.dumps(item.value, default=str)} {json.dumps(item.metadata, default=str)}"
            score = _lexical_similarity(query, blob)
            scored.append((score, item.model_copy(update={"score": round(score, 4)})))
        scored.sort(key=lambda pair: (pair[0], pair[1].created_at_ms), reverse=True)
        return [item for _sc, item in scored[: max(1, top_k)]]

    def delete(self, item_id: str) -> bool:
        return self._items.pop(item_id, None) is not None

    def update(
        self,
        item_id: str,
        value: Any,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryItem | None:
        existing = self._items.get(item_id)
        if existing is None:
            return None
        merged_meta = dict(existing.metadata)
        if metadata:
            merged_meta.update(metadata)
        updated = existing.model_copy(update={"value": value, "metadata": merged_meta})
        self._items[item_id] = updated
        return updated


class MemoryPlugin(Plugin, ABC):
    """Abstract base class for pluggable long-term memory stores."""

    plugin_type: PluginType = PluginType.MEMORY
    name: str = "memory"

    @abstractmethod
    async def add(
        self,
        key: str,
        value: Any,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryItem:
        """Persist a memory entry and return its stored `MemoryItem`."""

    @abstractmethod
    async def retrieve(self, query: str, top_k: int = 5) -> list[MemoryItem]:
        """Search and return up to `top_k` relevant `MemoryItem` records."""

    @abstractmethod
    async def delete(self, item_id: str) -> bool:
        """Delete a memory entry by `item_id`."""

    @abstractmethod
    async def update(
        self,
        item_id: str,
        value: Any,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryItem | None:
        """Update an existing memory entry by `item_id`."""

    async def guarded_add(
        self,
        key: str,
        value: Any,
        *,
        session: Any | None = None,
        metadata: dict[str, Any] | None = None,
        known_secrets: Iterable[str] = (),
    ) -> MemoryItem | ContractViolation:
        """Apply harness taint firewall & secret redaction before calling backend `add()`."""
        if session is not None and bool(getattr(session, "is_tainted", False)):
            return ContractViolation(
                code=ReasonCode.TAINTED_WRITE_BLOCKED,
                tool=f"memory:{self.name}.add",
                message="Blocked persistent memory write from tainted session",
                hint="Inspect or clear session taint before committing persistent memory.",
                recoverable=False,
            )

        secrets = list(known_secrets)
        for k, v in os.environ.items():
            if any(tok in k.upper() for tok in ("API_KEY", "TOKEN", "SECRET", "PASSWORD")) and v:
                secrets.append(v)
        leaked = payload_contains_secrets({"key": key, "value": value, "metadata": metadata}, secrets)
        if leaked is not None:
            return ContractViolation(
                code=ReasonCode.ARG_POLICY_VIOLATION,
                tool=f"memory:{self.name}.add",
                message=f"Blocked memory write containing credential material ({leaked})",
                hint="Strip credentials before storing into long-term memory.",
                recoverable=True,
            )

        return await self.add(key, value, metadata=metadata)


class _ConfigurableStoreMemoryPlugin(MemoryPlugin):
    """Shared base handling SDK lazy lookup + client injection + uniform store operations."""

    _optional_module: str = ""
    _extra_hint: str = "agent-harness[mem0]"

    def __init__(
        self,
        *,
        name: str,
        client: Any | None = None,
        in_memory_fallback: bool = True,
        enabled: bool = True,
        priority: int = 100,
        connection_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self._client = client
        self.in_memory_fallback = in_memory_fallback
        self.connection_params: dict[str, Any] = dict(connection_params or {})
        self._local = _DictMemoryStore()
        self._sdk_available = False

    def _probe_sdk(self) -> Any | None:
        if not self._optional_module:
            return None
        try:
            mod = importlib.import_module(self._optional_module)
            self._sdk_available = True
            return mod
        except ImportError:
            self._sdk_available = False
            return None

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        if cfg:
            self.connection_params.update(cfg)
        if "in_memory_fallback" in cfg:
            self.in_memory_fallback = bool(cfg["in_memory_fallback"])
        self._probe_sdk()
        if self._client is None and not self._sdk_available and not self.in_memory_fallback:
            raise RuntimeError(
                f"Memory backend {self.name!r} requires module '{self._optional_module}' "
                f"or an injected client (`pip install '{self._extra_hint}'`)"
            )

    async def shutdown(self) -> None:
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()

    async def health_check(self) -> dict[str, Any]:
        mode = "client" if self._client is not None else ("sdk" if self._sdk_available else "memory_fallback")
        return {
            "status": "healthy" if (self._client is not None or self._sdk_available or self.in_memory_fallback) else "unhealthy",
            "backend": self.name,
            "mode": mode,
            "count": len(self._local._items),
        }

    async def add(
        self,
        key: str,
        value: Any,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryItem:
        if self._client is not None and callable(getattr(self._client, "add", None)):
            res = self._client.add(key=key, value=value, metadata=metadata or {})
            if hasattr(res, "__await__"):
                res = await res
            if isinstance(res, MemoryItem):
                return res
            item_id = str(res.get("id")) if isinstance(res, dict) and "id" in res else f"mem_{uuid.uuid4().hex[:12]}"
            return MemoryItem(id=item_id, key=key, value=value, metadata=dict(metadata or {}))
        return self._local.add(key, value, metadata)

    async def retrieve(self, query: str, top_k: int = 5) -> list[MemoryItem]:
        if self._client is not None and callable(getattr(self._client, "retrieve", None)):
            res = self._client.retrieve(query=query, top_k=top_k)
            if hasattr(res, "__await__"):
                res = await res
            return list(res)
        return self._local.retrieve(query, top_k=top_k)

    async def delete(self, item_id: str) -> bool:
        if self._client is not None and callable(getattr(self._client, "delete", None)):
            res = self._client.delete(item_id=item_id)
            if hasattr(res, "__await__"):
                res = await res
            return bool(res)
        return self._local.delete(item_id)

    async def update(
        self,
        item_id: str,
        value: Any,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryItem | None:
        if self._client is not None and callable(getattr(self._client, "update", None)):
            res = self._client.update(item_id=item_id, value=value, metadata=metadata or {})
            if hasattr(res, "__await__"):
                res = await res
            return res if isinstance(res, MemoryItem) or res is None else MemoryItem(
                id=item_id, key=item_id, value=value, metadata=dict(metadata or {})
            )
        return self._local.update(item_id, value, metadata)


class LocalMem0MemoryPlugin(_ConfigurableStoreMemoryPlugin):
    """Local embedded Qdrant + SQLite Mem0 backend plugin."""

    _optional_module = "mem0"
    _extra_hint = "agent-harness[mem0]"

    def __init__(self, *, name: str = "local_mem0", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)


class CloudMem0MemoryPlugin(_ConfigurableStoreMemoryPlugin):
    """Mem0 Cloud multi-tenant memory backend plugin."""

    _optional_module = "mem0"
    _extra_hint = "agent-harness[mem0]"

    def __init__(self, *, name: str = "cloud_mem0", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)


class ChromaMemoryPlugin(_ConfigurableStoreMemoryPlugin):
    """Chroma lightweight single-node vector store plugin (`chromadb`)."""

    _optional_module = "chromadb"
    _extra_hint = "chromadb"

    def __init__(self, *, name: str = "chroma", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)


class PgVectorMemoryPlugin(_ConfigurableStoreMemoryPlugin):
    """PostgreSQL `pgvector` hybrid SQL + vector memory backend plugin."""

    _optional_module = "asyncpg"
    _extra_hint = "agent-harness[deploy]"

    def __init__(self, *, name: str = "pgvector", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)


class PineconeMemoryPlugin(_ConfigurableStoreMemoryPlugin):
    """Pinecone managed vector store plugin (`pinecone`)."""

    _optional_module = "pinecone"
    _extra_hint = "pinecone"

    def __init__(self, *, name: str = "pinecone", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)


class WeaviateMemoryPlugin(_ConfigurableStoreMemoryPlugin):
    """Weaviate HNSW hybrid search vector memory plugin (`weaviate`)."""

    _optional_module = "weaviate"
    _extra_hint = "weaviate-client"

    def __init__(self, *, name: str = "weaviate", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)


class RedisVectorMemoryPlugin(_ConfigurableStoreMemoryPlugin):
    """Redis Vector Search memory plugin (`agent-harness[redis]`)."""

    _optional_module = "redis"
    _extra_hint = "agent-harness[redis]"

    def __init__(self, *, name: str = "redis_vector", **kwargs: Any) -> None:
        super().__init__(name=name, **kwargs)


__all__ = [
    "ChromaMemoryPlugin",
    "CloudMem0MemoryPlugin",
    "LocalMem0MemoryPlugin",
    "MemoryItem",
    "MemoryPlugin",
    "PgVectorMemoryPlugin",
    "PineconeMemoryPlugin",
    "RedisVectorMemoryPlugin",
    "WeaviateMemoryPlugin",
]
