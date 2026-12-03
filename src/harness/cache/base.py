"""Cache protocol, key computation, and memory backend."""
from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from harness.core.hashing import canonical_json
from harness.core.models import SideEffect

if TYPE_CHECKING:
    from harness.tools.registry import ToolSpec


@dataclass(frozen=True)
class CacheEntry:
    cache_key: str
    tool_name: str
    tool_version: str
    side_effect: SideEffect
    output: Any
    created_at_ms: int
    expires_at_ms: int | None = None


def compute_cache_key(
    spec: ToolSpec,
    args: dict[str, Any],
    state: dict[str, Any],
) -> str:
    """Compute canonical SHA-256 key including tool version and declared state dependencies."""
    state_deps = {k: state[k] for k in sorted(spec.depends_on_state) if k in state}
    payload = {
        "tool": spec.name,
        "version": spec.version,
        "args": args,
        "state_deps": state_deps,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def resolve_cache_policy(
    spec: ToolSpec,
    *,
    default_read_ttl_seconds: int | None = None,
) -> tuple[bool, int | None]:
    """Return `(cacheable, ttl_seconds)` for a tool specification."""
    if spec.side_effect is SideEffect.WRITE:
        return False, None
    if spec.side_effect is SideEffect.PURE:
        if spec.ttl_seconds is not None and spec.ttl_seconds <= 0:
            return False, None
        return True, spec.ttl_seconds
    # SideEffect.READ requires an explicit or default positive TTL.
    ttl = spec.ttl_seconds if spec.ttl_seconds is not None else default_read_ttl_seconds
    if ttl is None or ttl <= 0:
        return False, None
    return True, ttl


class CacheBackend(Protocol):
    async def get(self, key: str) -> CacheEntry | None: ...
    async def set(self, entry: CacheEntry) -> None: ...
    async def delete(self, key: str) -> None: ...
    async def clear(self) -> None: ...
    async def close(self) -> None: ...


class MemoryCache:
    """In-memory canonical cache backend implementing `CacheBackend`."""

    def __init__(
        self,
        *,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._store: dict[str, CacheEntry] = {}

    async def get(self, key: str) -> CacheEntry | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        if entry.expires_at_ms is not None and self._clock_ms() >= entry.expires_at_ms:
            self._store.pop(key, None)
            return None
        return entry

    async def set(self, entry: CacheEntry) -> None:
        self._store[entry.cache_key] = entry

    async def delete(self, key: str) -> None:
        self._store.pop(key, None)

    async def clear(self) -> None:
        self._store.clear()

    async def close(self) -> None:
        pass
