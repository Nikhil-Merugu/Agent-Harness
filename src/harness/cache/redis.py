"""Optional Redis cache backend (`pip install "agent-harness[redis]"`)."""
from __future__ import annotations

import importlib
import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, Protocol

from harness.cache.base import CacheEntry
from harness.core.hashing import canonical_json
from harness.core.models import SideEffect


class AsyncRedisClient(Protocol):
    async def get(self, name: str) -> Any: ...
    async def set(self, name: str, value: str, px: int | None = None) -> Any: ...
    async def delete(self, *names: str) -> Any: ...
    def scan_iter(self, match: str | None = None) -> AsyncIterator[Any]: ...
    async def aclose(self) -> Any: ...


def _load_redis_client(url: str) -> AsyncRedisClient:
    try:
        aioredis = importlib.import_module("redis.asyncio")
    except ImportError as exc:
        raise RuntimeError(
            "Redis cache requires the optional extra: pip install 'agent-harness[redis]'"
        ) from exc
    client: AsyncRedisClient = aioredis.from_url(url, decode_responses=True)
    return client


class RedisCache:
    """Distributed Redis canonical cache implementing `CacheBackend`."""

    def __init__(
        self,
        url: str = "redis://localhost:6379/0",
        *,
        client: AsyncRedisClient | None = None,
        key_prefix: str = "harness:cache:v1:",
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._url = url
        self._client = client
        self._prefix = key_prefix
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))

    def _get_client(self) -> AsyncRedisClient:
        if self._client is None:
            self._client = _load_redis_client(self._url)
        return self._client

    def _redis_key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    async def get(self, key: str) -> CacheEntry | None:
        raw = await self._get_client().get(self._redis_key(key))
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        payload = json.loads(raw)
        expires_at_ms = payload.get("expires_at_ms")
        if expires_at_ms is not None and self._clock_ms() >= int(expires_at_ms):
            await self.delete(key)
            return None
        return CacheEntry(
            cache_key=key,
            tool_name=str(payload["tool_name"]),
            tool_version=str(payload["tool_version"]),
            side_effect=SideEffect(payload["side_effect"]),
            output=payload["output"],
            created_at_ms=int(payload["created_at_ms"]),
            expires_at_ms=int(expires_at_ms) if expires_at_ms is not None else None,
        )

    async def set(self, entry: CacheEntry) -> None:
        payload = {
            "tool_name": entry.tool_name,
            "tool_version": entry.tool_version,
            "side_effect": entry.side_effect.value,
            "output": entry.output,
            "created_at_ms": entry.created_at_ms,
            "expires_at_ms": entry.expires_at_ms,
        }
        encoded = canonical_json(payload)
        px_ms: int | None = None
        if entry.expires_at_ms is not None:
            px_ms = max(1, entry.expires_at_ms - self._clock_ms())
        await self._get_client().set(self._redis_key(entry.cache_key), encoded, px=px_ms)

    async def delete(self, key: str) -> None:
        await self._get_client().delete(self._redis_key(key))

    async def clear(self) -> None:
        client = self._get_client()
        keys = [k async for k in client.scan_iter(match=f"{self._prefix}*")]
        if keys:
            await client.delete(*keys)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
