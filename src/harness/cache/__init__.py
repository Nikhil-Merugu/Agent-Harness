"""Canonical tool output cache backends."""
from __future__ import annotations

from urllib.parse import urlparse

from harness.cache.base import (
    CacheBackend,
    CacheEntry,
    MemoryCache,
    compute_cache_key,
    resolve_cache_policy,
)
from harness.cache.redis import RedisCache
from harness.cache.sqlite import SQLiteCache


def cache_from_url(url: str) -> CacheBackend:
    """Instantiate a cache backend from `sqlite:///...` or `redis://...`."""
    if url == "memory://" or url == "sqlite:///:memory:":
        return SQLiteCache(":memory:") if url.startswith("sqlite") else MemoryCache()
    if url.startswith("sqlite:///"):
        return SQLiteCache(url[len("sqlite:///") :])
    parsed = urlparse(url)
    if parsed.scheme in ("redis", "rediss"):
        return RedisCache(url)
    raise ValueError(f"Unsupported cache_url scheme: {url!r}")


__all__ = [
    "CacheBackend",
    "CacheEntry",
    "MemoryCache",
    "RedisCache",
    "SQLiteCache",
    "cache_from_url",
    "compute_cache_key",
    "resolve_cache_policy",
]
