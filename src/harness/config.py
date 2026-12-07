"""Portable environment & `.env` configuration layer (`HARNESS_*` prefix)."""
from __future__ import annotations

import importlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

_BASE_SETTINGS_CLS: type[BaseModel]
_SETTINGS_CONFIG_DICT: Any = ConfigDict
_USING_PYDANTIC_SETTINGS = False
try:
    _ps_mod = importlib.import_module("pydantic_settings")
    _BASE_SETTINGS_CLS = cast(type[BaseModel], _ps_mod.BaseSettings)
    _SETTINGS_CONFIG_DICT = _ps_mod.SettingsConfigDict
    _USING_PYDANTIC_SETTINGS = True
except ImportError:
    _BASE_SETTINGS_CLS = BaseModel


def parse_dotenv_file(path: str | Path) -> dict[str, str]:
    """Parse key=value pairs from a `.env` file without mutating `os.environ`."""
    p = Path(path)
    if not p.is_file():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        clean_key = key.strip()
        clean_val = val.strip().strip("'\"")
        if clean_key:
            parsed[clean_key] = clean_val
    return parsed


class Settings(_BASE_SETTINGS_CLS):  # type: ignore[valid-type,misc]
    """Runtime settings loaded from `HARNESS_*` environment variables and optional `.env`."""

    if _USING_PYDANTIC_SETTINGS:
        model_config = _SETTINGS_CONFIG_DICT(
            env_file=".env",
            env_prefix="HARNESS_",
            extra="ignore",
        )
    else:
        model_config = ConfigDict(extra="ignore")

    cache_url: str = "sqlite:///.harness/cache.db"
    mem0_backend: Literal["local", "cloud"] = "local"
    trace_dir: str = ".harness/traces"
    max_sessions: int = Field(default=1000, ge=1)

    # Scaled / distributed infrastructure options
    database_url: str | None = None
    db_pool_size: int = Field(default=10, ge=1)
    db_max_overflow: int = Field(default=20, ge=0)
    db_pool_pre_ping: bool = True
    redis_cluster_nodes: str = ""
    qdrant_url: str | None = None

    # Studio & Observability options
    studio_host: str = "127.0.0.1"
    studio_port: int = Field(default=8080, ge=0, le=65535)
    otel_service_name: str = "agent-harness-studio"
    otel_otlp_endpoint: str | None = None

    def __init__(self, **values: Any) -> None:
        if not _USING_PYDANTIC_SETTINGS:
            env_file = values.pop("_env_file", ".env")
            merged: dict[str, Any] = {}
            dotenv = parse_dotenv_file(env_file) if env_file else {}
            for field_name in type(self).model_fields:
                env_key = f"HARNESS_{field_name.upper()}"
                if env_key in os.environ:
                    merged[field_name] = os.environ[env_key]
                elif env_key in dotenv:
                    merged[field_name] = dotenv[env_key]
            merged.update(values)
            super().__init__(**merged)
        else:
            super().__init__(**values)

    def parsed_redis_cluster_nodes(self) -> list[tuple[str, int]]:
        """Parse comma-separated `host:port` entries from `redis_cluster_nodes`."""
        nodes: list[tuple[str, int]] = []
        for raw in self.redis_cluster_nodes.split(","):
            entry = raw.strip()
            if not entry:
                continue
            host, _, port_str = entry.partition(":")
            nodes.append((host.strip(), int(port_str or "6379")))
        return nodes


def load_settings(*, env_file: str | Path | None = ".env", **overrides: Any) -> Settings:
    """Load fresh `Settings` from `.env`, `HARNESS_*` environment variables, and overrides."""
    if _USING_PYDANTIC_SETTINGS:
        if env_file is not None:
            return Settings(_env_file=str(env_file), **overrides)
        return Settings(**overrides)
    return Settings(_env_file=env_file, **overrides)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached default `Settings` instance."""
    return load_settings()


def clear_settings_cache() -> None:
    """Clear the cached `get_settings()` singleton (useful in tests)."""
    get_settings.cache_clear()


__all__ = [
    "Settings",
    "clear_settings_cache",
    "get_settings",
    "load_settings",
    "parse_dotenv_file",
]
