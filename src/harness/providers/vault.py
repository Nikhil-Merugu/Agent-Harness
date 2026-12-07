"""BYOK credential vault (`~/.harness/credentials.json` with 0600 permissions)."""
from __future__ import annotations

import json
import os
import stat
import time
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from pydantic import Field, SecretStr

from harness.core.models import Frozen


class ProviderName(StrEnum):
    DEEPSEEK = "deepseek"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OPENROUTER = "openrouter"
    OLLAMA = "ollama"


_ENV_KEY_MAP: dict[ProviderName, str] = {
    ProviderName.DEEPSEEK: "DEEPSEEK_API_KEY",
    ProviderName.OPENAI: "OPENAI_API_KEY",
    ProviderName.ANTHROPIC: "ANTHROPIC_API_KEY",
    ProviderName.OPENROUTER: "OPENROUTER_API_KEY",
}

DEFAULT_BASE_URLS: dict[ProviderName, str] = {
    ProviderName.DEEPSEEK: "https://api.deepseek.com/v1",
    ProviderName.OPENAI: "https://api.openai.com/v1",
    ProviderName.ANTHROPIC: "https://api.anthropic.com/v1",
    ProviderName.OPENROUTER: "https://openrouter.ai/api/v1",
    ProviderName.OLLAMA: "http://localhost:11434/v1",
}

DEFAULT_MODELS: dict[ProviderName, str] = {
    ProviderName.DEEPSEEK: "deepseek-chat",
    ProviderName.OPENAI: "gpt-4o-mini",
    ProviderName.ANTHROPIC: "claude-3-5-haiku-latest",
    ProviderName.OPENROUTER: "openai/gpt-4o-mini",
    ProviderName.OLLAMA: "qwen2.5",
}

PROVIDER_MODEL_CATALOG: dict[ProviderName, tuple[str, ...]] = {
    ProviderName.DEEPSEEK: (
        "deepseek-chat",
        "deepseek-reasoner",
    ),
    ProviderName.OPENAI: (
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
        "gpt-4o",
        "gpt-4o-mini",
        "o3",
        "o3-mini",
        "o4-mini",
    ),
    ProviderName.ANTHROPIC: (
        "claude-opus-4-5",
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
        "claude-opus-4-1",
        "claude-sonnet-4-0",
        "claude-3-7-sonnet-latest",
        "claude-3-5-haiku-latest",
    ),
    ProviderName.OPENROUTER: (
        "openai/gpt-5",
        "openai/gpt-4.1",
        "openai/gpt-4o-mini",
        "anthropic/claude-sonnet-4.5",
        "anthropic/claude-opus-4.5",
        "deepseek/deepseek-chat-v3-0324",
        "deepseek/deepseek-r1",
        "google/gemini-2.5-pro",
        "google/gemini-2.5-flash",
        "meta-llama/llama-3.3-70b-instruct",
        "qwen/qwen3-235b-a22b",
    ),
    ProviderName.OLLAMA: (
        "qwen3:8b",
        "qwen3:14b",
        "qwen2.5",
        "qwen2.5:14b",
        "qwen2.5-coder:7b",
        "llama3.3:70b",
        "llama3.2:3b",
        "deepseek-r1:8b",
        "deepseek-r1:14b",
        "gemma3:12b",
        "mistral:7b",
        "nomic-embed-text",
    ),
}


def list_provider_models(provider: ProviderName | str) -> list[str]:
    """Return known current model IDs for `provider`."""
    prov = ProviderName(provider)
    return list(PROVIDER_MODEL_CATALOG[prov])


def mask_secret(secret: str | None) -> str:
    """Return a masked representation safe for logs/UI without exposing the key."""
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:3]}...{secret[-4:]}"


def payload_contains_secrets(payload: Any, secrets: Iterable[str]) -> str | None:
    """Return the first matched secret (masked) if serialized payload leaks any known key."""
    non_empty = [s for s in secrets if s and len(s) >= 6]
    if not non_empty:
        return None
    serialized = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    for secret in non_empty:
        if secret in serialized:
            return mask_secret(secret)
    return None


class ProviderConfig(Frozen):
    """Non-secret configuration + SecretStr API key / refresh token (redacted in repr/dump)."""

    provider: ProviderName
    api_key: SecretStr | None = None
    refresh_token: SecretStr | None = None
    expires_at_ms: int | None = None
    rotation_version: int = 1
    base_url: str | None = None
    default_model: str | None = None
    extra_headers: dict[str, str] = Field(default_factory=dict)

    def resolved_base_url(self) -> str:
        return (self.base_url or DEFAULT_BASE_URLS[self.provider]).rstrip("/")

    def resolved_model(self, override: str | None = None) -> str:
        return override or self.default_model or DEFAULT_MODELS[self.provider]

    def is_expired(self, *, now_ms: int | None = None, leeway_ms: int = 30_000) -> bool:
        """Return True if the credential has an `expires_at_ms` within `leeway_ms` of expiring."""
        if self.expires_at_ms is None:
            return False
        current = now_ms if now_ms is not None else int(time.time() * 1000)
        return (current + leeway_ms) >= self.expires_at_ms

    def public_view(self) -> dict[str, Any]:
        """Return safe UI/status metadata without any raw secret."""
        raw = self.api_key.get_secret_value() if self.api_key is not None else None
        return {
            "provider": self.provider.value,
            "configured": bool(raw) or self.provider is ProviderName.OLLAMA,
            "api_key_masked": mask_secret(raw),
            "has_refresh_token": self.refresh_token is not None,
            "expires_at_ms": self.expires_at_ms,
            "is_expired": self.is_expired(),
            "rotation_version": self.rotation_version,
            "base_url": self.resolved_base_url(),
            "default_model": self.resolved_model(),
            "models": list_provider_models(self.provider),
        }


class CredentialRefresher(Protocol):
    """Async hook for refreshing expiring OAuth/STS credentials before provider calls."""

    async def refresh(self, config: ProviderConfig) -> ProviderConfig: ...


def default_vault_path() -> Path:
    env_path = os.environ.get("HARNESS_CREDENTIALS_PATH")
    if env_path:
        return Path(env_path).expanduser()
    return Path.home() / ".harness" / "credentials.json"


def _restrict_file_permissions(path: Path) -> None:
    """Apply user-only 0600 permissions to the credentials file."""
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


class CredentialVault:
    """Reads/writes BYOK credentials in `~/.harness/credentials.json` (0600) or env vars.

    Credentials are never written into `SessionState` or JSONL traces.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path).expanduser() if path is not None else default_vault_path()

    def _read_raw(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"active_provider": None, "providers": {}}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {"active_provider": None, "providers": {}}
        providers = raw.get("providers")
        return {
            "active_provider": raw.get("active_provider"),
            "providers": dict(providers) if isinstance(providers, dict) else {},
        }

    def _write_raw(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            os.chmod(self.path.parent, 0o700)
        self.path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _restrict_file_permissions(self.path)

    def save(self, config: ProviderConfig, *, set_active: bool = True) -> None:
        """Persist a provider config to disk with strict `0600` file permissions."""
        data = self._read_raw()
        entry: dict[str, Any] = {
            "base_url": config.base_url,
            "default_model": config.default_model,
            "extra_headers": dict(config.extra_headers),
            "rotation_version": config.rotation_version,
        }
        if config.api_key is not None:
            entry["api_key"] = config.api_key.get_secret_value()
        if config.refresh_token is not None:
            entry["refresh_token"] = config.refresh_token.get_secret_value()
        if config.expires_at_ms is not None:
            entry["expires_at_ms"] = config.expires_at_ms
        data["providers"][config.provider.value] = entry
        if set_active:
            data["active_provider"] = config.provider.value
        self._write_raw(data)

    def rotate(
        self,
        provider: ProviderName | str,
        *,
        api_key: str | None = None,
        refresh_token: str | None = None,
        expires_at_ms: int | None = None,
        set_active: bool = False,
    ) -> ProviderConfig:
        """Atomically rotate a provider's credentials, bump `rotation_version`, and persist (`0600`)."""
        current = self.get(provider)
        rotated = ProviderConfig(
            provider=current.provider,
            api_key=SecretStr(api_key) if api_key is not None else current.api_key,
            refresh_token=(
                SecretStr(refresh_token) if refresh_token is not None else current.refresh_token
            ),
            expires_at_ms=(
                expires_at_ms if expires_at_ms is not None else current.expires_at_ms
            ),
            rotation_version=current.rotation_version + 1,
            base_url=current.base_url,
            default_model=current.default_model,
            extra_headers=current.extra_headers,
        )
        self.save(rotated, set_active=set_active)
        return rotated

    def get(self, provider: ProviderName | str) -> ProviderConfig:
        """Resolve a provider from vault first, then fallback to environment variables."""
        prov = ProviderName(provider)
        data = self._read_raw()
        stored = data["providers"].get(prov.value) or {}

        raw_key: str | None = stored.get("api_key")
        if not raw_key and prov in _ENV_KEY_MAP:
            raw_key = os.environ.get(_ENV_KEY_MAP[prov]) or None

        raw_refresh: str | None = stored.get("refresh_token")
        base_url: str | None = stored.get("base_url")
        if not base_url and prov is ProviderName.OLLAMA:
            base_url = os.environ.get("OLLAMA_BASE_URL") or None

        raw_exp = stored.get("expires_at_ms")
        expires_at_ms = int(raw_exp) if raw_exp is not None else None
        rot_ver = int(stored.get("rotation_version", 1))

        return ProviderConfig(
            provider=prov,
            api_key=SecretStr(raw_key) if raw_key else None,
            refresh_token=SecretStr(raw_refresh) if raw_refresh else None,
            expires_at_ms=expires_at_ms,
            rotation_version=rot_ver,
            base_url=base_url,
            default_model=stored.get("default_model"),
            extra_headers=dict(stored.get("extra_headers") or {}),
        )

    def delete(self, provider: ProviderName | str) -> None:
        prov = ProviderName(provider)
        data = self._read_raw()
        data["providers"].pop(prov.value, None)
        if data.get("active_provider") == prov.value:
            data["active_provider"] = None
        self._write_raw(data)

    def active_provider(self) -> ProviderName:
        data = self._read_raw()
        raw = data.get("active_provider")
        if isinstance(raw, str) and raw:
            return ProviderName(raw)
        for prov, env_name in _ENV_KEY_MAP.items():
            if os.environ.get(env_name):
                return prov
        return ProviderName.OLLAMA

    def set_active_provider(self, provider: ProviderName | str) -> None:
        prov = ProviderName(provider)
        data = self._read_raw()
        data["active_provider"] = prov.value
        self._write_raw(data)

    def list_public(self) -> list[dict[str, Any]]:
        """Return safe non-secret statuses across all supported providers."""
        return [self.get(p).public_view() for p in ProviderName]

    def known_secrets(self) -> list[str]:
        """Collect all configured secret strings strictly for leak-prevention assertions."""
        secrets: list[str] = []
        for prov in ProviderName:
            cfg = self.get(prov)
            for sec in (cfg.api_key, cfg.refresh_token):
                if sec is not None:
                    val = sec.get_secret_value()
                    if val:
                        secrets.append(val)
        return secrets
