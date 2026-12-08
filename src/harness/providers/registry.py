"""Multi-provider BYOK LLM router (DeepSeek, OpenAI, Anthropic, OpenRouter, Ollama)."""
from __future__ import annotations

import contextlib
import functools
import importlib
import json
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import anyio
import anyio.from_thread
from pydantic import Field

from harness.core.models import Frozen, Usage, VerdictKind
from harness.guards.breaker import CircuitBreaker
from harness.providers.vault import (
    CredentialRefresher,
    CredentialVault,
    ProviderConfig,
    ProviderName,
    mask_secret,
    payload_contains_secrets,
)
from harness.telemetry import inject_w3c_headers, start_span


class ChatMessage(Frozen):
    """Provider-agnostic chat turn."""

    role: str
    content: str
    name: str | None = None
    tool_call_id: str | None = None


class ProviderToolCall(Frozen):
    id: str
    name: str
    arguments: str


class ProviderResponse(Frozen):
    provider: ProviderName
    model: str
    text: str = ""
    reasoning: str = ""
    tool_calls: list[ProviderToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    raw: dict[str, Any] = Field(default_factory=dict)


class StreamChunk(Frozen):
    """Normalized incremental chunk emitted by `ProviderRegistry.stream_chat()`."""

    kind: Literal["reasoning_delta", "token_delta"]
    delta: str
    model: str = ""


class HttpJsonClient(Protocol):
    """Transport hook for HTTP JSON POSTs (injectable for deterministic offline tests)."""

    async def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]: ...


class StdlibHttpJsonClient:
    """Zero-dependency HTTP JSON client using `urllib.request` in a worker thread."""

    async def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")

        def _do_post() -> dict[str, Any]:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", **headers},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw = resp.read().decode("utf-8")
                    parsed: dict[str, Any] = json.loads(raw)
                    return parsed
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Provider HTTP {exc.code} from {url}: {detail}") from exc

        return await anyio.to_thread.run_sync(_do_post)

    async def post_stream(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream SSE `data: ...` JSON events incrementally as lines arrive."""
        body = json.dumps(payload).encode("utf-8")
        send_stream, recv_stream = anyio.create_memory_object_stream[dict[str, Any] | BaseException | None](64)

        def _pump_lines() -> None:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream", **headers},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        parsed = json.loads(data_str)
                        if isinstance(parsed, dict):
                            anyio.from_thread.run(send_stream.send, parsed)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                anyio.from_thread.run(
                    send_stream.send,
                    RuntimeError(f"Provider HTTP {exc.code} from {url}: {detail}"),
                )
            except BaseException as exc:  # noqa: BLE001
                anyio.from_thread.run(send_stream.send, exc)
            finally:
                anyio.from_thread.run(send_stream.send, None)

        async with anyio.create_task_group() as tg:
            tg.start_soon(anyio.to_thread.run_sync, _pump_lines)
            async with recv_stream:
                async for item in recv_stream:
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    yield item


class HttpxJsonClient:
    """Pooled `httpx.AsyncClient` HTTP JSON + SSE streaming client."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        timeout_s: float = 30.0,
        max_connections: int = 32,
        max_keepalive_connections: int = 16,
    ) -> None:
        self._httpx = importlib.import_module("httpx")
        self._timeout_s = timeout_s
        self._max_connections = max_connections
        self._max_keepalive_connections = max_keepalive_connections
        self._client = client
        self._owns_client = client is None

    def ensure_client(self) -> Any:
        if self._client is None:
            limits = self._httpx.Limits(
                max_connections=self._max_connections,
                max_keepalive_connections=self._max_keepalive_connections,
            )
            self._client = self._httpx.AsyncClient(timeout=self._timeout_s, limits=limits)
            self._owns_client = True
        return self._client

    async def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        client = self.ensure_client()
        resp = await client.post(
            url,
            headers={"Content-Type": "application/json", **headers},
            json=payload,
            timeout=timeout_s,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Provider HTTP {resp.status_code} from {url}: {resp.text}")
        parsed: dict[str, Any] = resp.json()
        return parsed

    async def post_stream(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> AsyncIterator[dict[str, Any]]:
        client = self.ensure_client()
        req_headers = {"Content-Type": "application/json", "Accept": "text/event-stream", **headers}
        async with client.stream("POST", url, headers=req_headers, json=payload, timeout=timeout_s) as resp:
            if resp.status_code >= 400:
                detail = (await resp.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(f"Provider HTTP {resp.status_code} from {url}: {detail}")
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                parsed = json.loads(data_str)
                if isinstance(parsed, dict):
                    yield parsed

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None


def default_http_json_client() -> HttpJsonClient:
    """Prefer pooled `HttpxJsonClient` when `httpx` is installed, else `StdlibHttpJsonClient`."""
    try:
        importlib.import_module("httpx")
        return HttpxJsonClient()
    except ImportError:
        return StdlibHttpJsonClient()


def _format_openai_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        msg: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.name is not None:
            msg["name"] = m.name
        if m.tool_call_id is not None:
            msg["tool_call_id"] = m.tool_call_id
        out.append(msg)
    return out


def _format_anthropic_payload(
    messages: list[ChatMessage],
    *,
    model: str,
    tools: list[dict[str, Any]] | None,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    system_parts: list[str] = []
    convo: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            system_parts.append(m.content)
        else:
            role = "assistant" if m.role == "assistant" else "user"
            convo.append({"role": role, "content": m.content})

    payload: dict[str, Any] = {
        "model": model,
        "messages": convo or [{"role": "user", "content": ""}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)
    if tools:
        payload["tools"] = [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "input_schema": t.get(
                    "parameters",
                    {"type": "object", "properties": {}, "additionalProperties": False},
                ),
            }
            for t in tools
        ]
    return payload


class ProviderRateLimitError(RuntimeError):
    """Raised when per-provider quota is exhausted and no healthy fallback remains."""


class ProviderCircuitOpenError(RuntimeError):
    """Raised when provider circuit breaker is OPEN and no healthy fallback remains."""


class ProviderRateLimit(Frozen):
    """Per-provider token-bucket limit (`requests_per_minute` and optional burst)."""

    requests_per_minute: int = Field(gt=0)
    burst: int | None = Field(default=None, gt=0)

    def max_tokens(self) -> float:
        return float(self.burst if self.burst is not None else self.requests_per_minute)


class ProviderRateLimiter(Protocol):
    """Async per-provider rate-limit gate."""

    async def allow(self, provider: ProviderName, *, limit: ProviderRateLimit) -> bool: ...


class TokenBucketRateLimiter:
    """Thread-safe local monotonic token-bucket rate limiter per provider."""

    def __init__(self, *, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}

    async def allow(self, provider: ProviderName, *, limit: ProviderRateLimit) -> bool:
        key = provider.value
        cap = limit.max_tokens()
        refill_per_sec = float(limit.requests_per_minute) / 60.0
        now = self._monotonic()
        with self._lock:
            tokens, last_ts = self._buckets.get(key, (cap, now))
            elapsed = max(0.0, now - last_ts)
            tokens = min(cap, tokens + elapsed * refill_per_sec)
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                return False
            self._buckets[key] = (tokens - 1.0, now)
            return True


class RedisTokenBucketRateLimiter:
    """Distributed per-provider rate limiter backed by async Redis `INCR` + `PEXPIRE`."""

    def __init__(self, client: Any, *, key_prefix: str = "harness:provider_rl:") -> None:
        self._client = client
        self._key_prefix = key_prefix

    async def allow(self, provider: ProviderName, *, limit: ProviderRateLimit) -> bool:
        key = f"{self._key_prefix}{provider.value}"
        cap = int(limit.max_tokens())
        count = int(await self._client.incr(key))
        if count == 1:
            await self._client.pexpire(key, 60_000)
        return count <= cap


class ProviderAuditEntry(Frozen):
    """Credential-free structured audit record for provider/model usage & failover."""

    ts_ms: int
    event: Literal[
        "chat",
        "stream_chat",
        "credential_rotate",
        "rate_limited",
        "circuit_open",
        "failover",
        "error",
    ]
    provider: str
    model: str
    actor: str = "system"
    run_id: str | None = None
    ok: bool = True
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    fallback_from: str | None = None
    error: str = ""


class ProviderAuditLogger:
    """Appends redacted JSONL audit entries without ever logging credentials."""

    def __init__(
        self,
        vault: CredentialVault,
        *,
        audit_path: str | Path | None = None,
        optional_disk: bool = False,
        max_memory: int = 200,
    ) -> None:
        self._vault = vault
        self.audit_path = Path(audit_path).expanduser() if audit_path is not None else None
        self._optional_disk = optional_disk
        self._lock = threading.Lock()
        self._entries: deque[ProviderAuditEntry] = deque(maxlen=max_memory)

    def _scrub(self, text: str) -> str:
        out = text
        for sec in self._vault.known_secrets():
            if sec and len(sec) >= 6 and sec in out:
                out = out.replace(sec, mask_secret(sec))
        return out

    def record(self, entry: ProviderAuditEntry) -> ProviderAuditEntry:
        clean_err = self._scrub(entry.error)
        safe = (
            entry.model_copy(update={"error": clean_err})
            if clean_err != entry.error
            else entry
        )
        payload = safe.model_dump(mode="json")
        leaked = payload_contains_secrets(payload, self._vault.known_secrets())
        if leaked is not None:
            raise ValueError(f"Audit log entry would leak credential ({leaked})")
        line = json.dumps(payload, sort_keys=True) + "\n"
        with self._lock:
            self._entries.append(safe)
            if self.audit_path is not None:
                try:
                    self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.audit_path.open("a", encoding="utf-8") as fh:
                        fh.write(line)
                except OSError:
                    if not self._optional_disk:
                        raise
        return safe

    async def arecord(self, entry: ProviderAuditEntry) -> ProviderAuditEntry:
        return await anyio.to_thread.run_sync(self.record, entry)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._entries)[-max(1, limit) :]
        return [e.model_dump(mode="json") for e in items]


class ProviderRegistry:
    """Unified BYOK router with token refresh, rate limits, circuit-breaker failover, and audit log."""

    def __init__(
        self,
        vault: CredentialVault | None = None,
        *,
        http_client: HttpJsonClient | None = None,
        refresher: CredentialRefresher | None = None,
        rate_limits: dict[ProviderName | str, ProviderRateLimit] | None = None,
        rate_limiter: ProviderRateLimiter | None = None,
        breaker_threshold: int = 3,
        breaker_cooldown_ms: int = 30_000,
        fallback_providers: Sequence[ProviderName | str] = (),
        audit_path: str | Path | None = None,
        metrics: Any | None = None,
        clock_ms: Callable[[], int] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.vault = vault or CredentialVault()
        self._metrics = metrics
        self._http: HttpJsonClient = http_client or default_http_json_client()
        self._refresher = refresher
        self._rate_limits: dict[ProviderName, ProviderRateLimit] = {
            ProviderName(k): v for k, v in (rate_limits or {}).items()
        }
        self._rate_limiter: ProviderRateLimiter = rate_limiter or TokenBucketRateLimiter(
            monotonic=monotonic
        )
        self._breaker = CircuitBreaker(
            failure_threshold=breaker_threshold,
            cooldown_ms=breaker_cooldown_ms,
            monotonic=monotonic,
        )
        self._fallback_providers: tuple[ProviderName, ...] = tuple(
            ProviderName(p) for p in fallback_providers
        )
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._monotonic = monotonic
        resolved_audit = (
            Path(audit_path)
            if audit_path is not None
            else (self.vault.path.parent / "provider_audit.jsonl")
        )
        self.audit = ProviderAuditLogger(
            self.vault,
            audit_path=resolved_audit,
            optional_disk=audit_path is None,
        )

    def set_rate_limit(
        self, provider: ProviderName | str, limit: ProviderRateLimit | None
    ) -> None:
        prov = ProviderName(provider)
        if limit is None:
            self._rate_limits.pop(prov, None)
        else:
            self._rate_limits[prov] = limit

    def breaker_status(self) -> dict[str, str]:
        return {p.value: self._breaker.state_of(p.value).value for p in ProviderName}

    def recent_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.audit.recent(limit=limit)

    def ensure_async_client(self) -> Any | None:
        """Initialize and return the underlying pooled async HTTP client if available."""
        ensure_fn = getattr(self._http, "ensure_client", None)
        if callable(ensure_fn):
            return ensure_fn()
        return None

    async def aclose(self) -> None:
        """Close the provider HTTP connection pool if open."""
        close_fn = getattr(self._http, "aclose", None)
        if callable(close_fn):
            with contextlib.suppress(Exception):
                await close_fn()

    def resolve_config(self, provider: ProviderName | str | None = None) -> ProviderConfig:
        target = ProviderName(provider) if provider is not None else self.vault.active_provider()
        return self.vault.get(target)

    async def ensure_valid_config(
        self,
        provider: ProviderName | str | None = None,
        *,
        actor: str = "system",
        run_id: str | None = None,
    ) -> ProviderConfig:
        """Resolve provider config and automatically rotate/refresh expiring OAuth/STS tokens."""
        cfg = self.resolve_config(provider)
        if not cfg.is_expired(now_ms=self._clock_ms()):
            return cfg
        if self._refresher is None:
            raise RuntimeError(f"Credentials for {cfg.provider.value} have expired")
        new_cfg = await self._refresher.refresh(cfg)
        rotated = self.vault.rotate(
            cfg.provider,
            api_key=new_cfg.api_key.get_secret_value() if new_cfg.api_key is not None else None,
            refresh_token=(
                new_cfg.refresh_token.get_secret_value()
                if new_cfg.refresh_token is not None
                else None
            ),
            expires_at_ms=new_cfg.expires_at_ms,
        )
        await self.audit.arecord(
            ProviderAuditEntry(
                ts_ms=self._clock_ms(),
                event="credential_rotate",
                provider=cfg.provider.value,
                model=rotated.resolved_model(),
                actor=actor,
                run_id=run_id,
                ok=True,
            )
        )
        return rotated

    def _candidates(
        self,
        primary: ProviderName | str | None,
        fallback_providers: Sequence[ProviderName | str] | None,
    ) -> list[ProviderName]:
        first = ProviderName(primary) if primary is not None else self.vault.active_provider()
        extra = (
            tuple(ProviderName(p) for p in fallback_providers)
            if fallback_providers is not None
            else self._fallback_providers
        )
        seen: list[ProviderName] = [first]
        for p in extra:
            if p not in seen:
                seen.append(p)
        return seen

    async def _prepare_candidate(
        self,
        prov: ProviderName,
        *,
        actor: str,
        run_id: str | None,
    ) -> ProviderConfig:
        v = self._breaker.allow_key(prov.value)
        if v.kind is not VerdictKind.ALLOW:
            await self.audit.arecord(
                ProviderAuditEntry(
                    ts_ms=self._clock_ms(),
                    event="circuit_open",
                    provider=prov.value,
                    model=self.vault.get(prov).resolved_model(),
                    actor=actor,
                    run_id=run_id,
                    ok=False,
                    error=v.message,
                )
            )
            raise ProviderCircuitOpenError(v.message)

        cfg = await self.ensure_valid_config(prov, actor=actor, run_id=run_id)
        limit = self._rate_limits.get(prov)
        if limit is not None and not await self._rate_limiter.allow(prov, limit=limit):
            msg = f"Rate limit exceeded for provider '{prov.value}'"
            await self.audit.arecord(
                ProviderAuditEntry(
                    ts_ms=self._clock_ms(),
                    event="rate_limited",
                    provider=prov.value,
                    model=cfg.resolved_model(),
                    actor=actor,
                    run_id=run_id,
                    ok=False,
                    error=msg,
                )
            )
            raise ProviderRateLimitError(msg)
        return cfg

    async def _chat_single(
        self,
        cfg: ProviderConfig,
        messages: list[ChatMessage],
        *,
        model: str | None,
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
    ) -> ProviderResponse:
        resolved_model = cfg.resolved_model(model)
        base_url = cfg.resolved_base_url()

        if cfg.provider is ProviderName.ANTHROPIC:
            if cfg.api_key is None:
                raise RuntimeError("Missing BYOK API key for Anthropic")
            url = f"{base_url}/messages"
            headers = {
                "x-api-key": cfg.api_key.get_secret_value(),
                "anthropic-version": "2023-06-01",
                **cfg.extra_headers,
            }
            inject_w3c_headers(headers)
            payload = _format_anthropic_payload(
                messages,
                model=resolved_model,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            raw = await self._http.post_json(
                url, headers=headers, payload=payload, timeout_s=timeout_s
            )
            return _parse_anthropic_response(cfg.provider, resolved_model, raw)

        # OpenAI-compatible wire path: DeepSeek, OpenAI, OpenRouter, Ollama
        if cfg.provider is not ProviderName.OLLAMA and cfg.api_key is None:
            raise RuntimeError(f"Missing BYOK API key for {cfg.provider.value}")
        api_key = cfg.api_key.get_secret_value() if cfg.api_key is not None else "ollama"
        url = f"{base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", **cfg.extra_headers}
        inject_w3c_headers(headers)
        payload = {
            "model": resolved_model,
            "messages": _format_openai_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get(
                            "parameters",
                            {"type": "object", "properties": {}, "additionalProperties": False},
                        ),
                    },
                }
                for t in tools
            ]
        raw = await self._http.post_json(url, headers=headers, payload=payload, timeout_s=timeout_s)
        return _parse_openai_response(cfg.provider, resolved_model, raw)

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        provider: ProviderName | str | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 30.0,
        actor: str = "system",
        run_id: str | None = None,
        fallback_providers: Sequence[ProviderName | str] | None = None,
    ) -> ProviderResponse:
        candidates = self._candidates(provider, fallback_providers)
        primary = candidates[0]
        last_exc: BaseException | None = None

        for idx, prov in enumerate(candidates):
            use_model = model if idx == 0 else None
            t0 = self._monotonic()
            span_attrs: dict[str, Any] = {"provider": prov.value, "actor": actor}
            if run_id is not None:
                span_attrs["run_id"] = run_id
            with start_span(
                f"provider.{prov.value}",
                component="providers",
                kind="client",
                attributes=span_attrs,
            ) as span:
                try:
                    cfg = await self._prepare_candidate(prov, actor=actor, run_id=run_id)
                except (ProviderCircuitOpenError, ProviderRateLimitError, RuntimeError) as exc:
                    last_exc = exc
                    span.set_status("ERROR", str(exc))
                    continue

                resolved_model = cfg.resolved_model(use_model)
                span.set_attributes(model=resolved_model)
                try:
                    resp = await self._chat_single(
                        cfg,
                        messages,
                        model=use_model,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout_s=timeout_s,
                    )
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    span.set_status("ERROR", str(exc))
                    self._breaker.record_failure(prov.value)
                    if self._metrics is not None:
                        self._metrics.record_model_usage(
                            provider=prov.value,
                            model=resolved_model,
                            run_id=run_id,
                            outcome="error",
                        )
                    dt_ms = (self._monotonic() - t0) * 1000.0
                    await self.audit.arecord(
                        ProviderAuditEntry(
                            ts_ms=self._clock_ms(),
                            event="error",
                            provider=prov.value,
                            model=resolved_model,
                            actor=actor,
                            run_id=run_id,
                            ok=False,
                            latency_ms=round(dt_ms, 3),
                            error=str(exc),
                        )
                    )
                    continue

                self._breaker.record_success(prov.value)
                span.set_attributes(
                    model=resp.model,
                    input_tokens=resp.usage.input_tokens,
                    output_tokens=resp.usage.output_tokens,
                )
                if self._metrics is not None:
                    self._metrics.record_model_usage(
                        provider=prov.value,
                        model=resp.model,
                        input_tokens=resp.usage.input_tokens,
                        output_tokens=resp.usage.output_tokens,
                        run_id=run_id,
                        outcome="ok",
                    )
                dt_ms = (self._monotonic() - t0) * 1000.0
                if prov is not primary:
                    await self.audit.arecord(
                        ProviderAuditEntry(
                            ts_ms=self._clock_ms(),
                            event="failover",
                            provider=prov.value,
                            model=resp.model,
                            actor=actor,
                            run_id=run_id,
                            ok=True,
                            latency_ms=round(dt_ms, 3),
                            fallback_from=primary.value,
                        )
                    )
                await self.audit.arecord(
                    ProviderAuditEntry(
                        ts_ms=self._clock_ms(),
                        event="chat",
                        provider=prov.value,
                        model=resp.model,
                        actor=actor,
                        run_id=run_id,
                        ok=True,
                        latency_ms=round(dt_ms, 3),
                        input_tokens=resp.usage.input_tokens,
                        output_tokens=resp.usage.output_tokens,
                    )
                )
                return resp

        assert last_exc is not None
        raise last_exc

    async def stream_chat(
        self,
        messages: list[ChatMessage],
        *,
        provider: ProviderName | str | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 30.0,
        actor: str = "system",
        run_id: str | None = None,
        fallback_providers: Sequence[ProviderName | str] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Yield incremental `reasoning_delta` / `token_delta` chunks across providers with failover."""
        post_stream = getattr(self._http, "post_stream", None)
        if not callable(post_stream):
            # Fallback for deterministic test doubles implementing only `post_json`.
            resp = await self.chat(
                messages,
                provider=provider,
                model=model,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                actor=actor,
                run_id=run_id,
                fallback_providers=fallback_providers,
            )
            if resp.reasoning:
                yield StreamChunk(kind="reasoning_delta", delta=resp.reasoning, model=resp.model)
            if resp.text:
                yield StreamChunk(kind="token_delta", delta=resp.text, model=resp.model)
            return

        candidates = self._candidates(provider, fallback_providers)
        primary = candidates[0]
        last_exc: BaseException | None = None

        for idx, prov in enumerate(candidates):
            use_model = model if idx == 0 else None
            t0 = self._monotonic()
            span_attrs: dict[str, Any] = {"provider": prov.value, "actor": actor}
            if run_id is not None:
                span_attrs["run_id"] = run_id
            with start_span(
                f"provider.{prov.value}.stream",
                component="providers",
                kind="client",
                attributes=span_attrs,
            ) as span:
                try:
                    cfg = await self._prepare_candidate(prov, actor=actor, run_id=run_id)
                except (ProviderCircuitOpenError, ProviderRateLimitError, RuntimeError) as exc:
                    last_exc = exc
                    span.set_status("ERROR", str(exc))
                    continue

                resolved_model = cfg.resolved_model(use_model)
                span.set_attributes(model=resolved_model)
                base_url = cfg.resolved_base_url()
                emitted_any = False

                try:
                    if cfg.provider is ProviderName.ANTHROPIC:
                        if cfg.api_key is None:
                            raise RuntimeError("Missing BYOK API key for Anthropic")
                        url = f"{base_url}/messages"
                        headers = {
                            "x-api-key": cfg.api_key.get_secret_value(),
                            "anthropic-version": "2023-06-01",
                            **cfg.extra_headers,
                        }
                        inject_w3c_headers(headers)
                        payload = _format_anthropic_payload(
                            messages,
                            model=resolved_model,
                            tools=tools,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                        payload["stream"] = True
                        async for ev in post_stream(
                            url, headers=headers, payload=payload, timeout_s=timeout_s
                        ):
                            if ev.get("type") == "content_block_delta":
                                delta_obj = ev.get("delta") or {}
                                dtype = delta_obj.get("type")
                                if dtype == "thinking_delta" and delta_obj.get("thinking"):
                                    emitted_any = True
                                    yield StreamChunk(
                                        kind="reasoning_delta",
                                        delta=str(delta_obj["thinking"]),
                                        model=resolved_model,
                                    )
                                elif dtype == "text_delta" and delta_obj.get("text"):
                                    emitted_any = True
                                    yield StreamChunk(
                                        kind="token_delta",
                                        delta=str(delta_obj["text"]),
                                        model=resolved_model,
                                    )
                    else:
                        if cfg.provider is not ProviderName.OLLAMA and cfg.api_key is None:
                            raise RuntimeError(f"Missing BYOK API key for {cfg.provider.value}")
                        api_key = (
                            cfg.api_key.get_secret_value() if cfg.api_key is not None else "ollama"
                        )
                        url = f"{base_url}/chat/completions"
                        headers = {"Authorization": f"Bearer {api_key}", **cfg.extra_headers}
                        inject_w3c_headers(headers)
                        payload = {
                            "model": resolved_model,
                            "messages": _format_openai_messages(messages),
                            "temperature": temperature,
                            "max_tokens": max_tokens,
                            "stream": True,
                        }
                        async for ev in post_stream(
                            url, headers=headers, payload=payload, timeout_s=timeout_s
                        ):
                            choices = ev.get("choices") or []
                            if not choices:
                                continue
                            delta_obj = choices[0].get("delta") or {}
                            rc = delta_obj.get("reasoning_content") or delta_obj.get("reasoning")
                            if rc:
                                emitted_any = True
                                yield StreamChunk(
                                    kind="reasoning_delta", delta=str(rc), model=resolved_model
                                )
                            content = delta_obj.get("content")
                            if content:
                                emitted_any = True
                                yield StreamChunk(
                                    kind="token_delta", delta=str(content), model=resolved_model
                                )
                except Exception as exc:
                    last_exc = exc
                    span.set_status("ERROR", str(exc))
                    self._breaker.record_failure(prov.value)
                    if self._metrics is not None:
                        self._metrics.record_model_usage(
                            provider=prov.value,
                            model=resolved_model,
                            run_id=run_id,
                            outcome="error",
                        )
                    dt_ms = (self._monotonic() - t0) * 1000.0
                    await self.audit.arecord(
                        ProviderAuditEntry(
                            ts_ms=self._clock_ms(),
                            event="error",
                            provider=prov.value,
                            model=resolved_model,
                            actor=actor,
                            run_id=run_id,
                            ok=False,
                            latency_ms=round(dt_ms, 3),
                            error=str(exc),
                        )
                    )
                    if emitted_any:
                        raise
                    continue

                self._breaker.record_success(prov.value)
                if self._metrics is not None:
                    self._metrics.record_model_usage(
                        provider=prov.value,
                        model=resolved_model,
                        run_id=run_id,
                        outcome="ok",
                    )
                dt_ms = (self._monotonic() - t0) * 1000.0
                if prov is not primary:
                    await self.audit.arecord(
                        ProviderAuditEntry(
                            ts_ms=self._clock_ms(),
                            event="failover",
                            provider=prov.value,
                            model=resolved_model,
                            actor=actor,
                            run_id=run_id,
                            ok=True,
                            latency_ms=round(dt_ms, 3),
                            fallback_from=primary.value,
                        )
                    )
                await self.audit.arecord(
                    ProviderAuditEntry(
                        ts_ms=self._clock_ms(),
                        event="stream_chat",
                        provider=prov.value,
                        model=resolved_model,
                        actor=actor,
                        run_id=run_id,
                        ok=True,
                        latency_ms=round(dt_ms, 3),
                    )
                )
                return

        if last_exc is not None:
            raise last_exc

    def chat_sync(
        self,
        messages: list[ChatMessage],
        *,
        provider: ProviderName | str | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 30.0,
    ) -> ProviderResponse:
        return anyio.run(
            functools.partial(
                self.chat,
                messages,
                provider=provider,
                model=model,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
            )
        )


def _parse_openai_response(
    provider: ProviderName, model: str, raw: dict[str, Any]
) -> ProviderResponse:
    choices = raw.get("choices") or []
    first = choices[0] if choices else {}
    msg = first.get("message") or {}
    text = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    tool_calls: list[ProviderToolCall] = []
    for tc in msg.get("tool_calls") or ():
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
        tool_calls.append(
            ProviderToolCall(
                id=str(tc.get("id") or "call_0"),
                name=str(fn.get("name") or ""),
                arguments=args_str,
            )
        )
    usage_raw = raw.get("usage") or {}
    usage = Usage(
        input_tokens=int(usage_raw.get("prompt_tokens", 0) or 0),
        output_tokens=int(usage_raw.get("completion_tokens", 0) or 0),
    )
    return ProviderResponse(
        provider=provider,
        model=str(raw.get("model") or model),
        text=text,
        reasoning=reasoning,
        tool_calls=tool_calls,
        usage=usage,
        raw=raw,
    )


def _parse_anthropic_response(
    provider: ProviderName, model: str, raw: dict[str, Any]
) -> ProviderResponse:
    texts: list[str] = []
    reasonings: list[str] = []
    tool_calls: list[ProviderToolCall] = []
    for block in raw.get("content") or ():
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "thinking":
            reasonings.append(str(block.get("thinking") or ""))
        elif btype == "text":
            texts.append(str(block.get("text") or ""))
        elif btype == "tool_use":
            tool_calls.append(
                ProviderToolCall(
                    id=str(block.get("id") or "toolu_0"),
                    name=str(block.get("name") or ""),
                    arguments=json.dumps(block.get("input") or {}),
                )
            )
    usage_raw = raw.get("usage") or {}
    usage = Usage(
        input_tokens=int(usage_raw.get("input_tokens", 0) or 0),
        output_tokens=int(usage_raw.get("output_tokens", 0) or 0),
    )
    return ProviderResponse(
        provider=provider,
        model=str(raw.get("model") or model),
        text="\n".join(texts),
        reasoning="\n".join(reasonings),
        tool_calls=tool_calls,
        usage=usage,
        raw=raw,
    )
