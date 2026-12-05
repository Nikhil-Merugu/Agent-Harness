"""Multi-provider BYOK LLM router (DeepSeek, OpenAI, Anthropic, OpenRouter, Ollama)."""
from __future__ import annotations

import functools
import json
import urllib.error
import urllib.request
from typing import Any, Protocol

import anyio
from pydantic import Field

from harness.core.models import Frozen, Usage
from harness.providers.vault import CredentialVault, ProviderConfig, ProviderName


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
    tool_calls: list[ProviderToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    raw: dict[str, Any] = Field(default_factory=dict)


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


class ProviderRegistry:
    """Unified BYOK router for DeepSeek, OpenAI, Anthropic, OpenRouter, and Ollama."""

    def __init__(
        self,
        vault: CredentialVault | None = None,
        *,
        http_client: HttpJsonClient | None = None,
    ) -> None:
        self.vault = vault or CredentialVault()
        self._http: HttpJsonClient = http_client or StdlibHttpJsonClient()

    def resolve_config(self, provider: ProviderName | str | None = None) -> ProviderConfig:
        target = ProviderName(provider) if provider is not None else self.vault.active_provider()
        return self.vault.get(target)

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
    ) -> ProviderResponse:
        cfg = self.resolve_config(provider)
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
        api_key = (
            cfg.api_key.get_secret_value()
            if cfg.api_key is not None
            else "ollama"
        )
        url = f"{base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", **cfg.extra_headers}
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
        tool_calls=tool_calls,
        usage=usage,
        raw=raw,
    )


def _parse_anthropic_response(
    provider: ProviderName, model: str, raw: dict[str, Any]
) -> ProviderResponse:
    texts: list[str] = []
    tool_calls: list[ProviderToolCall] = []
    for block in raw.get("content") or ():
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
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
        tool_calls=tool_calls,
        usage=usage,
        raw=raw,
    )
