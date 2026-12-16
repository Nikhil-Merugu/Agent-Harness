"""Protocol-level MCP (Model Context Protocol) proxy routing `tools/list` and `tools/call` through `Session`."""
from __future__ import annotations

import asyncio
import contextlib
import importlib
import inspect
import json
import operator
import os
import sys
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import anyio
import anyio.lowlevel
import yaml
from anyio.abc import Process, SocketStream
from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator

from harness.core.hashing import canonical_json, strict_json_loads
from harness.core.models import (
    Budgets,
    ContractViolation,
    ExecutionMode,
    Frozen,
    Halt,
    Ok,
    SideEffect,
    Verdict,
    VerdictKind,
)
from harness.core.session import Harness, Session
from harness.telemetry import extracted_context_scope, inject_w3c_headers
from harness.tools.registry import ToolRegistry, ToolSpec
from harness.trace.events import GuardVerdict

_DEFAULT_PROTOCOL_VERSION = "2024-11-05"


def _load_mcp_sdk() -> tuple[Any, Any]:
    """Lazily load the optional `mcp` SDK (`pip install 'agent-harness[mcp]'`)."""
    try:
        mcp = importlib.import_module("mcp")
        mcp_types = importlib.import_module("mcp.types")
    except ImportError as exc:
        raise RuntimeError(
            "MCP SDK adapter requires the optional extra: pip install 'agent-harness[mcp]'"
        ) from exc
    return mcp, mcp_types


def _default_input_schema() -> dict[str, Any]:
    empty_props: dict[str, Any] = {}
    return {"type": "object", "properties": empty_props, "additionalProperties": False}


@dataclass(frozen=True)
class MCPToolDescriptor:
    """Normalized MCP tool metadata from `tools/list`."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=_default_input_schema)


class MCPUnavailableError(RuntimeError):
    """Raised when an upstream MCP server is unreachable or times out."""


class MCPUpstream(Protocol):
    """Transport-agnostic interface for an upstream MCP tool server."""

    async def list_tools(self) -> list[MCPToolDescriptor]: ...
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any: ...
    async def close(self) -> None: ...


class MCPSdkUpstream:
    """Adapter wrapping an initialized `mcp.ClientSession` behind `MCPUpstream`."""

    def __init__(self, client_session: Any) -> None:
        self._session = client_session

    @classmethod
    def from_client_session(cls, client_session: Any) -> MCPSdkUpstream:
        _load_mcp_sdk()
        return cls(client_session)

    async def list_tools(self) -> list[MCPToolDescriptor]:
        res = await self._session.list_tools()
        tools: list[MCPToolDescriptor] = []
        for item in getattr(res, "tools", ()):
            raw_schema = getattr(item, "inputSchema", None)
            schema = dict(raw_schema) if raw_schema else _default_input_schema()
            tools.append(
                MCPToolDescriptor(
                    name=item.name,
                    description=getattr(item, "description", None) or "",
                    input_schema=schema,
                )
            )
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        res = await self._session.call_tool(name, arguments=arguments)
        is_error = bool(getattr(res, "isError", False))
        content = getattr(res, "content", None) or []
        texts = [getattr(c, "text", str(c)) for c in content]
        text = "\n".join(texts)
        if is_error:
            raise RuntimeError(text or f"Upstream MCP tool '{name}' returned isError=true")
        structured = getattr(res, "structuredContent", None)
        if structured is not None:
            return structured
        if len(texts) == 1:
            try:
                return json.loads(texts[0])
            except Exception:  # noqa: BLE001 - preserve plain text payload
                return texts[0]
        return texts

    async def close(self) -> None:
        return None


class SubprocessMCPUpstream:
    """Zero-dependency newline-delimited JSON-RPC 2.0 client over stdio subprocess."""

    def __init__(self, command: Sequence[str], *, env: dict[str, str] | None = None) -> None:
        if not command:
            raise ValueError("Upstream command must not be empty")
        self._command = list(command)
        self._env = env
        self._proc: Process | None = None
        self._buf = bytearray()
        self._next_id = 1
        self._lock = anyio.Lock()
        self._initialized = False

    async def _ensure_started(self) -> Process:
        if self._proc is None:
            env = dict(os.environ if self._env is None else self._env)
            w3c_headers: dict[str, str] = {}
            inject_w3c_headers(w3c_headers)
            if "traceparent" in w3c_headers:
                env["TRACEPARENT"] = w3c_headers["traceparent"]
            if "tracestate" in w3c_headers:
                env["TRACESTATE"] = w3c_headers["tracestate"]
            if "baggage" in w3c_headers:
                env["BAGGAGE"] = w3c_headers["baggage"]
            self._proc = await anyio.open_process(self._command, env=env)
        if not self._initialized:
            self._initialized = True
            empty_caps: dict[str, Any] = {}
            await self._rpc(
                "initialize",
                {
                    "protocolVersion": _DEFAULT_PROTOCOL_VERSION,
                    "capabilities": empty_caps,
                    "clientInfo": {"name": "agent-harness-mcp-proxy", "version": "0.1.0"},
                },
            )
            await self._notify("notifications/initialized", {})
        assert self._proc is not None
        return self._proc

    async def _write_message(self, payload: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        raw = (canonical_json(payload) + "\n").encode("utf-8")
        await self._proc.stdin.send(raw)

    async def _read_line(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            nl_idx = self._buf.find(b"\n")
            if nl_idx != -1:
                line = bytes(self._buf[:nl_idx]).strip()
                del self._buf[: nl_idx + 1]
                if not line:
                    continue
                parsed: dict[str, Any] = json.loads(line.decode("utf-8"))
                return parsed
            try:
                chunk = await self._proc.stdout.receive(4096)
            except anyio.EndOfStream as exc:
                raise RuntimeError("Upstream MCP server closed stdout unexpectedly") from exc
            if not chunk:
                raise RuntimeError("Upstream MCP server closed stdout unexpectedly")
            self._buf.extend(chunk)

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        await self._write_message({"jsonrpc": "2.0", "method": method, "params": params})

    async def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        rpc_params = dict(params)
        meta_raw = rpc_params.get("_meta")
        meta = dict(meta_raw) if isinstance(meta_raw, dict) else {}
        inject_w3c_headers(meta)
        if meta:
            rpc_params["_meta"] = meta
        await self._write_message(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": rpc_params}
        )
        while True:
            msg = await self._read_line()
            # Skip server-initiated notifications while waiting for our reply
            if "id" not in msg or msg.get("id") != req_id:
                continue
            if "error" in msg and msg["error"] is not None:
                err = msg["error"]
                raise RuntimeError(
                    f"Upstream JSON-RPC error ({err.get('code')}): {err.get('message')}"
                )
            return cast(dict[str, Any], msg.get("result", {}))

    async def list_tools(self) -> list[MCPToolDescriptor]:
        async with self._lock:
            await self._ensure_started()
            result = await self._rpc("tools/list", {})
        tools: list[MCPToolDescriptor] = []
        for raw in result.get("tools", ()):
            raw_schema = raw.get("inputSchema")
            schema = dict(raw_schema) if raw_schema else _default_input_schema()
            tools.append(
                MCPToolDescriptor(
                    name=str(raw["name"]),
                    description=str(raw.get("description") or ""),
                    input_schema=schema,
                )
            )
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        async with self._lock:
            await self._ensure_started()
            result = await self._rpc(
                "tools/call",
                {"name": name, "arguments": arguments},
            )
        return _extract_mcp_tool_result(name, result)

    async def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._initialized = False
        if proc is not None:
            with anyio.CancelScope(shield=True):
                if proc.stdin is not None:
                    with contextlib.suppress(Exception):
                        await proc.stdin.aclose()
                with contextlib.suppress(Exception):
                    proc.terminate()
                with contextlib.suppress(Exception):
                    await proc.aclose()
                transport = getattr(proc, "_transport", None)
                if transport is not None:
                    with contextlib.suppress(Exception):
                        transport.close()
                with contextlib.suppress(Exception):
                    await anyio.lowlevel.checkpoint()
                    await anyio.lowlevel.checkpoint()


def _extract_mcp_tool_result(tool_name: str, result: dict[str, Any]) -> Any:
    """Normalize a standard MCP `tools/call` result dict into a Python value or exception."""
    content = result.get("content") or []
    texts: list[str] = []
    for item in content:
        if isinstance(item, dict):
            if "text" in item:
                texts.append(str(item["text"]))
            else:
                texts.append(canonical_json(item))
        else:
            texts.append(str(item))
    joined = "\n".join(texts)
    if result.get("isError"):
        raise RuntimeError(joined or f"Upstream MCP tool '{tool_name}' returned isError=true")
    if "structuredContent" in result and result["structuredContent"] is not None:
        return result["structuredContent"]
    if len(texts) == 1:
        try:
            return json.loads(texts[0])
        except Exception:  # noqa: BLE001 - return plain text if not JSON
            return texts[0]
    if len(texts) == 0:
        return None
    return texts


def _json_type_to_annotation(schema: dict[str, Any], *, model_prefix: str) -> Any:
    raw_type = schema.get("type")
    if isinstance(raw_type, list):
        non_null = [t for t in raw_type if t != "null"]
        allow_none = "null" in raw_type
        inner = (
            _json_type_to_annotation({**schema, "type": non_null[0]}, model_prefix=model_prefix)
            if len(non_null) == 1
            else Any
        )
        return (inner | None) if allow_none else inner

    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        values = tuple(schema["enum"])
        return operator.getitem(cast(Any, Literal), values)

    if raw_type == "string":
        return str
    if raw_type == "integer":
        return int
    if raw_type == "number":
        return float | int
    if raw_type == "boolean":
        return bool
    if raw_type == "null":
        return type(None)
    if raw_type == "array":
        items = schema.get("items")
        if isinstance(items, dict):
            elem_type = _json_type_to_annotation(items, model_prefix=f"{model_prefix}Item")
            return list[elem_type]  # type: ignore[valid-type]
        return list[Any]
    if raw_type == "object":
        if isinstance(schema.get("properties"), dict):
            return json_schema_to_model(model_prefix, schema)
        return dict[str, Any]
    return Any


def json_schema_to_model(name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """Convert an MCP JSON Schema object into a strict Pydantic v2 input model."""
    props = schema.get("properties")
    required = set(schema.get("required") or ())
    extra_flag = schema.get("additionalProperties", False)
    extra_mode: Literal["allow", "forbid"] = "allow" if extra_flag is True else "forbid"

    fields: dict[str, Any] = {}
    if isinstance(props, dict):
        for field_name, field_schema in props.items():
            sub_schema = field_schema if isinstance(field_schema, dict) else {}
            ann = _json_type_to_annotation(
                sub_schema,
                model_prefix=f"{name}_{field_name}",
            )
            field_kwargs: dict[str, Any] = {}
            if "minimum" in sub_schema and isinstance(sub_schema["minimum"], (int, float)):
                field_kwargs["ge"] = sub_schema["minimum"]
            if "maximum" in sub_schema and isinstance(sub_schema["maximum"], (int, float)):
                field_kwargs["le"] = sub_schema["maximum"]
            if "minLength" in sub_schema and isinstance(sub_schema["minLength"], int):
                field_kwargs["min_length"] = sub_schema["minLength"]
            if "maxLength" in sub_schema and isinstance(sub_schema["maxLength"], int):
                field_kwargs["max_length"] = sub_schema["maxLength"]

            if field_name in required:
                default_val: Any = ...
            elif "default" in sub_schema:
                default_val = sub_schema["default"]
            else:
                default_val = None
                ann = ann | None

            fields[field_name] = (
                ann,
                Field(default=default_val, **field_kwargs) if field_kwargs else default_val,
            )

    clean = "".join(part.capitalize() for part in name.replace("-", "_").split("_")) or "MCPTool"
    return create_model(
        f"{clean}MCPInput",
        __config__=ConfigDict(extra=extra_mode, strict=True),
        **fields,
    )


def _normalize_side_effect(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().lower()
    return value


class MCPToolRule(Frozen):
    """Per-tool guard policy loaded from `policy.yaml` or constructed in Python."""

    side_effect: SideEffect = SideEffect.WRITE
    untrusted: bool | None = None
    allow_when_tainted: bool = False
    version: str = "1"
    timeout_ms: int = 5_000
    retries: int = 0
    max_output_bytes: int = 65_536
    max_calls: int | None = None
    allowed: bool = True
    requires: tuple[str, ...] = ()
    allow_repeat: int = 0
    breaker_threshold: int | None = None
    breaker_cooldown_ms: int | None = None
    ttl_seconds: int | None = None
    depends_on_state: tuple[str, ...] = ()
    input_schema: dict[str, Any] | None = None
    description: str = ""

    _norm_side_effect = field_validator("side_effect", mode="before")(_normalize_side_effect)


class MCPProxyPolicy(Frozen):
    """Top-level policy configuration for `MCPProxy` and `harness mcp-proxy`."""

    budgets: Budgets = Field(default_factory=Budgets)
    trace_dir: str | None = None
    cache_url: str | None = None
    allow_unlisted: bool = False
    default_side_effect: SideEffect = SideEffect.WRITE
    taint_all_reads: bool = False
    halt_on_tainted_write: bool = False
    tools: dict[str, MCPToolRule] = Field(default_factory=dict)

    _norm_default_side_effect = field_validator("default_side_effect", mode="before")(
        _normalize_side_effect
    )


def load_mcp_policy(path: str | Path) -> MCPProxyPolicy:
    """Parse and strictly validate a YAML `policy.yaml` file."""
    raw_text = Path(path).read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw_text) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Policy file {path} must define a YAML mapping")
    return MCPProxyPolicy.model_validate(loaded)


class MCPProxy:
    """Framework-agnostic MCP server/proxy routing `tools/list` and `tools/call` through `Session`."""

    def __init__(
        self,
        *,
        session: Session | None = None,
        harness: Harness | None = None,
        upstream: MCPUpstream | None = None,
        policy: MCPProxyPolicy | None = None,
        run_id: str | None = None,
        task: str = "mcp-proxy",
        fallbacks: dict[str, Callable[..., Any]] | None = None,
        sync_timeout_s: float = 5.0,
    ) -> None:
        if session is not None and harness is not None:
            raise ValueError("Pass either 'session' or 'harness', not both")
        self.policy = policy or MCPProxyPolicy()
        self.upstream = upstream
        self.sync_timeout_s = max(0.05, float(sync_timeout_s))

        if session is not None:
            self.harness: Harness | None = None
            self.session = session
            self._owns_session = False
        else:
            h = harness or Harness(
                budgets=self.policy.budgets,
                trace_dir=self.policy.trace_dir,
                cache_url=self.policy.cache_url,
            )
            self.harness = h
            self.session = h.session(
                run_id=run_id,
                task=task,
                budgets=self.policy.budgets,
                taint_all_reads=self.policy.taint_all_reads,
                halt_on_tainted_write=self.policy.halt_on_tainted_write,
            )
            self._owns_session = True

        self._descriptions: dict[str, str] = {}
        self._schemas: dict[str, dict[str, Any]] = {}
        self._cached_descriptors: dict[str, MCPToolDescriptor] = {}
        self._degraded_specs: set[str] = set()
        self._fallbacks: dict[str, Callable[..., Any]] = dict(fallbacks or {})
        self.degraded: bool = False
        self.last_upstream_error: str | None = None
        self.fallback_invocations: int = 0
        self._synced = False
        self._call_counter = 0

    @property
    def upstream_status(self) -> Literal["connected", "degraded", "unavailable", "not_configured"]:
        if self.upstream is None:
            return "not_configured"
        if self.degraded:
            if self._exposed_specs() or self._fallbacks:
                return "degraded"
            return "unavailable"
        return "connected"

    def register_fallback(self, tool_name: str, fn: Callable[..., Any]) -> None:
        """Register a local fallback function used when upstream MCP calls fail."""
        self._fallbacks[tool_name] = fn

    def register_proxied_tool(
        self,
        descriptor: MCPToolDescriptor,
        *,
        rule: MCPToolRule | None = None,
        replace: bool = False,
    ) -> ToolSpec:
        """Bind a remote upstream MCP tool into `session.registry` so it runs through guards."""
        if self.upstream is None:
            raise RuntimeError("Cannot register a remote MCP tool without an upstream client")
        resolved = rule or MCPToolRule(side_effect=self.policy.default_side_effect)
        effective_schema = resolved.input_schema or descriptor.input_schema
        input_model = json_schema_to_model(descriptor.name, effective_schema)
        upstream = self.upstream
        tool_name = descriptor.name
        proxy = self

        async def _forward(**kwargs: Any) -> Any:
            try:
                res = await upstream.call_tool(tool_name, kwargs)
                proxy.degraded = False
                proxy.last_upstream_error = None
                return res
            except (OSError, RuntimeError, TimeoutError, anyio.EndOfStream, ValueError) as exc:
                proxy.degraded = True
                proxy.last_upstream_error = str(exc)
                fb = proxy._fallbacks.get(tool_name)
                if fb is not None:
                    proxy.fallback_invocations += 1
                    out = fb(**kwargs)
                    if inspect.isawaitable(out):
                        return await out
                    return out
                raise MCPUnavailableError(
                    f"MCP upstream unavailable for '{tool_name}': {exc}"
                ) from exc

        _forward.__name__ = tool_name
        _forward.__doc__ = resolved.description or descriptor.description or None

        spec = ToolSpec(
            name=tool_name,
            fn=_forward,
            input_model=input_model,
            version=resolved.version,
            side_effect=resolved.side_effect,
            timeout_ms=resolved.timeout_ms,
            retries=resolved.retries,
            max_output_bytes=resolved.max_output_bytes,
            requires=resolved.requires,
            max_calls=resolved.max_calls,
            allowed=resolved.allowed,
            allow_repeat=resolved.allow_repeat,
            untrusted=resolved.untrusted,
            allow_when_tainted=resolved.allow_when_tainted,
            breaker_threshold=resolved.breaker_threshold,
            breaker_cooldown_ms=resolved.breaker_cooldown_ms,
            ttl_seconds=resolved.ttl_seconds,
            depends_on_state=resolved.depends_on_state,
        )
        self.session.registry.register(spec, replace=replace)
        self._degraded_specs.discard(tool_name)
        self._descriptions[tool_name] = resolved.description or descriptor.description
        self._schemas[tool_name] = effective_schema
        return spec

    def _register_fallback_or_stub_tool(
        self,
        tool_name: str,
        descriptor: MCPToolDescriptor,
        *,
        rule: MCPToolRule | None = None,
        replace: bool = False,
    ) -> ToolSpec:
        resolved = rule or MCPToolRule(side_effect=self.policy.default_side_effect)
        effective_schema = resolved.input_schema or descriptor.input_schema
        input_model = json_schema_to_model(descriptor.name, effective_schema)
        proxy = self

        async def _degraded_handler(**kwargs: Any) -> Any:
            fb = proxy._fallbacks.get(tool_name)
            if fb is not None:
                proxy.fallback_invocations += 1
                out = fb(**kwargs)
                if inspect.isawaitable(out):
                    return await out
                return out
            err = proxy.last_upstream_error or "upstream unavailable"
            raise MCPUnavailableError(f"MCP upstream unavailable for '{tool_name}': {err}")

        _degraded_handler.__name__ = tool_name
        _degraded_handler.__doc__ = resolved.description or descriptor.description or None

        spec = ToolSpec(
            name=tool_name,
            fn=_degraded_handler,
            input_model=input_model,
            version=resolved.version,
            side_effect=resolved.side_effect,
            timeout_ms=resolved.timeout_ms,
            retries=resolved.retries,
            max_output_bytes=resolved.max_output_bytes,
            requires=resolved.requires,
            max_calls=resolved.max_calls,
            allowed=resolved.allowed,
            allow_repeat=resolved.allow_repeat,
            untrusted=resolved.untrusted,
            allow_when_tainted=resolved.allow_when_tainted,
            breaker_threshold=resolved.breaker_threshold,
            breaker_cooldown_ms=resolved.breaker_cooldown_ms,
            ttl_seconds=resolved.ttl_seconds,
            depends_on_state=resolved.depends_on_state,
        )
        self.session.registry.register(spec, replace=replace)
        self._degraded_specs.add(tool_name)
        self._descriptions[tool_name] = resolved.description or descriptor.description
        self._schemas[tool_name] = effective_schema
        return spec

    async def sync_upstream_tools(self) -> list[str]:
        """Discover upstream MCP tools and bind policy-allowed tools, degrading safely offline."""
        if self._synced and not self.degraded:
            return [spec.name for spec in self.session.registry.list()]

        if self.upstream is None:
            self._synced = True
            return [spec.name for spec in self.session.registry.list()]

        try:
            with anyio.fail_after(self.sync_timeout_s):
                descriptors = await self.upstream.list_tools()
        except (OSError, RuntimeError, TimeoutError, anyio.EndOfStream, ValueError) as exc:
            self.degraded = True
            self.last_upstream_error = str(exc)
            self.session._tracer.emit(
                GuardVerdict,
                step=self.session.steps,
                guard="mcp.degraded",
                call_id=None,
                verdict=Verdict(
                    kind=VerdictKind.ALLOW,
                    message=f"upstream unavailable ({exc}); degraded mode",
                ),
            )
            for tool_name, rule in self.policy.tools.items():
                if tool_name in self.session.registry:
                    continue
                desc = self._cached_descriptors.get(tool_name) or MCPToolDescriptor(
                    name=tool_name,
                    description=rule.description,
                    input_schema=rule.input_schema or _default_input_schema(),
                )
                self._register_fallback_or_stub_tool(tool_name, desc, rule=rule)
            if self.policy.allow_unlisted:
                for tool_name in list(self._fallbacks):
                    if tool_name in self.session.registry:
                        continue
                    desc = self._cached_descriptors.get(tool_name) or MCPToolDescriptor(name=tool_name)
                    self._register_fallback_or_stub_tool(tool_name, desc)
            return [spec.name for spec in self.session.registry.list()]

        self._synced = True
        self.degraded = False
        self.last_upstream_error = None
        by_name = {d.name: d for d in descriptors}
        self._cached_descriptors.update(by_name)

        # 1. Register explicitly listed tools in policy.tools (replace degraded stubs if reconnected).
        for tool_name, rule in self.policy.tools.items():
            found_desc = by_name.get(tool_name)
            if tool_name in self.session.registry and tool_name not in self._degraded_specs:
                if found_desc is not None:
                    self._descriptions.setdefault(tool_name, found_desc.description)
                continue
            resolved_desc = found_desc or MCPToolDescriptor(
                name=tool_name,
                description=rule.description,
                input_schema=rule.input_schema or _default_input_schema(),
            )
            self.register_proxied_tool(
                resolved_desc,
                rule=rule,
                replace=tool_name in self.session.registry,
            )

        # 2. If allow_unlisted=True, bind remaining discovered upstream tools with fail-closed default.
        if self.policy.allow_unlisted:
            for desc in descriptors:
                if desc.name in self.session.registry:
                    self._descriptions.setdefault(desc.name, desc.description)
                    continue
                self.register_proxied_tool(desc)

        return [spec.name for spec in self.session.registry.list()]

    async def health_check(self) -> dict[str, Any]:
        """Probe upstream MCP connectivity and return orchestrator health metadata."""
        if self.upstream is None:
            return {
                "status": "healthy",
                "upstream_status": "not_configured",
                "degraded": False,
                "registered_tools": len(self._exposed_specs()),
                "fallbacks": sorted(self._fallbacks),
                "fallback_invocations": self.fallback_invocations,
            }
        try:
            with anyio.fail_after(self.sync_timeout_s):
                descriptors = await self.upstream.list_tools()
            self.degraded = False
            self.last_upstream_error = None
            self._cached_descriptors.update({d.name: d for d in descriptors})
            return {
                "status": "healthy",
                "upstream_status": "connected",
                "degraded": False,
                "discovered_tools": len(descriptors),
                "registered_tools": len(self._exposed_specs()),
                "fallbacks": sorted(self._fallbacks),
                "fallback_invocations": self.fallback_invocations,
            }
        except (OSError, RuntimeError, TimeoutError, anyio.EndOfStream, ValueError) as exc:
            self.degraded = True
            self.last_upstream_error = str(exc)
            can_serve = bool(self._exposed_specs() or self._fallbacks)
            return {
                "status": "degraded" if can_serve else "unhealthy",
                "upstream_status": self.upstream_status,
                "degraded": True,
                "error": self.last_upstream_error,
                "registered_tools": len(self._exposed_specs()),
                "fallbacks": sorted(self._fallbacks),
                "fallback_invocations": self.fallback_invocations,
            }

    def _exposed_specs(self) -> list[ToolSpec]:
        registry: ToolRegistry = self.session.registry
        allowed_set = self.session._allowed_tools
        denied_set = self.session._denied_tools
        exposed: list[ToolSpec] = []
        for spec in registry.list():
            if not spec.allowed:
                continue
            if (
                self.session._mode is ExecutionMode.PLAN
                and spec.side_effect is SideEffect.WRITE
            ):
                continue
            if allowed_set is not None and spec.name not in allowed_set:
                continue
            if spec.name in denied_set:
                continue
            exposed.append(spec)
        return exposed

    async def handle_tools_list(self, req_id: Any = None) -> dict[str, Any]:
        """Handle MCP `tools/list`, returning only registered & allowed tools."""
        await self.sync_upstream_tools()
        specs = self._exposed_specs()
        self.session._tracer.emit(
            GuardVerdict,
            step=self.session.steps,
            guard="mcp.tools_list",
            call_id=f"mcp_list_{req_id}" if req_id is not None else None,
            verdict=Verdict(
                kind=VerdictKind.ALLOW,
                message=f"exposed={len(specs)}",
            ),
        )
        tools_payload: list[dict[str, Any]] = []
        for spec in specs:
            schema = self._schemas.get(spec.name) or spec.input_model.model_json_schema()
            desc = self._descriptions.get(spec.name) or (spec.fn.__doc__ or "").strip()
            tools_payload.append(
                {
                    "name": spec.name,
                    "description": desc,
                    "inputSchema": schema,
                }
            )
        return {
            "tools": tools_payload,
            "_meta": {
                "harness": {
                    "degraded": self.degraded,
                    "upstream_status": self.upstream_status,
                    "error": self.last_upstream_error,
                }
            },
        }

    async def handle_tools_call(
        self, name: str, arguments: dict[str, Any] | str | None, *, call_id: str | None = None
    ) -> dict[str, Any]:
        """Handle MCP `tools/call` by routing through `Session.execute()`."""
        await self.sync_upstream_tools()
        self._call_counter += 1
        resolved_call_id = call_id or f"mcp_{self._call_counter}"
        raw_args: dict[str, Any] | str = {} if arguments is None else arguments
        result = await self.session.execute(
            {"tool": name, "args": raw_args},
            call_id=resolved_call_id,
        )

        if isinstance(result, Ok):
            value = result.value
            if isinstance(value, str):
                text = value
            else:
                text = canonical_json(value)
            payload_meta: dict[str, Any] = {
                "cached": result.cached,
                "latency_ms": result.latency_ms,
                "is_tainted": self.session.is_tainted,
                "degraded": self.degraded,
                "upstream_status": self.upstream_status,
            }
            payload: dict[str, Any] = {
                "content": [{"type": "text", "text": text}],
                "isError": False,
                "_meta": {"harness": payload_meta},
            }
            if isinstance(value, dict):
                payload["structuredContent"] = value
            return payload

        if isinstance(result, ContractViolation):
            return {
                "content": [{"type": "text", "text": result.render()}],
                "isError": True,
                "_meta": {
                    "harness": {
                        "reason_code": result.code.value,
                        "tool": result.tool,
                        "recoverable": result.recoverable,
                        "is_tainted": self.session.is_tainted,
                        "degraded": self.degraded,
                        "upstream_status": self.upstream_status,
                    }
                },
            }

        assert isinstance(result, Halt)
        return {
            "content": [{"type": "text", "text": f"HALT[{result.reason.value}] {result.message}"}],
            "isError": True,
            "_meta": {
                "harness": {
                    "halted": True,
                    "reason_code": result.reason.value,
                    "status": result.status.value,
                    "checkpoint": result.checkpoint,
                    "is_tainted": self.session.is_tainted,
                }
            },
        }

    async def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
        req_id = message.get("id")
        method = message.get("method")
        params_raw = message.get("params")
        params: dict[str, Any] = params_raw if isinstance(params_raw, dict) else {}
        meta_raw = params.get("_meta")
        meta: dict[str, Any] = meta_raw if isinstance(meta_raw, dict) else {}

        async def _dispatch_message() -> dict[str, Any] | None:
            if not isinstance(method, str):
                if req_id is None:
                    return None
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32600, "message": "Invalid JSON-RPC request"},
                }

            # Notifications do not receive a JSON-RPC response
            if req_id is None:
                if method == "notifications/initialized":
                    await self.sync_upstream_tools()
                return None

            try:
                if method == "initialize":
                    await self.sync_upstream_tools()
                    requested_ver = (
                        params.get("protocolVersion")
                        if isinstance(params, dict) and isinstance(params.get("protocolVersion"), str)
                        else _DEFAULT_PROTOCOL_VERSION
                    )
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": requested_ver,
                            "capabilities": {"tools": {"listChanged": False}},
                            "serverInfo": {
                                "name": "agent-harness-mcp-proxy",
                                "version": "0.1.0",
                            },
                        },
                    }

                if method == "ping":
                    ping_result: dict[str, Any] = {}
                    return {"jsonrpc": "2.0", "id": req_id, "result": ping_result}

                if method == "tools/list":
                    res = await self.handle_tools_list(req_id=req_id)
                    return {"jsonrpc": "2.0", "id": req_id, "result": res}

                if method == "tools/call":
                    if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                        return {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32602, "message": "tools/call requires params.name"},
                        }
                    res = await self.handle_tools_call(
                        params["name"],
                        params.get("arguments"),
                        call_id=f"rpc_{req_id}",
                    )
                    return {"jsonrpc": "2.0", "id": req_id, "result": res}

                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            except Exception as exc:  # noqa: BLE001 - normalize unexpected JSON-RPC handler failures
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": str(exc)},
                }

        with extracted_context_scope(meta):
            return await _dispatch_message()

    async def serve_stdio(
        self,
        *,
        stdin: Any | None = None,
        stdout: Any | None = None,
    ) -> None:
        """Serve MCP JSON-RPC 2.0 over newline-delimited stdio streams until EOF."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout

        def _read_next_line() -> str:
            return str(in_stream.readline())

        def _write_line(line: str) -> None:
            out_stream.write(line)
            out_stream.flush()

        try:
            while True:
                line = await anyio.to_thread.run_sync(_read_next_line)
                if line == "":
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    msg = strict_json_loads(stripped)
                except ValueError as exc:
                    err_resp = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                    await anyio.to_thread.run_sync(
                        _write_line, canonical_json(err_resp) + "\n"
                    )
                    continue
                if not isinstance(msg, dict):
                    continue
                response = await self.handle_message(msg)
                if response is not None:
                    await anyio.to_thread.run_sync(
                        _write_line, canonical_json(response) + "\n"
                    )
        finally:
            await self.aclose()

    async def serve_sse(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        on_ready: Callable[[str, int], None] | None = None,
    ) -> None:
        """Serve MCP HTTP+SSE (`/sse` + `/messages`) and direct JSON-RPC (`POST /mcp`)."""
        sessions: dict[str, asyncio.Queue[str]] = {}
        listener = await anyio.create_tcp_listener(local_host=host, local_port=port)
        sock = listener.extra(anyio.abc.SocketAttribute.raw_socket)
        bound_host, bound_port = sock.getsockname()[:2]
        if on_ready is not None:
            on_ready(str(bound_host), int(bound_port))

        async def _handle_conn(conn: SocketStream) -> None:
            async with conn:
                raw_buf = bytearray()
                while b"\r\n\r\n" not in raw_buf:
                    chunk = await conn.receive(4096)
                    if not chunk:
                        return
                    raw_buf.extend(chunk)
                header_end = raw_buf.index(b"\r\n\r\n")
                header_text = raw_buf[:header_end].decode("latin-1")
                body_rest = bytearray(raw_buf[header_end + 4 :])
                lines = header_text.split("\r\n")
                req_parts = lines[0].split(" ")
                if len(req_parts) < 2:
                    return
                method = req_parts[0].upper()
                target = req_parts[1]
                path, _, query = target.partition("?")
                headers: dict[str, str] = {}
                for hdr in lines[1:]:
                    if ":" in hdr:
                        k, v = hdr.split(":", 1)
                        headers[k.strip().lower()] = v.strip()

                content_len = int(headers.get("content-length", "0") or "0")
                while len(body_rest) < content_len:
                    more = await conn.receive(4096)
                    if not more:
                        break
                    body_rest.extend(more)
                body_bytes = bytes(body_rest[:content_len])

                if method == "GET" and path == "/sse":
                    sid = uuid.uuid4().hex[:12]
                    q: asyncio.Queue[str] = asyncio.Queue()
                    sessions[sid] = q
                    try:
                        with contextlib.suppress(Exception):
                            await conn.send(
                                (
                                    "HTTP/1.1 200 OK\r\n"
                                    "Content-Type: text/event-stream\r\n"
                                    "Cache-Control: no-cache\r\n"
                                    "Connection: keep-alive\r\n\r\n"
                                    f"event: endpoint\ndata: /messages?session_id={sid}\n\n"
                                ).encode()
                            )
                            while True:
                                event_payload = await q.get()
                                await conn.send(
                                    f"event: message\ndata: {event_payload}\n\n".encode()
                                )
                    finally:
                        sessions.pop(sid, None)
                    return

                if method == "POST" and path in {"/messages", "/mcp"}:
                    try:
                        rpc_msg = strict_json_loads(body_bytes.decode("utf-8"))
                    except ValueError as exc:
                        err = canonical_json(
                            {
                                "jsonrpc": "2.0",
                                "id": None,
                                "error": {"code": -32700, "message": str(exc)},
                            }
                        )
                        await conn.send(
                            (
                                f"HTTP/1.1 400 Bad Request\r\n"
                                f"Content-Type: application/json\r\n"
                                f"Content-Length: {len(err)}\r\n"
                                f"Connection: close\r\n\r\n{err}"
                            ).encode()
                        )
                        return

                    resp = await self.handle_message(rpc_msg)
                    if path == "/messages":
                        sid = ""
                        for part in query.split("&"):
                            if part.startswith("session_id="):
                                sid = part.split("=", 1)[1]
                        if resp is not None and sid in sessions:
                            await sessions[sid].put(canonical_json(resp))
                        ack = b'{"accepted":true}'
                        await conn.send(
                            f"HTTP/1.1 202 Accepted\r\n"
                            f"Content-Type: application/json\r\n"
                            f"Content-Length: {len(ack)}\r\n"
                            f"Connection: close\r\n\r\n".encode("ascii")
                            + ack
                        )
                        return

                    resp_json = canonical_json(resp) if resp is not None else "{}"
                    resp_bytes = resp_json.encode("utf-8")
                    await conn.send(
                        f"HTTP/1.1 200 OK\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: {len(resp_bytes)}\r\n"
                        f"Connection: close\r\n\r\n".encode("ascii")
                        + resp_bytes
                    )
                    return

                not_found = b'{"error":"not_found"}'
                await conn.send(
                    f"HTTP/1.1 404 Not Found\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(not_found)}\r\n"
                    f"Connection: close\r\n\r\n".encode("ascii")
                    + not_found
                )

        try:
            await listener.serve(_handle_conn)
        finally:
            with anyio.CancelScope(shield=True):
                with contextlib.suppress(Exception):
                    await listener.aclose()
                await self.aclose()

    async def aclose(self) -> None:
        with anyio.CancelScope(shield=True):
            if self._owns_session:
                self.session.__exit__(None, None, None)
                self.session._tracer.close()
            if self.upstream is not None:
                await self.upstream.close()


__all__ = [
    "MCPProxy",
    "MCPProxyPolicy",
    "MCPSdkUpstream",
    "MCPToolDescriptor",
    "MCPToolRule",
    "MCPUnavailableError",
    "MCPUpstream",
    "SubprocessMCPUpstream",
    "json_schema_to_model",
    "load_mcp_policy",
]
