"""Local-first Mem0 memory adapter (`harness[mem0]`) with taint blocking and clean Qdrant close."""
from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from pydantic import Field

from harness.core.models import (
    ContractViolation,
    Frozen,
    Ok,
    ReasonCode,
    Verdict,
    VerdictKind,
)
from harness.core.session import Session
from harness.providers.vault import (
    DEFAULT_BASE_URLS,
    CredentialVault,
    ProviderName,
    payload_contains_secrets,
)
from harness.trace.events import Event, GuardVerdict, MemoryRetrieved


class MemoryType(StrEnum):
    """Three strict persistent memory categories."""

    USER_PREFERENCE = "user_preference"
    DOMAIN_FACT = "domain_fact"
    FAILURE_LESSON = "failure_lesson"


class MemoryRecord(Frozen):
    id: str = ""
    memory_type: MemoryType
    content: str
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Mem0ClientProtocol(Protocol):
    def add(
        self,
        messages: str | list[dict[str, Any]],
        *,
        user_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> Any: ...

    def search(
        self,
        query: str,
        *,
        user_id: str,
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> Any: ...


def build_mem0_config(
    *,
    qdrant_path: str | Path = ".harness/mem0_qdrant",
    history_db_path: str | Path = ".harness/mem0_history.db",
    provider: ProviderName | str = ProviderName.OLLAMA,
    llm_model: str | None = None,
    embed_model: str = "nomic-embed-text",
    ollama_base_url: str = "http://localhost:11434",
    vault: CredentialVault | None = None,
) -> dict[str, Any]:
    """Build `mem0.Memory.from_config(...)` dict for embedded local Qdrant + SQLite history."""
    q_path = Path(qdrant_path)
    h_path = Path(history_db_path)
    q_path.parent.mkdir(parents=True, exist_ok=True)
    h_path.parent.mkdir(parents=True, exist_ok=True)

    prov = ProviderName(provider)
    cfg: dict[str, Any] = {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "path": str(q_path),
            },
        },
        "history_db_path": str(h_path),
        "version": "v1.1",
    }

    if prov is ProviderName.OLLAMA:
        base = ollama_base_url.rstrip("/").removesuffix("/v1")
        chosen_llm = llm_model or "qwen2.5"
        cfg["llm"] = {
            "provider": "ollama",
            "config": {
                "model": chosen_llm,
                "ollama_base_url": base,
            },
        }
        cfg["embedder"] = {
            "provider": "ollama",
            "config": {
                "model": embed_model,
                "ollama_base_url": base,
            },
        }
        return cfg

    resolved_vault = vault or CredentialVault()
    cred = resolved_vault.get(prov)
    api_key = cred.api_key.get_secret_value() if cred.api_key is not None else None
    if not api_key:
        raise RuntimeError(f"Missing BYOK API key for Mem0 provider {prov.value}")

    if prov is ProviderName.ANTHROPIC:
        cfg["llm"] = {
            "provider": "anthropic",
            "config": {
                "model": cred.resolved_model(llm_model),
                "api_key": api_key,
            },
        }
    else:
        cfg["llm"] = {
            "provider": "openai",
            "config": {
                "model": cred.resolved_model(llm_model),
                "api_key": api_key,
                "openai_base_url": cred.resolved_base_url() or DEFAULT_BASE_URLS[prov],
            },
        }
    cfg["embedder"] = {
        "provider": "ollama" if embed_model == "nomic-embed-text" else "openai",
        "config": (
            {"model": embed_model, "ollama_base_url": ollama_base_url.rstrip("/")}
            if embed_model == "nomic-embed-text"
            else {"model": embed_model, "api_key": api_key}
        ),
    }
    return cfg


def _load_mem0_memory(config: dict[str, Any]) -> Any:
    try:
        mem0_mod = importlib.import_module("mem0")
    except ImportError as exc:
        raise RuntimeError(
            "Local Mem0 adapter requires the optional extra: pip install 'agent-harness[mem0]'"
        ) from exc
    return mem0_mod.Memory.from_config(config)


class LocalMem0Adapter:
    """Taint-guarded local Mem0 adapter that cleans up embedded Qdrant locks on shutdown."""

    def __init__(
        self,
        *,
        qdrant_path: str | Path = ".harness/mem0_qdrant",
        history_db_path: str | Path = ".harness/mem0_history.db",
        provider: ProviderName | str = ProviderName.OLLAMA,
        llm_model: str | None = None,
        embed_model: str = "nomic-embed-text",
        ollama_base_url: str = "http://localhost:11434",
        vault: CredentialVault | None = None,
        memory: Any | None = None,
        memory_factory: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.qdrant_path = Path(qdrant_path)
        self.history_db_path = Path(history_db_path)
        self.provider = ProviderName(provider)
        self.llm_model = llm_model
        self.embed_model = embed_model
        self.ollama_base_url = ollama_base_url
        self._vault = vault
        self._memory: Any | None = memory
        self._memory_factory = memory_factory
        self._closed = False

    def build_config(self) -> dict[str, Any]:
        return build_mem0_config(
            qdrant_path=self.qdrant_path,
            history_db_path=self.history_db_path,
            provider=self.provider,
            llm_model=self.llm_model,
            embed_model=self.embed_model,
            ollama_base_url=self.ollama_base_url,
            vault=self._vault,
        )

    def _ensure_memory(self) -> Any:
        if self._memory is None:
            cfg = self.build_config()
            self._closed = False
            self._memory = (
                self._memory_factory(cfg)
                if self._memory_factory is not None
                else _load_mem0_memory(cfg)
            )
        return self._memory

    def bind_session(self, session: Session) -> None:
        """Bind `close()` to session shutdown so embedded Qdrant never leaks file locks."""
        session.register_close_hook(self.close)

    def close(self) -> None:
        """Explicitly close embedded Qdrant client (`memory.vector_store.client.close()`)."""
        mem = self._memory
        self._memory = None
        if mem is None or self._closed:
            self._closed = True
            return
        self._closed = True
        vector_store = getattr(mem, "vector_store", None)
        client = getattr(vector_store, "client", None)
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()

    def add(
        self,
        content: str,
        *,
        memory_type: MemoryType | str,
        user_id: str = "default",
        session: Session | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Ok | ContractViolation:
        """Persist a categorized memory unless the active session is tainted or leaks BYOK keys."""
        mtype = MemoryType(memory_type)
        if session is not None:
            self.bind_session(session)
            if session.is_tainted:
                msg = (
                    f"Session is tainted ({', '.join(session.taint_sources)}); "
                    "writing to Mem0 persistent memory is blocked."
                )
                session._tracer.emit(
                    GuardVerdict,
                    step=session.steps,
                    guard="mem0.taint",
                    call_id=None,
                    verdict=Verdict(
                        kind=VerdictKind.REJECT,
                        reason=ReasonCode.TAINTED_WRITE_BLOCKED,
                        message=msg,
                    ),
                )
                return ContractViolation(
                    code=ReasonCode.TAINTED_WRITE_BLOCKED,
                    tool="mem0_add",
                    message=msg,
                    hint="Finish the task in an untainted session before saving persistent memories.",
                    recoverable=False,
                )

        if self._vault is not None:
            leaked = payload_contains_secrets(content, self._vault.known_secrets())
            if leaked is not None:
                return ContractViolation(
                    code=ReasonCode.ARG_POLICY_VIOLATION,
                    tool="mem0_add",
                    message=f"Refusing to persist API credential ({leaked}) in Mem0.",
                    hint="Remove secrets from memory content.",
                    recoverable=False,
                )

        mem = self._ensure_memory()
        merged_meta = dict(metadata or {})
        merged_meta["memory_type"] = mtype.value
        raw_res = mem.add(content, user_id=user_id, metadata=merged_meta)
        return Ok(value=raw_res, call_id="mem0_add", tool="mem0_add")

    def search(
        self,
        query: str,
        *,
        memory_types: Sequence[MemoryType | str] | None = None,
        user_id: str = "default",
        limit: int = 5,
        session: Session | None = None,
    ) -> list[MemoryRecord]:
        """Search Mem0 and emit a `MemoryRetrieved` trace event for deterministic replay."""
        allowed_types = (
            [MemoryType(t) for t in memory_types]
            if memory_types is not None
            else list(MemoryType)
        )
        filters: dict[str, Any] | None = None
        if len(allowed_types) == 1:
            filters = {"memory_type": allowed_types[0].value}

        mem = self._ensure_memory()
        raw = mem.search(query, user_id=user_id, limit=limit, filters=filters)
        raw_items = raw.get("results", []) if isinstance(raw, dict) else list(raw or ())

        allowed_values = {t.value for t in allowed_types}
        records: list[MemoryRecord] = []
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            meta = dict(entry.get("metadata") or {})
            raw_type = str(meta.get("memory_type") or MemoryType.DOMAIN_FACT.value)
            if raw_type not in allowed_values:
                continue
            text = str(entry.get("memory") or entry.get("content") or "")
            if not text:
                continue
            score_val = entry.get("score")
            records.append(
                MemoryRecord(
                    id=str(entry.get("id") or ""),
                    memory_type=MemoryType(raw_type),
                    content=text,
                    score=float(score_val) if score_val is not None else None,
                    metadata=meta,
                )
            )

        if session is not None:
            self.bind_session(session)
            serialized_items = [r.model_dump(mode="json") for r in records]
            session.attach_mem0_context(serialized_items)
            session._tracer.emit(
                MemoryRetrieved,
                step=session.steps,
                query=query,
                memory_types=[t.value for t in allowed_types],
                items=serialized_items,
            )
        return records

    @staticmethod
    def replay_from_trace(events: Sequence[Event], *, query: str | None = None) -> list[MemoryRecord]:
        """Reconstruct `MemoryRecord` entries strictly from trace events without touching Qdrant."""
        out: list[MemoryRecord] = []
        for ev in events:
            if isinstance(ev, MemoryRetrieved):
                if query is not None and ev.query != query:
                    continue
                for item in ev.items:
                    out.append(MemoryRecord.model_validate(item))
        return out
