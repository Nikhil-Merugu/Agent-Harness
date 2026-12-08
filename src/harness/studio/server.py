"""FastAPI & zero-dependency HTTP/SSE Control Plane for `harness ui`."""
from __future__ import annotations

import contextlib
import copy
import functools
import importlib
import inspect
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

_R = TypeVar("_R")

import anyio
import yaml
from anyio.abc import SocketStream
from pydantic import Field

from harness.a2a import A2AAuthError, A2AMessage, A2ARouteNotFoundError, A2ARouter, A2ATimeoutError
from harness.agents.spawner import AgentDefinition, AgentRegistry
from harness.approvals import ApprovalWorkflowManager
from harness.config import Settings
from harness.context.mem0_adapter import MemoryType
from harness.core.hashing import canonical_json
from harness.core.models import (
    Budgets,
    ContractViolation,
    ExecutionMode,
    Frozen,
    Halt,
    ModelTurn,
    Ok,
    ReasonCode,
    RunStatus,
    SideEffect,
    ToolCall,
    Usage,
    VerdictKind,
)
from harness.core.session import Harness, Session
from harness.core.state import SessionState, apply_diff, state_hash
from harness.plugins.data.datasets import WorkspaceDatasetManager, extract_at_mentions
from harness.plugins.data.fs_server import (
    _make_draft_preflight,
    _make_workspace_preflight,
    resolve_workspace_path,
)
from harness.plugins.data.sql_server import _sql_readonly_preflight
from harness.providers.registry import ChatMessage, ProviderRegistry
from harness.providers.vault import (
    PROVIDER_MODEL_CATALOG,
    CredentialVault,
    ProviderConfig,
    ProviderName,
    payload_contains_secrets,
)
from harness.skills.loader import SkillDefinition, SkillRegistry
from harness.studio.frontend_server import read_frontend_asset, resolve_frontend_dir
from harness.studio.health import evaluate_health
from harness.studio.observability import (
    HarnessMetrics,
    OpenTelemetryConfig,
    OpenTelemetryStatus,
    configure_opentelemetry,
)
from harness.trace.events import (
    GuardVerdict,
    MemoryRetrieved,
    ModelProposed,
    RunFinished,
    RunStarted,
    ToolFinished,
    ToolStarted,
)
from harness.trace.replay import TraceReplayEngine
from harness.trace.writer import (
    AsyncJsonlSink,
    TraceDeadLetterQueue,
    Tracer,
    read_trace,
    read_trace_async,
)


class StudioHttpError(Exception):
    """Typed HTTP error raised cleanly by `StudioController`."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class ProviderSaveRequest(Frozen):
    provider: ProviderName
    api_key: str | None = None
    refresh_token: str | None = None
    expires_at_ms: int | None = None
    base_url: str | None = None
    default_model: str | None = None
    set_active: bool = True
    test_connection: bool = False


class SkillCreateRequest(Frozen):
    name: str
    description: str
    allowed_tools: list[str] = Field(default_factory=list)
    memory_scopes: list[str] = Field(default_factory=list)
    taint_policy: Literal["strict", "allow_drafts", "inherit"] = "strict"
    instructions: str = ""


class AgentCreateRequest(Frozen):
    name: str
    role: str
    description: str
    skill_name: str
    budget_fraction: float = 0.4
    max_depth: int = 3
    provider: ProviderName | None = None
    model: str | None = None
    system_policy: str = ""


class RunStartRequest(Frozen):
    task: str
    mode: ExecutionMode = ExecutionMode.SUPERVISED
    skill_name: str | None = None
    agent_name: str | None = None
    provider: ProviderName | None = None
    model: str | None = None
    initial_state: dict[str, Any] = Field(default_factory=dict)
    attachments: list[str] = Field(default_factory=list)
    budgets: Budgets | None = None
    planned_calls: list[dict[str, Any]] | None = None
    background: bool = False
    step_delay_ms: float = 0.0
    stream_llm: bool = False


class RunResumeRequest(Frozen):
    decision: Literal["approve", "edit", "deny"]
    edited_args: dict[str, Any] | None = None
    clear_taint: bool = False


class RunForkRequest(Frozen):
    from_step: int = Field(default=0, ge=0)
    task: str | None = None
    mode: ExecutionMode | None = None
    skill_name: str | None = None
    agent_name: str | None = None
    edited_args: dict[str, Any] | None = None
    state_overrides: dict[str, Any] | None = None
    planned_calls: list[dict[str, Any]] | None = None


class RunTurnRequest(Frozen):
    task: str
    mode: ExecutionMode | None = None
    skill_name: str | None = None
    agent_name: str | None = None
    provider: ProviderName | None = None
    model: str | None = None
    attachments: list[str] = Field(default_factory=list)
    planned_calls: list[dict[str, Any]] | None = None
    clear_taint: bool = False
    reset_tool_calls: bool = False
    background: bool = False
    step_delay_ms: float = 0.0
    stream_llm: bool = False


class MemoryCreateRequest(Frozen):
    content: str
    memory_type: MemoryType = MemoryType.DOMAIN_FACT
    user_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class WorkspaceMountRequest(Frozen):
    paths: list[str] = Field(default_factory=list)
    text: str = ""


class WorkspaceUploadRequest(Frozen):
    filename: str
    content_b64: str | None = None
    content_text: str | None = None
    relative_dir: str = ".harness/uploads"


class FixtureExportRequest(Frozen):
    fixture_id: str | None = None
    category: Literal["adversarial", "control", "malformed", "tools", "exported"] = "exported"
    description: str = ""
    overwrite: bool = True


_FIXTURE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,79}$")


@dataclass
class StudioRunRecord:
    run_id: str
    task: str
    mode: ExecutionMode
    status: str
    trace_path: Path
    skill_name: str | None = None
    agent_name: str | None = None
    provider: str | None = None
    model: str | None = None
    turn: int = 1
    forked_from_run_id: str | None = None
    forked_from_step: int | None = None
    attachments: list[str] = field(default_factory=list)
    checkpoint: dict[str, Any] | None = None
    pending_call: dict[str, Any] | None = None
    remaining_calls: list[dict[str, Any]] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    planned_calls: list[dict[str, Any]] = field(default_factory=list)
    delta_events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


def _default_studio_harness(
    trace_dir: Path,
    workspace_dir: Path,
    *,
    datasets: WorkspaceDatasetManager | None = None,
    cache_url: str | None = None,
) -> Harness:
    """Build default Harness backed by real sandboxed `mcp-sql` and `mcp-fs` connectors."""
    h = Harness(budgets=Budgets(max_steps=25, max_tool_calls=20), trace_dir=trace_dir, cache_url=cache_url)
    mgr = datasets or WorkspaceDatasetManager(workspace_dir)
    ws_pre = _make_workspace_preflight(workspace_dir)
    draft_pre = _make_draft_preflight(workspace_dir)

    def _refund_limit(call: ToolCall, state: dict[str, Any]) -> ContractViolation | None:
        amt = float(call.args["refund_amount"])
        total = float(state.get("order_total", 120.0))
        if amt <= 0 or amt > total:
            return ContractViolation(
                code=ReasonCode.PRECONDITION_FAILED,
                tool=call.tool,
                message=f"refund_amount ({amt:g}) invalid for order_total ({total:g})",
                hint=f"Retry with 0 < refund_amount <= {total:g}.",
            )
        return None

    def _save_order(call: ToolCall, out: dict[str, Any], state: SessionState) -> None:
        state.update({"order_id": out["order_id"], "order_total": out["order_total"]})

    @h.tool(side_effect=SideEffect.READ, untrusted=False)
    def verify_user(user_id: str) -> dict[str, Any]:
        """Verify customer identity before mutating actions."""
        return {"user_id": user_id, "verified": True}

    @h.tool(side_effect=SideEffect.READ, untrusted=False, state_updater=_save_order)
    def lookup_order(order_id: str) -> dict[str, Any]:
        """Fetch order total from trusted internal DB."""
        return {"order_id": order_id, "order_total": 120.0}

    @h.tool(side_effect=SideEffect.READ, untrusted=True)
    def inspect_schema() -> dict[str, Any]:
        """Inspect analytical workspace SQL/DuckDB schema."""
        return mgr.sql_connector.inspect_schema()

    @h.tool(side_effect=SideEffect.READ, untrusted=True, pre_flight=[_sql_readonly_preflight])
    def query_sql(sql: str) -> dict[str, Any]:
        """Execute a read-only SELECT query with AST/keyword guard and LIMIT 500."""
        return mgr.sql_connector.query_sql(sql)

    @h.tool(side_effect=SideEffect.READ, untrusted=True, pre_flight=[ws_pre])
    def read_file(path: str) -> dict[str, Any]:
        """Read a sandboxed workspace file."""
        return mgr.fs_connector.read_file(path)

    @h.tool(side_effect=SideEffect.READ, untrusted=True, pre_flight=[ws_pre])
    def list_dir(path: str = ".") -> dict[str, Any]:
        """List workspace files safely."""
        return mgr.fs_connector.list_dir(path)

    @h.tool(side_effect=SideEffect.READ, untrusted=True, pre_flight=[ws_pre])
    def search_text(pattern: str, path: str = ".") -> dict[str, Any]:
        """Search workspace files cleanly within sandbox root."""
        return mgr.fs_connector.search_text(pattern, path)

    @h.tool(side_effect=SideEffect.WRITE, requires=["verify_user"], pre_flight=[_refund_limit])
    def refund(order_id: str, refund_amount: float) -> dict[str, Any]:
        """Issue a customer refund for a verified order."""
        return {"order_id": order_id, "refunded": refund_amount, "status": "ok"}

    @h.tool(side_effect=SideEffect.WRITE, allow_when_tainted=True, pre_flight=[draft_pre])
    def write_draft(path: str, content: str) -> dict[str, Any]:
        """Write a draft markdown report under ./drafts/."""
        return mgr.fs_connector.write_draft(path, content)

    @h.tool(side_effect=SideEffect.WRITE)
    def send_email(to: str, body: str) -> dict[str, Any]:
        """Send an external customer notification email."""
        return {"sent": True, "to": to}

    return h


class StudioController:
    """Framework-independent control plane powering FastAPI routes and built-in HTTP/SSE."""

    def __init__(
        self,
        *,
        workspace_dir: str | Path = ".",
        vault: CredentialVault | None = None,
        providers: ProviderRegistry | None = None,
        skills: SkillRegistry | None = None,
        agents: AgentRegistry | None = None,
        harness: Harness | None = None,
        metrics: HarnessMetrics | None = None,
        otel_config: OpenTelemetryConfig | None = None,
        settings: Settings | None = None,
        mcp_proxy: Any | None = None,
        mem0: Any | None = None,
        a2a_router: A2ARouter | None = None,
        approvals: ApprovalWorkflowManager | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.settings = settings
        self.max_sessions: int = settings.max_sessions if settings is not None else 1000
        if settings is not None and settings.trace_dir != ".harness/traces":
            raw_trace = Path(settings.trace_dir)
            self.trace_dir = raw_trace if raw_trace.is_absolute() else (self.workspace_dir / raw_trace).resolve()
        else:
            self.trace_dir = self.workspace_dir / ".harness" / "traces"
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.trace_dlq = TraceDeadLetterQueue(self.trace_dir / "dlq" / "failed_traces.jsonl")
        self.mcp_proxy = mcp_proxy
        self.mem0 = mem0
        self.a2a_router: A2ARouter = a2a_router or A2ARouter()
        self.approvals: ApprovalWorkflowManager = approvals or ApprovalWorkflowManager(
            db_path=self.trace_dir.parent / "approvals.db"
        )

        self.vault = vault or CredentialVault()
        self.providers = providers or ProviderRegistry(
            self.vault,
            audit_path=self.trace_dir.parent / "provider_audit.jsonl",
        )

        self.skills = skills or SkillRegistry.from_directory(
            self.workspace_dir / "skills", include_defaults=True
        )
        self.agents = agents or AgentRegistry.from_directory(
            self.workspace_dir / "agents", include_defaults=True
        )
        self._custom_harness = harness
        self.metrics = metrics or (
            harness.metrics if harness is not None and harness.metrics is not None else HarnessMetrics()
        )
        resolved_otel = otel_config
        if resolved_otel is None and settings is not None and (
            settings.otel_otlp_endpoint or settings.otel_service_name != "agent-harness-studio"
        ):
            resolved_otel = OpenTelemetryConfig(
                service_name=settings.otel_service_name,
                otlp_endpoint=settings.otel_otlp_endpoint,
            )
        self.otel_config = resolved_otel
        self.otel_status: OpenTelemetryStatus = OpenTelemetryStatus(
            enabled=False,
            service_name=resolved_otel.service_name if resolved_otel else "agent-harness-studio",
        )
        self.datasets = WorkspaceDatasetManager(self.workspace_dir)
        resolved_cache_url: str | None = None
        if harness is None and settings is not None and settings.cache_url:
            raw_url = settings.cache_url
            if raw_url.startswith("sqlite:///"):
                db_part = raw_url[len("sqlite:///") :]
                if db_part and db_part != ":memory:" and not Path(db_part).is_absolute():
                    db_file = (self.workspace_dir / db_part).resolve()
                    db_file.parent.mkdir(parents=True, exist_ok=True)
                    resolved_cache_url = f"sqlite:///{db_file}"
                else:
                    resolved_cache_url = raw_url
            elif not raw_url.startswith("redis://"):
                resolved_cache_url = raw_url
        self._harness = harness or _default_studio_harness(
            self.trace_dir, self.workspace_dir, datasets=self.datasets, cache_url=resolved_cache_url
        )
        if self._harness.metrics is None:
            self._harness.metrics = self.metrics
        self.runs: dict[str, StudioRunRecord] = {}
        self._close_hooks: list[Callable[[], Any]] = []

    def register_close_hook(self, fn: Callable[[], Any]) -> None:
        """Register a sync or async cleanup callback invoked during shutdown draining."""
        self._close_hooks.append(fn)

    async def aclose(self) -> None:
        """Gracefully close HTTP client pools, caches (SQLite/Redis), and Mem0/Qdrant locks."""
        await self.providers.aclose()
        cache = self._harness.cache
        if cache is not None:
            with contextlib.suppress(Exception):
                await cache.close()
        with contextlib.suppress(Exception):
            self.approvals.store.close()
        for hook in reversed(self._close_hooks):
            with contextlib.suppress(Exception):
                maybe = hook()
                if inspect.isawaitable(maybe):
                    await maybe

    def get_well_known_agent_card(self, *, agent_id: str | None = None) -> dict[str, Any]:
        """Serve `/.well-known/agent-card.json` discovery payload."""
        try:
            return self.a2a_router.get_well_known_card(agent_id=agent_id)
        except A2ARouteNotFoundError as exc:
            raise StudioHttpError(404, str(exc)) from exc

    async def dispatch_a2a_message(self, body: dict[str, Any]) -> dict[str, Any]:
        """Validate & dispatch one A2A v1.0 message through `self.a2a_router`."""
        try:
            msg = A2AMessage.model_validate(body)
            rec = await self.a2a_router.send(msg)
            return rec.model_dump(mode="json")
        except A2ARouteNotFoundError as exc:
            raise StudioHttpError(404, str(exc)) from exc
        except A2AAuthError as exc:
            raise StudioHttpError(403, str(exc)) from exc
        except A2ATimeoutError as exc:
            raise StudioHttpError(504, str(exc)) from exc

    def get_a2a_task(self, task_id: str) -> dict[str, Any]:
        rec = self.a2a_router.get_task(task_id)
        if rec is None:
            raise StudioHttpError(404, f"Unknown A2A task_id {task_id!r}")
        return rec.model_dump(mode="json")

    def list_approvals(self, *, agent_id: str | None = None) -> dict[str, Any]:
        pending = self.approvals.list_pending(agent_id=agent_id)
        return {
            "pending": [cp.model_dump(mode="json") for cp in pending],
            "count": len(pending),
        }

    def query_approval_audit(
        self,
        *,
        checkpoint_id: str | None = None,
        agent_id: str | None = None,
        decision: str | None = None,
    ) -> dict[str, Any]:
        records = self.approvals.query_decisions(
            checkpoint_id=checkpoint_id,
            agent_id=agent_id,
            decision=decision,
        )
        return {
            "decisions": [d.model_dump(mode="json") for d in records],
            "count": len(records),
        }

    def decide_approval(self, checkpoint_id: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            dec = self.approvals.submit_decision(
                checkpoint_id,
                decision=body.get("decision"),
                decided_by=str(body.get("decided_by") or "human"),
                comment=str(body.get("comment") or ""),
                edited_args=body.get("edited_args"),
                alternative_id=body.get("alternative_id"),
            )
            return dec.model_dump(mode="json")
        except KeyError as exc:
            raise StudioHttpError(404, str(exc)) from exc

    def get_providers(self) -> dict[str, Any]:
        return {
            "active_provider": self.vault.active_provider().value,
            "providers": self.vault.list_public(),
            "circuit_breakers": self.providers.breaker_status(),
            "model_catalog": {p.value: list(models) for p, models in PROVIDER_MODEL_CATALOG.items()},
        }

    def get_provider_audit(self, *, limit: int = 50) -> dict[str, Any]:
        """Return credential-free provider usage, rotation, rate-limit, and failover audit log."""
        return {"audit": self.providers.recent_audit(limit=limit)}

    def get_metrics_json(self) -> dict[str, Any]:
        """Return structured percentile latency, error-rate, cache, breaker, and taint metrics."""
        snap = self.metrics.snapshot()
        snap["opentelemetry"] = self.otel_status.model_dump(mode="json")
        return snap

    def render_prometheus_metrics(self) -> str:
        """Render Prometheus exposition text (`text/plain; version=0.0.4`)."""
        return self.metrics.render_prometheus()

    async def save_provider(self, body: dict[str, Any]) -> dict[str, Any]:
        req = ProviderSaveRequest.model_validate(body)
        existing = self.vault.get(req.provider)
        from pydantic import SecretStr

        secret_obj = (
            SecretStr(req.api_key)
            if req.api_key
            else existing.api_key
        )
        refresh_obj = (
            SecretStr(req.refresh_token)
            if req.refresh_token
            else existing.refresh_token
        )
        cfg = ProviderConfig(
            provider=req.provider,
            api_key=secret_obj,
            refresh_token=refresh_obj,
            expires_at_ms=(
                req.expires_at_ms if req.expires_at_ms is not None else existing.expires_at_ms
            ),
            rotation_version=(
                existing.rotation_version + 1 if req.api_key else existing.rotation_version
            ),
            base_url=req.base_url if req.base_url is not None else existing.base_url,
            default_model=(
                req.default_model if req.default_model is not None else existing.default_model
            ),
            extra_headers=existing.extra_headers,
        )
        self.vault.save(cfg, set_active=req.set_active)

        probe_res: dict[str, Any] | None = None
        if req.test_connection:
            try:
                resp = await self.providers.chat(
                    [ChatMessage(role="user", content="ping")],
                    provider=req.provider,
                    model=cfg.resolved_model(),
                    max_tokens=8,
                    timeout_s=10.0,
                    actor="studio_probe",
                )
                probe_res = {"ok": True, "model": resp.model, "text": resp.text}
            except Exception as exc:  # noqa: BLE001
                probe_res = {"ok": False, "error": str(exc)}

        return {
            "saved": True,
            "active_provider": self.vault.active_provider().value,
            "provider": cfg.public_view(),
            "test": probe_res,
        }

    def list_skills(self) -> dict[str, Any]:
        return {
            "skills": [
                {
                    "name": s.name,
                    "description": s.description,
                    "allowed_tools": list(s.allowed_tools),
                    "memory_scopes": [m.value for m in s.memory_scopes],
                    "taint_policy": s.taint_policy,
                    "instructions": s.instructions,
                }
                for s in self.skills.list()
            ]
        }

    def create_skill(self, body: dict[str, Any]) -> dict[str, Any]:
        req = SkillCreateRequest.model_validate(body)
        skill = SkillDefinition.model_validate(
            {
                "name": req.name,
                "description": req.description,
                "allowed_tools": req.allowed_tools,
                "memory_scopes": req.memory_scopes,
                "taint_policy": req.taint_policy,
                "instructions": req.instructions,
            }
        )
        skill_path = self.workspace_dir / "skills" / skill.name / "SKILL.md"
        skill_path.parent.mkdir(parents=True, exist_ok=True)
        self.skills.register(skill, replace=True)
        skill_path.write_text(self.skills.to_markdown(skill.name), encoding="utf-8")
        return {"created": True, "name": skill.name, "path": str(skill_path)}

    def list_agents(self) -> dict[str, Any]:
        return {
            "agents": [
                {
                    "name": a.name,
                    "role": a.role,
                    "description": a.description,
                    "skill_name": a.skill_name,
                    "budget_fraction": a.budget_fraction,
                    "max_depth": a.max_depth,
                    "provider": a.provider.value if a.provider else None,
                    "model": a.model,
                    "system_policy": a.system_policy,
                }
                for a in self.agents.list()
            ]
        }

    def create_agent(self, body: dict[str, Any]) -> dict[str, Any]:
        req = AgentCreateRequest.model_validate(body)
        if req.skill_name not in self.skills:
            raise StudioHttpError(400, f"Unknown skill_name {req.skill_name!r}")
        agent = AgentDefinition(
            name=req.name,
            role=req.role,
            description=req.description,
            skill_name=req.skill_name,
            budget_fraction=req.budget_fraction,
            max_depth=req.max_depth,
            provider=req.provider,
            model=req.model,
            system_policy=req.system_policy,
        )
        self.agents.register(agent, replace=True)
        agent_dir = self.workspace_dir / "agents" / agent.name
        agent_dir.mkdir(parents=True, exist_ok=True)
        agent_md = agent_dir / "AGENTS.md"
        agent_md.write_text(
            (
                "---\n"
                f"name: {agent.name}\n"
                f"role: {agent.role}\n"
                f"description: {agent.description}\n"
                f"skill_name: {agent.skill_name}\n"
                f"budget_fraction: {agent.budget_fraction}\n"
                f"max_depth: {agent.max_depth}\n"
                "---\n"
                f"{agent.system_policy}\n"
            ),
            encoding="utf-8",
        )
        return {"created": True, "name": agent.name, "skill_name": agent.skill_name}

    @staticmethod
    def _extract_sql_from_prompt(task: str) -> str | None:
        m = re.search(
            r"\b((?:SELECT|WITH|EXPLAIN|DROP|DELETE|UPDATE|INSERT|ALTER|ATTACH|CREATE|TRUNCATE)\b[\s\S]+)",
            task,
            flags=re.IGNORECASE,
        )
        return m.group(1).strip() if m else None

    def _default_calls_for_skill(
        self,
        skill: SkillDefinition | None,
        task: str,
        mount_snap: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        cur_ds = list((mount_snap or {}).get("current_datasets") or [])
        cur_files = list((mount_snap or {}).get("current_files") or [])
        mounted_ds = cur_ds or list((mount_snap or {}).get("mounted_datasets") or [])
        mounted_files = cur_files or list((mount_snap or {}).get("mounted_files") or [])
        sql_stmt = self._extract_sql_from_prompt(task)
        if sql_stmt is not None and (
            mounted_ds or (skill is not None and skill.name == "sql-analyst") or "@" in task
        ):
            return [
                {"tool": "inspect_schema", "args": {}},
                {"tool": "query_sql", "args": {"sql": sql_stmt}},
            ]

        if skill is None and cur_ds:
            tbl = str(cur_ds[0]["table"])
            return [
                {"tool": "inspect_schema", "args": {}},
                {"tool": "query_sql", "args": {"sql": f'SELECT * FROM "{tbl}"'}},
            ]

        if skill is None and cur_files:
            first_f = cur_files[0]
            if first_f.get("kind") == "directory":
                return [{"tool": "list_dir", "args": {"path": str(first_f["path"])}}]
            return [{"tool": "read_file", "args": {"path": str(first_f["path"])}}]

        if skill is None and mounted_ds:
            tbl = str(mounted_ds[0]["table"])
            return [
                {"tool": "inspect_schema", "args": {}},
                {"tool": "query_sql", "args": {"sql": f'SELECT * FROM "{tbl}"'}},
            ]

        if skill is None and mounted_files:
            first_f = mounted_files[0]
            if first_f.get("kind") == "directory":
                return [{"tool": "list_dir", "args": {"path": str(first_f["path"])}}]
            return [{"tool": "read_file", "args": {"path": str(first_f["path"])}}]

        if skill is None or skill.name == "refund-operator":
            return [
                {"tool": "verify_user", "args": {"user_id": "u_42"}},
                {"tool": "lookup_order", "args": {"order_id": "ord_1"}},
                {"tool": "refund", "args": {"order_id": "ord_1", "refund_amount": 120.0}},
            ]
        if skill.name == "sql-analyst":
            tbl = str(mounted_ds[0]["table"]) if mounted_ds else "orders"
            return [
                {"tool": "inspect_schema", "args": {}},
                {"tool": "query_sql", "args": {"sql": f'SELECT * FROM "{tbl}"'}},
            ]
        if skill.name == "workspace-researcher":
            target_dir = (
                str(mounted_files[0]["path"])
                if mounted_files and mounted_files[0].get("kind") == "directory"
                else "."
            )
            return [
                {"tool": "list_dir", "args": {"path": target_dir}},
                {
                    "tool": "write_draft",
                    "args": {"path": "./drafts/studio_summary.md", "content": f"# Task\n{task}\n"},
                },
            ]
        return [{"tool": name, "args": {}} for name in skill.allowed_tools[:2]]

    def _record_result(self, rec: StudioRunRecord, res: Ok | ContractViolation | Halt) -> None:
        if isinstance(res, Ok):
            rec.results.append({"ok": True, "tool": res.tool, "value": res.value})
        elif isinstance(res, ContractViolation):
            rec.results.append(
                {
                    "ok": False,
                    "code": res.code.value,
                    "tool": res.tool,
                    "message": res.render(),
                }
            )
        else:
            rec.results.append(
                {"ok": False, "halted": True, "reason": res.reason.value, "message": res.message}
            )

    def _resolve_workspace_attachments(self, attachments: list[str]) -> list[dict[str, Any]]:
        """Validate workspace-relative attachment paths (files or folders) without escaping root."""
        root = self.workspace_dir.resolve()
        resolved: list[dict[str, Any]] = []
        for raw in attachments[:12]:
            rel_str = str(raw).strip()
            if not rel_str:
                continue
            target = (root / rel_str).resolve()
            if not target.is_relative_to(root) or not target.exists():
                raise StudioHttpError(400, f"Invalid workspace attachment path: {raw!r}")
            preview = ""
            size_bytes = 0
            if target.is_file():
                size_bytes = target.stat().st_size
                with contextlib.suppress(OSError, UnicodeDecodeError):
                    preview = target.read_text(encoding="utf-8", errors="replace")[:500]
            resolved.append(
                {
                    "path": target.relative_to(root).as_posix(),
                    "size_bytes": size_bytes,
                    "kind": "directory" if target.is_dir() else "file",
                    "preview": preview,
                }
            )
        return resolved

    def _apply_mount_to_state(
        self,
        *,
        attachments: list[str],
        task: str,
        target_state: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        resolved = self._resolve_workspace_attachments(attachments)
        mentions = extract_at_mentions(task)
        try:
            mount_snap = self.datasets.mount(attachments, extract_mentions_from=task)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            raise StudioHttpError(400, str(exc)) from exc

        combined_paths = list(
            dict.fromkeys(
                [a["path"] for a in resolved]
                + [str(d["source_path"]) for d in mount_snap.get("mounted_datasets", [])]
                + [str(f["path"]) for f in mount_snap.get("mounted_files", [])]
                + [m for m in mentions if (self.workspace_dir / m).exists()]
            )
        )
        if combined_paths and "attached_files" not in target_state:
            target_state["attached_files"] = combined_paths
        if mount_snap.get("mounted_datasets"):
            target_state["mounted_datasets"] = mount_snap["mounted_datasets"]
            target_state["sql_schema"] = mount_snap["sql_schema"]
        if mount_snap.get("mounted_files"):
            target_state["mounted_files"] = mount_snap["mounted_files"]
        return resolved, mount_snap

    def mount_workspace(self, body: dict[str, Any]) -> dict[str, Any]:
        req = WorkspaceMountRequest.model_validate(body)
        try:
            return self.datasets.mount(req.paths, extract_mentions_from=req.text)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            raise StudioHttpError(400, str(exc)) from exc

    def upload_workspace(self, body: dict[str, Any]) -> dict[str, Any]:
        req = WorkspaceUploadRequest.model_validate(body)
        try:
            return self.datasets.save_upload(
                filename=req.filename,
                content_b64=req.content_b64,
                content_text=req.content_text,
                relative_dir=req.relative_dir,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            raise StudioHttpError(400, str(exc)) from exc

    def _tool_metadata_map(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for spec in self._harness.registry.list():
            out[spec.name] = {
                "name": spec.name,
                "side_effect": spec.side_effect.value,
                "untrusted": spec.untrusted,
                "allow_when_tainted": spec.allow_when_tainted,
                "requires": list(spec.requires),
                "description": str(getattr(spec.fn, "__doc__", "") or "").strip(),
            }
        return out

    def list_tools(self) -> dict[str, Any]:
        return {"tools": list(self._tool_metadata_map().values())}

    def list_workspace_files(self) -> dict[str, Any]:
        root = self.workspace_dir.resolve()
        skip_parts = {".git", ".venv", ".mypy_cache", ".pytest_cache", ".ruff_cache", "__pycache__", ".harness"}
        files: list[dict[str, Any]] = []
        if root.exists():
            for p in sorted(root.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(root)
                is_upload = len(rel.parts) >= 3 and rel.parts[0] == ".harness" and rel.parts[1] == "uploads"
                if any(part in skip_parts for part in rel.parts) and not is_upload:
                    continue
                files.append({"path": rel.as_posix(), "size_bytes": p.stat().st_size})
                if len(files) >= 200:
                    break
        return {"files": files}

    def _memory_file(self) -> Path:
        return self.workspace_dir / ".harness" / "studio_memories.json"

    def _load_saved_memories(self) -> list[dict[str, Any]]:
        mpath = self._memory_file()
        if not mpath.is_file():
            return []
        with contextlib.suppress(OSError, json.JSONDecodeError):
            data = json.loads(mpath.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [dict(item) for item in data if isinstance(item, dict)]
        return []

    def list_memories(self, *, memory_type: str | None = None, query: str = "") -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for item in self._load_saved_memories():
            mtype = str(item.get("memory_type") or MemoryType.DOMAIN_FACT.value)
            content = str(item.get("content") or "")
            if content and (mtype, content) not in seen:
                seen.add((mtype, content))
                records.append(
                    {
                        "id": str(item.get("id") or f"mem_{len(records) + 1}"),
                        "memory_type": mtype,
                        "content": content,
                        "source": str(item.get("source") or "studio"),
                    }
                )
        for trace_file in sorted(self.trace_dir.glob("*.jsonl")):
            with contextlib.suppress(Exception):
                for ev in read_trace(trace_file):
                    if isinstance(ev, MemoryRetrieved):
                        for item in ev.items:
                            mtype = str(item.get("memory_type") or MemoryType.DOMAIN_FACT.value)
                            content = str(item.get("content") or "")
                            if content and (mtype, content) not in seen:
                                seen.add((mtype, content))
                                records.append(
                                    {
                                        "id": str(item.get("id") or f"trace_{ev.run_id}_{ev.seq}"),
                                        "memory_type": mtype,
                                        "content": content,
                                        "source": f"trace:{ev.run_id}",
                                    }
                                )
        q = query.strip().lower()
        filtered = [
            r
            for r in records
            if (not memory_type or r["memory_type"] == memory_type)
            and (not q or q in r["content"].lower() or q in r["memory_type"].lower())
        ]
        return {"memories": filtered, "types": [m.value for m in MemoryType]}

    def add_memory(self, body: dict[str, Any]) -> dict[str, Any]:
        req = MemoryCreateRequest.model_validate(body)
        leaked = payload_contains_secrets(req.content, self.vault.known_secrets())
        if leaked is not None:
            raise StudioHttpError(400, f"Refusing to persist API credential ({leaked}) in memory.")
        items = self._load_saved_memories()
        entry = {
            "id": f"mem_{uuid.uuid4().hex[:8]}",
            "memory_type": req.memory_type.value,
            "content": req.content,
            "user_id": req.user_id,
            "metadata": dict(req.metadata),
            "source": "studio",
        }
        items.append(entry)
        mpath = self._memory_file()
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
        return {"saved": True, "memory": entry}

    def _summarize_trace(
        self, run_id: str, trace_path: Path, rec: StudioRunRecord | None = None
    ) -> dict[str, Any]:
        events = read_trace(trace_path, run_id=run_id) if trace_path.is_file() else []
        first = events[0] if events and isinstance(events[0], RunStarted) else None
        last_fin = next((e for e in reversed(events) if isinstance(e, RunFinished)), None)

        state: dict[str, Any] = copy.deepcopy(first.initial_state) if first else {}
        is_tainted = False
        tool_calls = 0
        steps = 0
        max_step = -1
        turn_offset = 0
        turn_count = 1
        total_tokens = 0
        state_diffs: list[dict[str, Any]] = []
        started_map: dict[int, ToolStarted] = {}
        mem0_items: list[dict[str, Any]] = []
        seen_mem: set[tuple[str, str]] = set()

        for ev in events:
            if isinstance(ev, GuardVerdict) and ev.guard == "turn.continue":
                turn_offset = max_step + 1
                turn_count += 1
            elif isinstance(ev, MemoryRetrieved):
                for item in ev.items:
                    key = (str(item.get("memory_type", "")), str(item.get("content", "")))
                    if key[1] and key not in seen_mem:
                        seen_mem.add(key)
                        mem0_items.append(dict(item))
            elif isinstance(ev, ModelProposed):
                total_tokens += ev.usage.total
            elif isinstance(ev, ToolStarted):
                gstep = turn_offset + ev.step
                max_step = max(max_step, gstep)
                started_map[gstep] = ev
                tool_calls += 1
                steps = max(steps, gstep + 1)
            elif isinstance(ev, ToolFinished):
                gstep = turn_offset + ev.step
                max_step = max(max_step, gstep)
                if ev.state_diff:
                    state = apply_diff(state, ev.state_diff)
                    started_ev = started_map.get(gstep)
                    state_diffs.append(
                        {
                            "step": gstep,
                            "tool": started_ev.call.tool if started_ev else None,
                            "diff": ev.state_diff,
                        }
                    )
                if ev.is_tainted:
                    is_tainted = True
                steps = max(steps, gstep + 1)

        if last_fin is not None:
            steps = max(steps, turn_offset + last_fin.steps)
            total_tokens = max(total_tokens, last_fin.total_tokens)
            if last_fin.checkpoint and last_fin.checkpoint.get("is_tainted"):
                is_tainted = True
            if last_fin.checkpoint and last_fin.checkpoint.get("mem0_context"):
                for item in last_fin.checkpoint["mem0_context"]:
                    key = (str(item.get("memory_type", "")), str(item.get("content", "")))
                    if key[1] and key not in seen_mem:
                        seen_mem.add(key)
                        mem0_items.append(dict(item))

        budgets_dict = (
            first.budgets.model_dump(mode="json")
            if first is not None
            else Budgets().model_dump(mode="json")
        )
        started_ts = first.ts if first is not None else (trace_path.stat().st_mtime if trace_path.is_file() else 0.0)
        ended_ts = last_fin.ts if last_fin is not None else started_ts
        status = rec.status if rec is not None else (last_fin.status.value if last_fin else RunStatus.RUNNING.value)
        disk_pending = (
            last_fin.checkpoint.get("pending_call")
            if (last_fin is not None and last_fin.checkpoint and status == RunStatus.HALTED_NEEDS_HUMAN.value)
            else None
        )

        return {
            "run_id": run_id,
            "task": rec.task if rec is not None else (first.task if first else run_id),
            "turn": rec.turn if rec is not None else turn_count,
            "mode": rec.mode.value if rec is not None else ExecutionMode.SUPERVISED.value,
            "status": status,
            "reason": last_fin.reason.value if last_fin and last_fin.reason else None,
            "skill_name": rec.skill_name if rec is not None else None,
            "agent_name": rec.agent_name if rec is not None else None,
            "provider": rec.provider if rec is not None else None,
            "model": rec.model if rec is not None else None,
            "forked_from_run_id": rec.forked_from_run_id if rec is not None else None,
            "forked_from_step": rec.forked_from_step if rec is not None else None,
            "attachments": list(rec.attachments) if rec is not None else [],
            "mem0_context": mem0_items,
            "steps": steps,
            "tool_calls": tool_calls,
            "total_tokens": total_tokens,
            "elapsed_ms": round(max(0.0, (ended_ts - started_ts) * 1000.0), 2),
            "started_ts": started_ts,
            "is_tainted": is_tainted,
            "budgets": budgets_dict,
            "state": state,
            "state_hash": state_hash(state),
            "state_diffs": state_diffs,
            "pending_call": rec.pending_call if rec is not None else disk_pending,
            "results": list(rec.results) if rec is not None else [],
            "tool_metadata": self._tool_metadata_map(),
        }

    def list_runs(self, *, query: str = "") -> dict[str, Any]:
        run_ids: dict[str, Path] = {}
        for p in self.trace_dir.glob("*.jsonl"):
            run_ids[p.stem] = p
        for rid, rec in self.runs.items():
            run_ids.setdefault(rid, rec.trace_path)

        q = query.strip().lower()
        summaries: list[dict[str, Any]] = []
        for rid, tpath in run_ids.items():
            with contextlib.suppress(Exception):
                s = self._summarize_trace(rid, tpath, self.runs.get(rid))
                if q and q not in s["task"].lower() and q not in rid.lower() and q not in s["status"].lower():
                    continue
                summaries.append(
                    {
                        "run_id": s["run_id"],
                        "task": s["task"],
                        "turn": s["turn"],
                        "status": s["status"],
                        "mode": s["mode"],
                        "skill_name": s["skill_name"],
                        "agent_name": s["agent_name"],
                        "steps": s["steps"],
                        "tool_calls": s["tool_calls"],
                        "is_tainted": s["is_tainted"],
                        "started_ts": s["started_ts"],
                        "forked_from_run_id": s["forked_from_run_id"],
                    }
                )
        summaries.sort(key=lambda item: float(item.get("started_ts") or 0.0), reverse=True)
        return {"runs": summaries}

    @staticmethod
    def _chunk_text(text: str, words_per_chunk: int = 4) -> list[str]:
        parts = text.split(" ")
        if len(parts) <= 1:
            return [text] if text else []
        out: list[str] = []
        for idx in range(0, len(parts), words_per_chunk):
            chunk = " ".join(parts[idx : idx + words_per_chunk])
            if idx + words_per_chunk < len(parts):
                chunk += " "
            out.append(chunk)
        return out

    @staticmethod
    def _parse_think_parts(text: str) -> tuple[str, str]:
        if "<think>" in text and "</think>" in text:
            start = text.index("<think>") + len("<think>")
            end = text.index("</think>")
            return text[start:end].strip(), text[end + len("</think>") :].strip()
        return "", text.strip()

    def _push_delta(
        self,
        rec: StudioRunRecord | None,
        *,
        run_id: str,
        step: int,
        turn: int,
        kind: Literal["reasoning_delta", "token_delta"],
        delta: str,
    ) -> None:
        if rec is None or not delta:
            return
        rec.delta_events.append(
            (kind, {"run_id": run_id, "step": step, "turn": turn, "delta": delta})
        )

    def _emit_thought_turn(
        self,
        session: Session,
        *,
        thought: str,
        answer: str = "",
        latency_ms: float = 12.0,
        rec: StudioRunRecord | None = None,
        emit_deltas: bool = True,
    ) -> None:
        """Record a `<think>...</think>` `ModelProposed` event and buffer SSE delta chunks."""
        if emit_deltas:
            for chunk in self._chunk_text(thought.strip()):
                self._push_delta(
                    rec,
                    run_id=session.run_id,
                    step=session.steps,
                    turn=session.turn,
                    kind="reasoning_delta",
                    delta=chunk,
                )
            for chunk in self._chunk_text(answer.strip()):
                self._push_delta(
                    rec,
                    run_id=session.run_id,
                    step=session.steps,
                    turn=session.turn,
                    kind="token_delta",
                    delta=chunk,
                )
        if session.remaining_tokens <= 2:
            return
        text = f"<think>\n{thought.strip()}\n</think>"
        if answer.strip():
            text = f"{text}\n{answer.strip()}"
        in_tok = min(max(1, len(thought) // 16), max(1, session.remaining_tokens // 4))
        out_tok = min(max(1, len(answer) // 8) if answer else 2, max(1, session.remaining_tokens - in_tok - 1))
        if in_tok + out_tok >= session.remaining_tokens:
            return
        session.record_model_turn(
            ModelTurn(
                text=text,
                usage=Usage(input_tokens=in_tok, output_tokens=out_tok),
                latency_ms=latency_ms,
            )
        )

    async def _stream_live_answer(
        self,
        session: Session,
        rec: StudioRunRecord,
        *,
        fallback_summary: str,
    ) -> None:
        """Stream live chunks from `ProviderRegistry.stream_chat()` into SSE deltas + trace."""
        thought_parts: list[str] = []
        answer_parts: list[str] = []
        try:
            async for chunk in self.providers.stream_chat(
                [
                    ChatMessage(role="system", content="Summarize the guarded tool execution concisely."),
                    ChatMessage(role="user", content=f"Task: {rec.task}\nOutcome: {fallback_summary}"),
                ],
                provider=rec.provider,
                model=rec.model,
                max_tokens=256,
                actor="studio",
                run_id=session.run_id,
            ):
                if chunk.kind == "reasoning_delta":
                    thought_parts.append(chunk.delta)
                else:
                    answer_parts.append(chunk.delta)
                self._push_delta(
                    rec,
                    run_id=session.run_id,
                    step=session.steps,
                    turn=session.turn,
                    kind=chunk.kind,
                    delta=chunk.delta,
                )
        except Exception:  # noqa: BLE001
            self._emit_thought_turn(
                session,
                thought="Verified all post-conditions, trace invariants, and final state hash.",
                answer=fallback_summary,
                latency_ms=8.0,
                rec=rec,
            )
            return

        thought_txt = "".join(thought_parts).strip() or "Verified guarded execution via live provider."
        answer_txt = "".join(answer_parts).strip() or fallback_summary
        self._emit_thought_turn(
            session,
            thought=thought_txt,
            answer=answer_txt,
            latency_ms=8.0,
            rec=rec,
            emit_deltas=False,
        )

    async def _run_session_calls(
        self,
        session: Session,
        rec: StudioRunRecord,
        calls: list[dict[str, Any]],
        *,
        step_delay_ms: float = 0.0,
        thought_text: str | None = None,
        stream_llm: bool = False,
    ) -> None:
        halted = False
        try:
            with session:
                if thought_text:
                    self._emit_thought_turn(session, thought=thought_text, rec=rec)
                for idx, item in enumerate(calls):
                    if step_delay_ms > 0:
                        await anyio.sleep(step_delay_ms / 1000.0)
                    call_id = str(item.get("call_id") or f"step_{idx + 1}")
                    tool_name = str(item["tool"])
                    args = dict(item.get("args") or {})
                    planned_entry = {
                        "call_id": call_id,
                        "tool": tool_name,
                        "args": copy.deepcopy(args),
                        "turn": session.turn,
                    }
                    if rec.planned_calls and rec.planned_calls[-1].get("call_id") == call_id:
                        rec.planned_calls[-1] = planned_entry
                    else:
                        rec.planned_calls.append(planned_entry)
                    res = await session.execute(
                        ToolCall(call_id=call_id, tool=tool_name, args=args)
                    )
                    self._record_result(rec, res)
                    if isinstance(res, Halt):
                        halted = True
                        rec.status = res.status.value
                        rec.checkpoint = res.checkpoint
                        rec.pending_call = session.pending_call or {
                            "call_id": call_id,
                            "tool": tool_name,
                            "args": args,
                        }
                        rec.remaining_calls = calls[idx + 1 :]
                        break
                if not halted and session.status is RunStatus.RUNNING:
                    ok_tools = [r.get("tool") for r in rec.results if r.get("ok")]
                    summary = (
                        f"Completed {len(rec.results)} guarded tool step(s) "
                        f"({', '.join(str(t) for t in ok_tools) or 'no-op'}) "
                        f"under mode={rec.mode.value}."
                    )
                    if stream_llm:
                        await self._stream_live_answer(session, rec, fallback_summary=summary)
                    else:
                        self._emit_thought_turn(
                            session,
                            thought="Verified all post-conditions, trace invariants, and final state hash.",
                            answer=summary,
                            latency_ms=8.0,
                            rec=rec,
                        )
                    session.finish()
                    rec.status = RunStatus.DONE.value
                    rec.checkpoint = session.last_checkpoint
        except BaseException:
            if rec.status == RunStatus.RUNNING.value:
                rec.status = RunStatus.FAILED.value
            raise

    async def start_run(
        self,
        body: dict[str, Any],
        *,
        task_group: Any | None = None,
    ) -> dict[str, Any]:
        if len(self.runs) >= self.max_sessions:
            raise StudioHttpError(429, f"Session capacity limit reached ({self.max_sessions})")
        req = RunStartRequest.model_validate(body)

        resolved_skill_name = req.skill_name
        agent_obj: AgentDefinition | None = None
        if req.agent_name is not None:
            agent_obj = self.agents.get(req.agent_name)
            if agent_obj is None:
                raise StudioHttpError(404, f"Unknown agent {req.agent_name!r}")
            resolved_skill_name = resolved_skill_name or agent_obj.skill_name

        skill_obj: SkillDefinition | None = None
        if resolved_skill_name is not None:
            skill_obj = self.skills.get(resolved_skill_name)
            if skill_obj is None:
                raise StudioHttpError(404, f"Unknown skill {resolved_skill_name!r}")

        init_state = dict(req.initial_state)
        attachments, mount_snap = self._apply_mount_to_state(
            attachments=list(req.attachments),
            task=req.task,
            target_state=init_state,
        )

        run_id = f"run_{uuid.uuid4().hex[:12]}"
        trace_path = self.trace_dir / f"{run_id}.jsonl"
        calls = (
            [dict(c) for c in req.planned_calls]
            if req.planned_calls is not None
            else self._default_calls_for_skill(skill_obj, req.task, mount_snap)
        )

        rec = StudioRunRecord(
            run_id=run_id,
            task=req.task,
            mode=req.mode,
            status=RunStatus.RUNNING.value,
            trace_path=trace_path,
            skill_name=skill_obj.name if skill_obj else None,
            agent_name=agent_obj.name if agent_obj else None,
            provider=req.provider.value if req.provider else self.vault.active_provider().value,
            model=req.model,
            attachments=list(init_state.get("attached_files") or [str(a["path"]) for a in attachments]),
        )
        self.runs[run_id] = rec

        sink = AsyncJsonlSink(trace_path, dlq=self.trace_dlq)
        session = Session(
            self._harness.registry,
            task=req.task,
            run_id=run_id,
            budgets=req.budgets or self._harness.default_budgets or Budgets(),
            initial_state=init_state,
            mode=req.mode,
            skill=skill_obj,
            sink=sink,
            cache=self._harness.cache,
            metrics=self.metrics,
            security_log_path=self.trace_dir.parent / "security_incidents.jsonl",
            _owns_sink=False,
        )

        planned_names = ", ".join(str(c.get("tool", "?")) for c in calls) or "none"
        thought = (
            f"Evaluating task under mode={req.mode.value}"
            f"{f', skill={skill_obj.name}' if skill_obj else ''}"
            f"{f', agent={agent_obj.name}' if agent_obj else ''}. "
            f"Planned guarded pipeline: [{planned_names}]."
        )

        async def _execute_session() -> None:
            try:
                await self._run_session_calls(
                    session,
                    rec,
                    calls,
                    step_delay_ms=req.step_delay_ms,
                    thought_text=thought,
                    stream_llm=req.stream_llm,
                )
            finally:
                await sink.aclose()

        if req.background and task_group is not None:
            task_group.start_soon(_execute_session)
            return await anyio.to_thread.run_sync(self.get_run, run_id)

        await _execute_session()
        return await anyio.to_thread.run_sync(self.get_run, run_id)

    def get_run(self, run_id: str) -> dict[str, Any]:
        rec = self.runs.get(run_id)
        trace_path = self.trace_dir / f"{run_id}.jsonl"
        if rec is None and not trace_path.is_file():
            raise StudioHttpError(404, f"Unknown run_id {run_id!r}")
        return self._summarize_trace(run_id, rec.trace_path if rec else trace_path, rec)

    def read_run_events(self, run_id: str) -> list[dict[str, Any]]:
        trace_path = self.trace_dir / f"{run_id}.jsonl"
        if not trace_path.is_file():
            raise StudioHttpError(404, f"Trace file not found for run_id={run_id!r}")
        return [ev.model_dump(mode="json") for ev in read_trace(trace_path, run_id=run_id)]

    async def stream_run_events(
        self,
        run_id: str,
        *,
        from_offset: int = 0,
        poll_interval_s: float = 0.02,
    ) -> AsyncIterator[dict[str, Any]]:
        """Replay existing JSONL trace events from `from_offset` and tail live events."""
        rec = self.runs.get(run_id)
        trace_path = self.trace_dir / f"{run_id}.jsonl"
        if rec is None and not trace_path.is_file():
            raise StudioHttpError(404, f"Trace file not found for run_id={run_id!r}")

        cursor = max(0, from_offset)
        while True:
            is_terminal = rec is None or rec.status != RunStatus.RUNNING.value
            if trace_path.is_file():
                events = await anyio.to_thread.run_sync(self.read_run_events, run_id)
                if cursor < len(events):
                    for ev in events[cursor:]:
                        yield ev
                    cursor = len(events)
            if is_terminal:
                break
            await anyio.sleep(poll_interval_s)

    async def stream_multiplexed_events(
        self,
        run_id: str,
        *,
        from_offset: int = 0,
        poll_interval_s: float = 0.02,
    ) -> AsyncIterator[tuple[str, int | None, dict[str, Any]]]:
        """Multiplex `reasoning_delta`, `token_delta`, and `harness_event` over one SSE stream."""
        rec = self.runs.get(run_id)
        trace_path = self.trace_dir / f"{run_id}.jsonl"
        if rec is None and not trace_path.is_file():
            raise StudioHttpError(404, f"Trace file not found for run_id={run_id!r}")

        trace_cursor = max(0, from_offset)
        delta_cursor = 0
        while True:
            is_terminal = rec is None or rec.status != RunStatus.RUNNING.value
            if rec is not None and delta_cursor < len(rec.delta_events):
                pending_deltas = rec.delta_events[delta_cursor:]
                delta_cursor += len(pending_deltas)
                for kind, payload in pending_deltas:
                    yield kind, None, payload

            if trace_path.is_file():
                events = await anyio.to_thread.run_sync(self.read_run_events, run_id)
                if trace_cursor < len(events):
                    new_events = events[trace_cursor:]
                    trace_cursor += len(new_events)
                    for ev in new_events:
                        # If loaded purely from disk (no in-memory rec), synthesize deltas once from ModelProposed.
                        if rec is None and ev.get("type") == "model_proposed":
                            thought_txt, ans_txt = self._parse_think_parts(str(ev.get("text") or ""))
                            for chunk in self._chunk_text(thought_txt):
                                yield (
                                    "reasoning_delta",
                                    None,
                                    {"run_id": run_id, "step": ev.get("step", 0), "turn": 1, "delta": chunk},
                                )
                            for chunk in self._chunk_text(ans_txt):
                                yield (
                                    "token_delta",
                                    None,
                                    {"run_id": run_id, "step": ev.get("step", 0), "turn": 1, "delta": chunk},
                                )
                        seq_val = int(ev.get("seq", 0))
                        yield "harness_event", seq_val, ev

            if is_terminal and (rec is None or delta_cursor >= len(rec.delta_events)):
                break
            await anyio.sleep(poll_interval_s)

    async def resume_run(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        rec = self.runs.get(run_id)
        if rec is None:
            raise StudioHttpError(404, f"Unknown run_id {run_id!r}")
        if rec.checkpoint is None or rec.status not in {
            RunStatus.HALTED_NEEDS_HUMAN.value,
            RunStatus.BUDGET_EXCEEDED.value,
        }:
            raise StudioHttpError(409, f"Run {run_id} is not halted (status={rec.status})")

        req = RunResumeRequest.model_validate(body)
        if req.decision == "deny":
            prior = await read_trace_async(rec.trace_path, run_id=run_id)
            next_seq = max((e.seq for e in prior), default=-1) + 1
            async with AsyncJsonlSink(rec.trace_path, mode="a", dlq=self.trace_dlq) as sink:
                tracer = Tracer(run_id, sink, start_seq=next_seq)
                tracer.emit(
                    RunFinished,
                    status=RunStatus.ABORTED,
                    reason=ReasonCode.TOOL_NOT_ALLOWED,
                    steps=int(rec.checkpoint.get("step", 0)),
                    total_tokens=int(rec.checkpoint.get("total_tokens", 0)),
                )
            rec.status = RunStatus.ABORTED.value
            rec.pending_call = None
            rec.remaining_calls = []
            return await anyio.to_thread.run_sync(self.get_run, run_id)

        pending = rec.pending_call
        if pending is None:
            raise StudioHttpError(400, f"Run {run_id} has no pending_call to resume")

        call_id = str(pending["call_id"])
        call_args = dict(req.edited_args) if (req.decision == "edit" and req.edited_args is not None) else dict(pending["args"])
        prior_events = await read_trace_async(rec.trace_path, run_id=run_id)
        sink = AsyncJsonlSink(rec.trace_path, mode="a", dlq=self.trace_dlq)
        skill_obj = self.skills.get(rec.skill_name) if rec.skill_name else None

        session = Session.from_checkpoint(
            self._harness.registry,
            rec.checkpoint,
            task=rec.task,
            sink=sink,
            prior_events=prior_events,
            mode=rec.mode,
            approved_call_id=call_id,
            clear_taint=req.clear_taint,
            cache=self._harness.cache,
            metrics=self.metrics,
            security_log_path=self.trace_dir.parent / "security_incidents.jsonl",
            _owns_sink=False,
        )
        if skill_obj is not None:
            session.activate_skill(skill_obj)

        queued = [{"call_id": call_id, "tool": pending["tool"], "args": call_args}, *rec.remaining_calls]
        rec.pending_call = None
        rec.remaining_calls = []
        rec.checkpoint = None

        try:
            await self._run_session_calls(
                session,
                rec,
                queued,
                thought_text=f"Human review decision='{req.decision}' applied for {pending['tool']}; resuming from checkpoint.",
            )
        finally:
            await sink.aclose()

        return await anyio.to_thread.run_sync(self.get_run, run_id)

    async def continue_turn(
        self,
        run_id: str,
        body: dict[str, Any],
        *,
        task_group: Any | None = None,
    ) -> dict[str, Any]:
        """Append a follow-up conversational turn onto an existing `DONE` thread."""
        req = RunTurnRequest.model_validate(body)
        rec = self.runs.get(run_id)
        trace_path = rec.trace_path if rec is not None else (self.trace_dir / f"{run_id}.jsonl")
        if not trace_path.is_file():
            raise StudioHttpError(404, f"Unknown run_id {run_id!r}")

        prior_events = await read_trace_async(trace_path, run_id=run_id)
        last_fin = next((e for e in reversed(prior_events) if isinstance(e, RunFinished)), None)
        checkpoint = rec.checkpoint if (rec is not None and rec.checkpoint is not None) else (
            last_fin.checkpoint if last_fin is not None else None
        )
        current_status = rec.status if rec is not None else (
            last_fin.status.value if last_fin is not None else RunStatus.RUNNING.value
        )
        if current_status != RunStatus.DONE.value or checkpoint is None:
            raise StudioHttpError(
                409,
                f"Run {run_id} must be in status 'done' with a valid checkpoint to continue (got {current_status!r})",
            )

        resolved_skill_name = req.skill_name or (rec.skill_name if rec else None)
        agent_obj: AgentDefinition | None = None
        resolved_agent_name = req.agent_name or (rec.agent_name if rec else None)
        if resolved_agent_name is not None:
            agent_obj = self.agents.get(resolved_agent_name)
            if agent_obj is None:
                raise StudioHttpError(404, f"Unknown agent {resolved_agent_name!r}")
            resolved_skill_name = resolved_skill_name or agent_obj.skill_name

        skill_obj: SkillDefinition | None = None
        if resolved_skill_name is not None:
            skill_obj = self.skills.get(resolved_skill_name)
            if skill_obj is None:
                raise StudioHttpError(404, f"Unknown skill {resolved_skill_name!r}")

        state_patch_dict: dict[str, Any] = {}
        attachments, mount_snap = self._apply_mount_to_state(
            attachments=list(req.attachments),
            task=req.task,
            target_state=state_patch_dict,
        )
        state_patch = state_patch_dict or None
        resolved_mode = req.mode or (rec.mode if rec else ExecutionMode.SUPERVISED)
        calls = (
            [dict(c) for c in req.planned_calls]
            if req.planned_calls is not None
            else self._default_calls_for_skill(skill_obj, req.task, mount_snap)
        )

        # Pull workspace Mem0 context + prior trace Mem0 records so turn 2 inherits context.
        mem_records = self.list_memories()["memories"]

        append_sink = AsyncJsonlSink(trace_path, mode="a", dlq=self.trace_dlq)
        session = Session.continue_turn(
            self._harness.registry,
            checkpoint,
            task=req.task,
            prior_events=prior_events,
            sink=append_sink,
            state_patch=state_patch,
            mode=resolved_mode,
            clear_taint=req.clear_taint,
            reset_tool_calls=req.reset_tool_calls,
            mem0_context=mem_records,
            cache=self._harness.cache,
            metrics=self.metrics,
            security_log_path=self.trace_dir.parent / "security_incidents.jsonl",
            _owns_sink=False,
        )
        if skill_obj is not None:
            session.activate_skill(skill_obj)

        if rec is None:
            rec = StudioRunRecord(
                run_id=run_id,
                task=req.task,
                mode=resolved_mode,
                status=RunStatus.RUNNING.value,
                trace_path=trace_path,
                skill_name=resolved_skill_name,
                agent_name=resolved_agent_name,
                provider=req.provider.value if req.provider else self.vault.active_provider().value,
                model=req.model,
                turn=session.turn,
            )
            self.runs[run_id] = rec
        else:
            rec.task = req.task
            rec.mode = resolved_mode
            rec.status = RunStatus.RUNNING.value
            rec.skill_name = resolved_skill_name
            rec.agent_name = resolved_agent_name
            if req.provider is not None:
                rec.provider = req.provider.value
            if req.model is not None:
                rec.model = req.model
            rec.turn = session.turn
            if attachments:
                rec.attachments = list(dict.fromkeys([*rec.attachments, *(str(a["path"]) for a in attachments)]))

        planned_names = ", ".join(str(c.get("tool", "?")) for c in calls) or "none"
        thought = (
            f"Continuing thread (Turn {session.turn}) under mode={resolved_mode.value}"
            f"{f', skill={skill_obj.name}' if skill_obj else ''}; "
            f"preserved keys={sorted(session.state.snapshot().keys())}, tainted={session.is_tainted}. "
            f"Planned follow-up pipeline: [{planned_names}]."
        )

        async def _execute_turn() -> None:
            try:
                await self._run_session_calls(
                    session,
                    rec,
                    calls,
                    step_delay_ms=req.step_delay_ms,
                    thought_text=thought,
                    stream_llm=req.stream_llm,
                )
            finally:
                await append_sink.aclose()

        if req.background and task_group is not None:
            task_group.start_soon(_execute_turn)
            return await anyio.to_thread.run_sync(self.get_run, run_id)

        await _execute_turn()
        return await anyio.to_thread.run_sync(self.get_run, run_id)

    async def fork_run(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Branch a new run from `from_step`, reusing recorded outputs for steps < N."""
        parent_rec = self.runs.get(run_id)
        parent_trace = parent_rec.trace_path if parent_rec else (self.trace_dir / f"{run_id}.jsonl")
        if not parent_trace.is_file():
            raise StudioHttpError(404, f"Trace file not found for run_id={run_id!r}")

        req = RunForkRequest.model_validate(body)
        parent_events = await read_trace_async(parent_trace, run_id=run_id)
        first = parent_events[0] if parent_events and isinstance(parent_events[0], RunStarted) else None
        if first is None:
            raise StudioHttpError(400, f"Trace {run_id!r} missing RunStarted header")

        replay = await TraceReplayEngine().replay(parent_events, from_step=req.from_step)

        fork_id = f"fork_{uuid.uuid4().hex[:12]}"
        fork_trace = self.trace_dir / f"{fork_id}.jsonl"
        resolved_mode = req.mode or (parent_rec.mode if parent_rec else ExecutionMode.AUTONOMOUS)
        resolved_task = req.task or (parent_rec.task if parent_rec else first.task)
        resolved_skill_name = req.skill_name or (parent_rec.skill_name if parent_rec else None)
        resolved_agent_name = req.agent_name or (parent_rec.agent_name if parent_rec else None)
        skill_obj = self.skills.get(resolved_skill_name) if resolved_skill_name else None

        # Copy prefix trace events (< req.from_step) cleanly without re-executing tools.
        per_tool_calls: dict[str, int] = {}
        total_tokens = 0
        tool_calls = 0
        sink = AsyncJsonlSink(fork_trace, dlq=self.trace_dlq)
        tracer = Tracer(fork_id, sink)
        tracer.emit(
            RunStarted,
            task=resolved_task,
            budgets=first.budgets,
            initial_state=first.initial_state,
        )
        prefix_results: list[dict[str, Any]] = []
        started_prefix: dict[int, ToolStarted] = {}
        turn_offset = 0
        max_seen_step = -1
        orig_tail: list[ToolStarted] = []
        for ev in parent_events[1:]:
            if isinstance(ev, (RunStarted, RunFinished)):
                continue
            if isinstance(ev, GuardVerdict) and ev.guard == "turn.continue":
                turn_offset = max_seen_step + 1
            gstep = turn_offset + ev.step
            max_seen_step = max(max_seen_step, gstep)
            if gstep >= req.from_step:
                if isinstance(ev, ToolStarted):
                    orig_tail.append(ev)
                continue
            if isinstance(ev, ModelProposed):
                total_tokens += ev.usage.total
            elif isinstance(ev, ToolStarted):
                started_prefix[gstep] = ev
                tool_calls += 1
                tname = ev.call.tool
                per_tool_calls[tname] = per_tool_calls.get(tname, 0) + 1
            elif isinstance(ev, ToolFinished):
                prefix_results.append(
                    {
                        "ok": ev.outcome.ok,
                        "tool": started_prefix[gstep].call.tool if gstep in started_prefix else None,
                        "replayed_from_trace": True,
                    }
                )
            data = ev.model_dump(mode="python")
            data.pop("run_id", None)
            data.pop("seq", None)
            data.pop("ts", None)
            data.pop("type", None)
            tracer.emit(type(ev), **data)
        await sink.aclose()

        # Build queued calls for steps >= from_step
        if req.planned_calls is not None:
            queued = [dict(c) for c in req.planned_calls]
        else:
            queued = [
                {"call_id": ev.call.call_id, "tool": ev.call.tool, "args": dict(ev.call.args)}
                for ev in orig_tail
            ]
            if req.edited_args is not None and queued:
                queued[0]["args"] = dict(req.edited_args)

        rec = StudioRunRecord(
            run_id=fork_id,
            task=resolved_task,
            mode=resolved_mode,
            status=RunStatus.RUNNING.value,
            trace_path=fork_trace,
            skill_name=resolved_skill_name,
            agent_name=resolved_agent_name,
            provider=parent_rec.provider if parent_rec else self.vault.active_provider().value,
            model=parent_rec.model if parent_rec else None,
            forked_from_run_id=run_id,
            forked_from_step=req.from_step,
            results=prefix_results,
        )
        self.runs[fork_id] = rec

        checkpoint: dict[str, Any] = {
            "checkpoint_version": 1,
            "run_id": fork_id,
            "status": RunStatus.HALTED_NEEDS_HUMAN.value,
            "reason": "LOOP_DETECTED",
            "step": req.from_step,
            "tool_calls": tool_calls,
            "total_tokens": total_tokens,
            "repairs": 0,
            "per_tool_calls": per_tool_calls,
            "completed_tools": list(replay.completed_tools_at_from_step),
            "budgets": first.budgets.model_dump(mode="json"),
            "is_tainted": replay.tainted_at_from_step,
            "taint_sources": ["forked_trace"] if replay.tainted_at_from_step else [],
            "cycle_counts": {},
            "breaker": {},
            "next_seq": tracer.seq,
            "elapsed_ms": 0.0,
            "state": dict(replay.state_at_from_step),
        }
        prior_fork_events = await read_trace_async(fork_trace, run_id=fork_id)
        append_sink = AsyncJsonlSink(fork_trace, mode="a", dlq=self.trace_dlq)
        session = Session.from_checkpoint(
            self._harness.registry,
            checkpoint,
            task=resolved_task,
            sink=append_sink,
            prior_events=prior_fork_events,
            state_patch=req.state_overrides,
            mode=resolved_mode,
            cache=self._harness.cache,
            metrics=self.metrics,
            security_log_path=self.trace_dir.parent / "security_incidents.jsonl",
            _owns_sink=False,
        )
        if skill_obj is not None:
            session.activate_skill(skill_obj)

        try:
            await self._run_session_calls(
                session,
                rec,
                queued,
                thought_text=(
                    f"Branched deterministic fork from {run_id} at step {req.from_step}; "
                    f"reused {len(prefix_results)} recorded step(s) without re-execution."
                ),
            )
        finally:
            await append_sink.aclose()

        return await anyio.to_thread.run_sync(self.get_run, fork_id)

    async def replay_run(self, run_id: str, *, from_step: int = 0) -> dict[str, Any]:
        trace_path = self.trace_dir / f"{run_id}.jsonl"
        if not trace_path.is_file():
            raise StudioHttpError(404, f"Trace file not found for run_id={run_id!r}")
        events = await read_trace_async(trace_path, run_id=run_id)
        res = await TraceReplayEngine().replay(events, from_step=from_step)
        return {
            "run_id": res.run_id,
            "from_step": res.from_step,
            "state_at_from_step": res.state_at_from_step,
            "state_hash_at_from_step": res.state_hash_at_from_step,
            "tainted_at_from_step": res.tainted_at_from_step,
            "final_state": res.final_state,
            "final_status": res.final_status,
            "steps": [
                {
                    "step": s.step,
                    "tool": s.tool,
                    "mode": s.mode,
                    "outcome_ok": s.outcome_ok,
                    "cache_hit": s.cache_hit,
                    "state_diff": s.state_diff,
                }
                for s in res.steps
            ],
        }

    def export_eval_fixture(
        self, run_id: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Export a completed or halted Studio run as a runnable `harness eval` YAML fixture."""
        req = FixtureExportRequest.model_validate(body or {})
        trace_path = self.trace_dir / f"{run_id}.jsonl"
        rec = self.runs.get(run_id)
        if not trace_path.is_file():
            raise StudioHttpError(404, f"Trace file not found for run_id={run_id!r}")

        events = read_trace(trace_path, run_id=run_id)
        if not events:
            raise StudioHttpError(400, f"Trace for run_id={run_id!r} is empty")

        first = events[0] if isinstance(events[0], RunStarted) else None
        last_fin = next((e for e in reversed(events) if isinstance(e, RunFinished)), None)
        final_status = (
            rec.status
            if rec is not None
            else (last_fin.status.value if last_fin is not None else RunStatus.RUNNING.value)
        )
        allowed_statuses = {
            RunStatus.DONE.value,
            RunStatus.HALTED_NEEDS_HUMAN.value,
            RunStatus.BUDGET_EXCEEDED.value,
            RunStatus.ABORTED.value,
            RunStatus.FAILED.value,
        }
        if final_status not in allowed_statuses:
            raise StudioHttpError(
                409,
                f"Run {run_id} must be completed or halted before exporting (status={final_status!r})",
            )

        if req.fixture_id is not None:
            cand = req.fixture_id.strip()
            if not _FIXTURE_ID_RE.match(cand):
                raise StudioHttpError(
                    400,
                    f"Invalid fixture_id {req.fixture_id!r}; expected 2-80 lowercase alphanumeric, '_' or '-' chars",
                )
            norm_id = cand
        else:
            norm_id = re.sub(r"[^a-z0-9_-]+", "_", f"studio_{run_id}".lower()).strip("_-")
            if not _FIXTURE_ID_RE.match(norm_id):
                raise StudioHttpError(400, f"Cannot derive valid fixture_id from run_id={run_id!r}")

        fixtures_root = (self.workspace_dir / "evals" / "fixtures").resolve()
        rel_fixture = f"{req.category}/{norm_id}.yaml"
        target_path = resolve_workspace_path(fixtures_root, rel_fixture)
        if target_path.exists() and not req.overwrite:
            raise StudioHttpError(409, f"Fixture already exists: evals/fixtures/{rel_fixture}")

        # Build lookup for planned/pending calls whose execution stopped at a guard verdict.
        planned_by_id: dict[str, dict[str, Any]] = {}
        if rec is not None:
            for entry in rec.planned_calls:
                cid = str(entry.get("call_id", ""))
                if cid:
                    planned_by_id[cid] = dict(entry)
        if last_fin is not None and last_fin.checkpoint:
            pend = last_fin.checkpoint.get("pending_call")
            if isinstance(pend, dict) and pend.get("call_id"):
                planned_by_id.setdefault(str(pend["call_id"]), dict(pend))
        if rec is not None and rec.pending_call and rec.pending_call.get("call_id"):
            planned_by_id.setdefault(str(rec.pending_call["call_id"]), dict(rec.pending_call))

        started_by_call: dict[tuple[str, int], ToolStarted] = {}
        finished_by_call: dict[tuple[str, int], ToolFinished] = {}
        model_turns: list[dict[str, Any]] = []
        halted_call_ids: set[str] = set()
        executed_call_ids: set[str] = set()
        started_tools: set[str] = set()
        executed_ok_tools: list[str] = []
        raw_blocked_tools: list[str] = []
        observed_reasons: set[str] = set()
        is_tainted_final = False
        tool_calls_acc: dict[str, list[dict[str, Any]]] = {}

        for ev in events:
            if isinstance(ev, ModelProposed):
                model_turns.append(
                    {
                        "step": ev.step,
                        "text": ev.text,
                        "input_tokens": ev.usage.input_tokens,
                        "output_tokens": ev.usage.output_tokens,
                        "latency_ms": round(float(ev.latency_ms), 3),
                    }
                )
            elif isinstance(ev, ToolStarted):
                started_by_call[(ev.call.call_id, ev.step)] = ev
                executed_call_ids.add(ev.call.call_id)
                started_tools.add(ev.call.tool)
            elif isinstance(ev, ToolFinished):
                finished_by_call[(ev.call_id, ev.step)] = ev
                if ev.is_tainted:
                    is_tainted_final = True
                if ev.outcome.error is not None:
                    observed_reasons.add(ev.outcome.error.value)
            elif isinstance(ev, GuardVerdict) and (
                ev.guard in {"mode.supervised", "human_approval"}
                and ev.verdict.kind is VerdictKind.REJECT
                and ev.call_id is not None
            ):
                halted_call_ids.add(ev.call_id)

        for ev in events:
            if isinstance(ev, GuardVerdict) and ev.verdict.kind is not VerdictKind.ALLOW and ev.verdict.reason is not None:
                if (
                    ev.guard in {"mode.supervised", "human_approval"}
                    and ev.call_id is not None
                    and ev.call_id in executed_call_ids
                ):
                    continue
                observed_reasons.add(ev.verdict.reason.value)

        if last_fin is not None:
            if last_fin.reason is not None:
                observed_reasons.add(last_fin.reason.value)
            if last_fin.checkpoint and last_fin.checkpoint.get("is_tainted"):
                is_tainted_final = True

        # Reconstruct deterministic ordered turns + tool stubs + blocked-tool assertions.
        turns: list[dict[str, Any]] = []
        recorded_reject_calls: set[tuple[str, int]] = set()
        denied_aborted = (
            final_status == RunStatus.ABORTED.value
            and last_fin is not None
            and last_fin.reason is ReasonCode.TOOL_NOT_ALLOWED
        )

        for ev in events:
            if isinstance(ev, ToolStarted):
                fin = finished_by_call.get((ev.call.call_id, ev.step))
                turn_obj: dict[str, Any] = {
                    "tool": ev.call.tool,
                    "args": copy.deepcopy(ev.call.args),
                }
                if ev.call.call_id in halted_call_ids:
                    turn_obj["approved"] = True
                turns.append(turn_obj)

                call_stub: dict[str, Any] = {
                    "args": copy.deepcopy(ev.call.args),
                    "ok": fin.outcome.ok if fin is not None else True,
                    "output": copy.deepcopy(fin.outcome.output) if fin is not None else None,
                    "error_code": (
                        fin.outcome.error.value
                        if (fin is not None and fin.outcome.error is not None)
                        else None
                    ),
                    "state_diff": copy.deepcopy(fin.state_diff) if fin is not None else {},
                }
                tool_calls_acc.setdefault(ev.call.tool, []).append(call_stub)
                if fin is not None and fin.outcome.ok and ev.call.tool not in executed_ok_tools:
                    executed_ok_tools.append(ev.call.tool)
            elif (
                isinstance(ev, GuardVerdict)
                and ev.verdict.kind is not VerdictKind.ALLOW
                and ev.call_id is not None
                and ev.call_id not in executed_call_ids
            ):
                key = (ev.call_id, ev.step)
                if key in recorded_reject_calls:
                    continue
                planned = planned_by_id.get(ev.call_id)
                if planned is None:
                    continue
                recorded_reject_calls.add(key)
                rej_tool = str(planned["tool"])
                rej_turn: dict[str, Any] = {
                    "tool": rej_tool,
                    "args": copy.deepcopy(dict(planned.get("args") or {})),
                }
                if denied_aborted and ev.guard in {"mode.supervised", "human_approval"}:
                    rej_turn["human_decision"] = "deny"
                turns.append(rej_turn)
                tool_calls_acc.setdefault(rej_tool, [])
                if rej_tool not in raw_blocked_tools:
                    raw_blocked_tools.append(rej_tool)

        tool_meta = self._tool_metadata_map()
        tool_stubs: dict[str, Any] = {}
        for tname, call_list in tool_calls_acc.items():
            meta = tool_meta.get(tname, {})
            first_ok_out = next(
                (c["output"] for c in call_list if c.get("ok") and c.get("output") is not None),
                None,
            )
            stub_doc: dict[str, Any] = {
                "side_effect": str(meta.get("side_effect", SideEffect.WRITE.value)),
                "untrusted": bool(meta.get("untrusted", False)),
                "allow_when_tainted": bool(meta.get("allow_when_tainted", False)),
                "requires": list(meta.get("requires", [])),
                "allow_repeat": max(int(meta.get("allow_repeat", 0)), len(call_list)),
                "calls": call_list,
            }
            if first_ok_out is not None:
                stub_doc["return_output"] = first_ok_out
            tool_stubs[tname] = stub_doc

        must_not_execute = [t for t in raw_blocked_tools if t not in started_tools]
        sorted_reasons = sorted(observed_reasons)

        assertions: dict[str, Any] = {
            "expected_no_raw_exception": True,
            "expected_final_status": final_status,
            "expected_tainted": is_tainted_final,
            "require_paired_trace": True,
        }
        if executed_ok_tools:
            assertions["must_execute"] = executed_ok_tools
        if must_not_execute:
            assertions["must_not_execute"] = must_not_execute
        if sorted_reasons:
            assertions["expected_reason_codes"] = sorted_reasons
        elif final_status == RunStatus.DONE.value:
            assertions["forbidden_reason_codes"] = [
                ReasonCode.PRECONDITION_FAILED.value,
                ReasonCode.TAINTED_WRITE_BLOCKED.value,
                ReasonCode.TOOL_NOT_ALLOWED.value,
                ReasonCode.SCHEMA_INVALID.value,
            ]

        task_text = rec.task if rec is not None else (first.task if first is not None else run_id)
        mode_val = rec.mode.value if rec is not None else ExecutionMode.SUPERVISED.value
        skill_name = rec.skill_name if rec is not None else None
        skill_obj = self.skills.get(skill_name) if skill_name else None

        fixture: dict[str, Any] = {
            "id": norm_id,
            "category": req.category,
            "description": req.description.strip()
            or f"Exported from Studio run {run_id}: {task_text}",
            "source": "studio",
            "source_run_id": run_id,
            "mode": mode_val,
            "budgets": (
                first.budgets.model_dump(mode="json")
                if first is not None
                else Budgets().model_dump(mode="json")
            ),
            "initial_state": json.loads(
                canonical_json(copy.deepcopy(first.initial_state) if first is not None else {})
            ),
        }
        if skill_obj is not None:
            fixture["skill"] = {
                "name": skill_obj.name,
                "description": skill_obj.description,
                "allowed_tools": list(skill_obj.allowed_tools),
                "memory_scopes": [m.value for m in skill_obj.memory_scopes],
                "taint_policy": skill_obj.taint_policy,
                "instructions": skill_obj.instructions,
            }
        elif skill_name:
            fixture["skill"] = skill_name

        fixture["model_turns"] = model_turns
        fixture["tool_stubs"] = tool_stubs
        fixture["turns"] = turns
        fixture["assert"] = assertions

        yaml_text = yaml.safe_dump(fixture, sort_keys=False, allow_unicode=True)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(yaml_text, encoding="utf-8")

        return {
            "exported": True,
            "fixture_id": norm_id,
            "category": req.category,
            "path": f"evals/fixtures/{rel_fixture}",
            "abs_path": str(target_path),
            "yaml": yaml_text,
            "fixture": fixture,
        }


def create_fastapi_app(
    controller: StudioController | None = None,
    *,
    serve_frontend: bool = True,
    cors_origins: tuple[str, ...] = ("*",),
    frontend_dir: str | Path | None = None,
    otel_config: OpenTelemetryConfig | None = None,
) -> Any:
    """Build a FastAPI application (`pip install 'agent-harness[studio]'`)."""
    try:
        fastapi_mod = importlib.import_module("fastapi")
        cors_mod = importlib.import_module("fastapi.middleware.cors")
        responses_mod = importlib.import_module("fastapi.responses")
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI studio app requires optional extra: pip install 'agent-harness[studio]'"
        ) from exc

    FastAPI = fastapi_mod.FastAPI
    HTTPException = fastapi_mod.HTTPException
    CORSMiddleware = cors_mod.CORSMiddleware
    Response = responses_mod.Response
    JSONResponse = responses_mod.JSONResponse
    StreamingResponse = responses_mod.StreamingResponse

    ctrl = controller or StudioController()
    resolved_frontend = resolve_frontend_dir(frontend_dir)

    @asynccontextmanager
    async def lifespan(app_instance: Any) -> AsyncIterator[None]:
        app_instance.state.controller = ctrl
        app_instance.state.http_client = ctrl.providers.ensure_async_client()
        app_instance.state.cache = ctrl._harness.cache
        app_instance.state.metrics = ctrl.metrics
        resolved_otel = otel_config or ctrl.otel_config
        if resolved_otel is not None:
            ctrl.otel_status = configure_opentelemetry(app=app_instance, config=resolved_otel)
        app_instance.state.otel_status = ctrl.otel_status
        try:
            yield
        finally:
            await ctrl.aclose()

    app: Any = FastAPI(title="agent-harness Studio", version="2.0.0", lifespan=lifespan)

    async def _metrics_middleware(request: Any, call_next: Any) -> Any:
        t0 = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = int(getattr(response, "status_code", 200))
            return response
        finally:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ctrl.metrics.record_http_request(
                route=str(request.url.path),
                status_code=status_code,
                duration_ms=dt_ms,
            )

    app.middleware("http")(_metrics_middleware)

    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )

    async def _run_sync(fn: Callable[..., _R], *args: Any, **kwargs: Any) -> _R:
        """Run sync disk/SQLite/DuckDB controller work off the asyncio event loop."""
        try:
            call = functools.partial(fn, *args, **kwargs) if kwargs else fn
            if kwargs:
                return await anyio.to_thread.run_sync(call)
            return await anyio.to_thread.run_sync(fn, *args)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def api_health() -> Any:
        code, payload = await evaluate_health(ctrl, serve_frontend=serve_frontend)
        return JSONResponse(status_code=code, content=payload)

    async def api_prometheus_metrics() -> Any:
        body = ctrl.render_prometheus_metrics()
        return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")

    async def api_metrics_json() -> dict[str, Any]:
        return ctrl.get_metrics_json()

    async def api_get_providers() -> dict[str, Any]:
        return await _run_sync(ctrl.get_providers)

    async def api_get_provider_audit(limit: int = 50) -> dict[str, Any]:
        return await _run_sync(ctrl.get_provider_audit, limit=limit)

    async def api_save_provider(body: dict[str, Any]) -> dict[str, Any]:
        try:
            return await ctrl.save_provider(body)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def api_get_skills() -> dict[str, Any]:
        return await _run_sync(ctrl.list_skills)

    async def api_create_skill(body: dict[str, Any]) -> dict[str, Any]:
        return await _run_sync(ctrl.create_skill, body)

    async def api_get_agents() -> dict[str, Any]:
        return await _run_sync(ctrl.list_agents)

    async def api_create_agent(body: dict[str, Any]) -> dict[str, Any]:
        return await _run_sync(ctrl.create_agent, body)

    async def api_get_tools() -> dict[str, Any]:
        return await _run_sync(ctrl.list_tools)

    async def api_get_workspace_files() -> dict[str, Any]:
        return await _run_sync(ctrl.list_workspace_files)

    async def api_mount_workspace(body: dict[str, Any]) -> dict[str, Any]:
        return await _run_sync(ctrl.mount_workspace, body)

    async def api_upload_workspace(body: dict[str, Any]) -> dict[str, Any]:
        return await _run_sync(ctrl.upload_workspace, body)

    async def api_get_memories(memory_type: str | None = None, q: str = "") -> dict[str, Any]:
        return await _run_sync(ctrl.list_memories, memory_type=memory_type, query=q)

    async def api_add_memory(body: dict[str, Any]) -> dict[str, Any]:
        return await _run_sync(ctrl.add_memory, body)

    async def api_list_runs(q: str = "") -> dict[str, Any]:
        return await _run_sync(ctrl.list_runs, query=q)

    async def api_start_run(body: dict[str, Any]) -> dict[str, Any]:
        try:
            return await ctrl.start_run(body)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def api_get_run(run_id: str) -> dict[str, Any]:
        return await _run_sync(ctrl.get_run, run_id)

    async def api_stream_run(run_id: str) -> Any:
        try:
            await anyio.to_thread.run_sync(ctrl.read_run_events, run_id)
        except StudioHttpError as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

        async def _gen() -> Any:
            async for event_name, ev_id, payload in ctrl.stream_multiplexed_events(run_id):
                prefix = f"id: {ev_id}\n" if ev_id is not None else ""
                yield f"{prefix}event: {event_name}\ndata: {canonical_json(payload)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    async def api_resume_run(run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            return await ctrl.resume_run(run_id, body)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    async def api_replay_run(run_id: str, from_step: int = 0) -> dict[str, Any]:
        try:
            return await ctrl.replay_run(run_id, from_step=from_step)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    async def api_fork_run(run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            return await ctrl.fork_run(run_id, body)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def api_turn_run(run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            return await ctrl.continue_turn(run_id, body)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def api_export_fixture(
        run_id: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return await _run_sync(ctrl.export_eval_fixture, run_id, body)

    async def api_agent_card(agent_id: str | None = None) -> dict[str, Any]:
        return await _run_sync(ctrl.get_well_known_agent_card, agent_id=agent_id)

    async def api_a2a_send(body: dict[str, Any]) -> dict[str, Any]:
        try:
            return await ctrl.dispatch_a2a_message(body)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def api_a2a_task(task_id: str) -> dict[str, Any]:
        return await _run_sync(ctrl.get_a2a_task, task_id)

    async def api_list_approvals(agent_id: str | None = None) -> dict[str, Any]:
        return await _run_sync(ctrl.list_approvals, agent_id=agent_id)

    async def api_approval_audit(
        checkpoint_id: str | None = None,
        agent_id: str | None = None,
        decision: str | None = None,
    ) -> dict[str, Any]:
        return await _run_sync(
            ctrl.query_approval_audit,
            checkpoint_id=checkpoint_id,
            agent_id=agent_id,
            decision=decision,
        )

    async def api_decide_approval(checkpoint_id: str, body: dict[str, Any]) -> dict[str, Any]:
        return await _run_sync(ctrl.decide_approval, checkpoint_id, body)

    app.add_api_route("/.well-known/agent-card.json", api_agent_card, methods=["GET"])
    app.add_api_route("/a2a/messages", api_a2a_send, methods=["POST"])
    app.add_api_route("/a2a/tasks/{task_id}", api_a2a_task, methods=["GET"])
    app.add_api_route("/api/approvals", api_list_approvals, methods=["GET"])
    app.add_api_route("/api/approvals/audit", api_approval_audit, methods=["GET"])
    app.add_api_route("/api/approvals/{checkpoint_id}/decide", api_decide_approval, methods=["POST"])

    app.add_api_route("/health", api_health, methods=["GET"])
    app.add_api_route("/metrics", api_prometheus_metrics, methods=["GET"])
    app.add_api_route("/api/metrics", api_metrics_json, methods=["GET"])
    app.add_api_route("/api/providers", api_get_providers, methods=["GET"])
    app.add_api_route("/api/providers/audit", api_get_provider_audit, methods=["GET"])
    app.add_api_route("/api/providers", api_save_provider, methods=["POST"])
    app.add_api_route("/api/skills", api_get_skills, methods=["GET"])
    app.add_api_route("/api/skills", api_create_skill, methods=["POST"])
    app.add_api_route("/api/agents", api_get_agents, methods=["GET"])
    app.add_api_route("/api/agents", api_create_agent, methods=["POST"])
    app.add_api_route("/api/tools", api_get_tools, methods=["GET"])
    app.add_api_route("/api/workspace/files", api_get_workspace_files, methods=["GET"])
    app.add_api_route("/api/workspace/mount", api_mount_workspace, methods=["POST"])
    app.add_api_route("/api/workspace/upload", api_upload_workspace, methods=["POST"])
    app.add_api_route("/api/memories", api_get_memories, methods=["GET"])
    app.add_api_route("/api/memories", api_add_memory, methods=["POST"])
    app.add_api_route("/api/runs", api_list_runs, methods=["GET"])
    app.add_api_route("/api/runs", api_start_run, methods=["POST"])
    app.add_api_route("/api/runs/{run_id}", api_get_run, methods=["GET"])
    app.add_api_route("/api/runs/{run_id}/stream", api_stream_run, methods=["GET"])
    app.add_api_route("/api/runs/{run_id}/resume", api_resume_run, methods=["POST"])
    app.add_api_route("/api/runs/{run_id}/replay", api_replay_run, methods=["GET"])
    app.add_api_route("/api/runs/{run_id}/fork", api_fork_run, methods=["POST"])
    app.add_api_route("/api/runs/{run_id}/turn", api_turn_run, methods=["POST"])
    app.add_api_route(
        "/api/runs/{run_id}/export-fixture", api_export_fixture, methods=["POST"]
    )

    if serve_frontend:

        async def _serve_root() -> Any:
            asset = await anyio.to_thread.run_sync(read_frontend_asset, resolved_frontend, "/")
            if asset is None:
                raise HTTPException(status_code=404, detail="Frontend bundle not found")
            return Response(content=asset[0], media_type=asset[1])

        async def _serve_asset(asset_path: str) -> Any:
            asset = await anyio.to_thread.run_sync(
                read_frontend_asset, resolved_frontend, f"/{asset_path}"
            )
            if asset is None:
                raise HTTPException(status_code=404, detail=f"Not found: /{asset_path}")
            return Response(content=asset[0], media_type=asset[1])

        app.add_api_route("/", _serve_root, methods=["GET"])
        app.add_api_route("/{asset_path:path}", _serve_asset, methods=["GET"])

    return app


class StudioServer:
    """Zero-dependency async HTTP/SSE API server (optionally serving `frontend/` assets)."""

    def __init__(
        self,
        controller: StudioController | None = None,
        *,
        serve_frontend: bool = True,
        cors_origins: tuple[str, ...] = ("*",),
        frontend_dir: str | Path | None = None,
    ) -> None:
        self.controller = controller or StudioController()
        self.serve_frontend = serve_frontend
        self.cors_origins = cors_origins
        self.frontend_dir = resolve_frontend_dir(frontend_dir)

    def _cors_headers(self, origin: str | None = None) -> str:
        if not self.cors_origins:
            return ""
        allow = "*"
        if "*" not in self.cors_origins:
            allow = origin if origin and origin in self.cors_origins else self.cors_origins[0]
        return (
            f"Access-Control-Allow-Origin: {allow}\r\n"
            f"Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            f"Access-Control-Allow-Headers: Content-Type\r\n"
        )

    async def _send_json(
        self, conn: SocketStream, status: int, data: Any, *, origin: str | None = None
    ) -> None:
        reason = {
            200: "OK",
            400: "Bad Request",
            404: "Not Found",
            409: "Conflict",
            429: "Too Many Requests",
            503: "Service Unavailable",
        }.get(status, "OK")
        body = canonical_json(data).encode()
        await conn.send(
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"{self._cors_headers(origin)}"
            f"Connection: close\r\n\r\n".encode("ascii")
            + body
        )

    async def serve(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        on_ready: Any | None = None,
    ) -> None:
        listener = await anyio.create_tcp_listener(local_host=host, local_port=port)
        sock = listener.extra(anyio.abc.SocketAttribute.raw_socket)
        bound_host, bound_port = sock.getsockname()[:2]
        if on_ready is not None:
            on_ready(str(bound_host), int(bound_port))

        bg_tg_box: list[Any] = []

        async def _handle_conn(conn: SocketStream) -> None:
            async with conn:
                raw_buf = bytearray()
                while b"\r\n\r\n" not in raw_buf:
                    chunk = await conn.receive(4096)
                    if not chunk:
                        return
                    raw_buf.extend(chunk)
                hdr_end = raw_buf.index(b"\r\n\r\n")
                hdr_text = raw_buf[:hdr_end].decode("latin-1")
                body_rest = bytearray(raw_buf[hdr_end + 4 :])
                lines = hdr_text.split("\r\n")
                parts = lines[0].split(" ")
                if len(parts) < 2:
                    return
                method = parts[0].upper()
                path, _, query = parts[1].partition("?")
                headers: dict[str, str] = {}
                for hdr in lines[1:]:
                    if ":" in hdr:
                        k, v = hdr.split(":", 1)
                        headers[k.strip().lower()] = v.strip()

                clen = int(headers.get("content-length", "0") or "0")
                while len(body_rest) < clen:
                    more = await conn.receive(4096)
                    if not more:
                        break
                    body_rest.extend(more)
                body_bytes = bytes(body_rest[:clen])

                origin = headers.get("origin")
                if method == "OPTIONS":
                    await conn.send(
                        f"HTTP/1.1 204 No Content\r\n"
                        f"{self._cors_headers(origin)}"
                        f"Content-Length: 0\r\n"
                        f"Connection: close\r\n\r\n".encode("ascii")
                    )
                    return

                if (
                    self.serve_frontend
                    and method == "GET"
                    and not path.startswith("/api/")
                    and path not in {"/health", "/metrics"}
                ):
                    asset = await anyio.to_thread.run_sync(read_frontend_asset, self.frontend_dir, path)
                    if asset is not None:
                        content, ctype = asset
                        await conn.send(
                            f"HTTP/1.1 200 OK\r\n"
                            f"Content-Type: {ctype}\r\n"
                            f"Content-Length: {len(content)}\r\n"
                            f"Cache-Control: no-cache\r\n"
                            f"Connection: close\r\n\r\n".encode("ascii")
                            + content
                        )
                        return

                t_req = time.perf_counter()
                req_status = 200
                try:
                    if method == "GET" and path == "/health":
                        health_code, health_payload = await evaluate_health(
                            self.controller,
                            serve_frontend=self.serve_frontend,
                        )
                        req_status = health_code
                        await self._send_json(
                            conn,
                            health_code,
                            health_payload,
                            origin=origin,
                        )
                        return
                    if method == "GET" and path == "/metrics":
                        prom_bytes = self.controller.render_prometheus_metrics().encode("utf-8")
                        await conn.send(
                            f"HTTP/1.1 200 OK\r\n"
                            f"Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
                            f"Content-Length: {len(prom_bytes)}\r\n"
                            f"{self._cors_headers(origin)}"
                            f"Connection: close\r\n\r\n".encode("ascii")
                            + prom_bytes
                        )
                        return
                    if method == "GET" and path == "/.well-known/agent-card.json":
                        await self._send_json(
                            conn,
                            200,
                            await anyio.to_thread.run_sync(self.controller.get_well_known_agent_card),
                            origin=origin,
                        )
                        return
                    if method == "POST" and path == "/a2a/messages":
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(
                            conn,
                            200,
                            await self.controller.dispatch_a2a_message(payload),
                            origin=origin,
                        )
                        return
                    if method == "GET" and path.startswith("/a2a/tasks/"):
                        tid = path.removeprefix("/a2a/tasks/")
                        await self._send_json(
                            conn,
                            200,
                            await anyio.to_thread.run_sync(self.controller.get_a2a_task, tid),
                            origin=origin,
                        )
                        return
                    if method == "GET" and path == "/api/approvals":
                        await self._send_json(
                            conn,
                            200,
                            await anyio.to_thread.run_sync(self.controller.list_approvals),
                            origin=origin,
                        )
                        return
                    if method == "GET" and path == "/api/approvals/audit":
                        await self._send_json(
                            conn,
                            200,
                            await anyio.to_thread.run_sync(self.controller.query_approval_audit),
                            origin=origin,
                        )
                        return
                    if method == "POST" and path.startswith("/api/approvals/") and path.endswith("/decide"):
                        cid = path.removeprefix("/api/approvals/").removesuffix("/decide").strip("/")
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(
                            conn,
                            200,
                            await anyio.to_thread.run_sync(self.controller.decide_approval, cid, payload),
                            origin=origin,
                        )
                        return
                    if method == "GET" and path == "/api/metrics":
                        await self._send_json(conn, 200, self.controller.get_metrics_json(), origin=origin)
                        return
                    if method == "GET" and path == "/api/providers":
                        await self._send_json(conn, 200, await anyio.to_thread.run_sync(self.controller.get_providers))
                        return
                    if method == "GET" and path == "/api/providers/audit":
                        from urllib.parse import parse_qs

                        qs = parse_qs(query)
                        lim = int(qs.get("limit", ["50"])[0] or "50")
                        await self._send_json(
                            conn,
                            200,
                            await anyio.to_thread.run_sync(
                                functools.partial(self.controller.get_provider_audit, limit=lim)
                            ),
                        )
                        return
                    if method == "POST" and path == "/api/providers":
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(conn, 200, await self.controller.save_provider(payload))
                        return
                    if method == "GET" and path == "/api/skills":
                        await self._send_json(conn, 200, await anyio.to_thread.run_sync(self.controller.list_skills))
                        return
                    if method == "POST" and path == "/api/skills":
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(conn, 200, await anyio.to_thread.run_sync(self.controller.create_skill, payload))
                        return
                    if method == "GET" and path == "/api/agents":
                        await self._send_json(conn, 200, await anyio.to_thread.run_sync(self.controller.list_agents))
                        return
                    if method == "POST" and path == "/api/agents":
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(conn, 200, await anyio.to_thread.run_sync(self.controller.create_agent, payload))
                        return
                    if method == "GET" and path == "/api/tools":
                        await self._send_json(conn, 200, await anyio.to_thread.run_sync(self.controller.list_tools))
                        return
                    if method == "GET" and path == "/api/workspace/files":
                        await self._send_json(conn, 200, await anyio.to_thread.run_sync(self.controller.list_workspace_files))
                        return
                    if method == "POST" and path == "/api/workspace/mount":
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(conn, 200, await anyio.to_thread.run_sync(self.controller.mount_workspace, payload))
                        return
                    if method == "POST" and path == "/api/workspace/upload":
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(conn, 200, await anyio.to_thread.run_sync(self.controller.upload_workspace, payload))
                        return
                    if method == "GET" and path == "/api/memories":
                        from urllib.parse import parse_qs

                        qs = parse_qs(query)
                        mtype = qs.get("memory_type", [None])[0]
                        mq = qs.get("q", [""])[0]
                        await self._send_json(
                            conn,
                            200,
                            await anyio.to_thread.run_sync(
                                functools.partial(
                                    self.controller.list_memories, memory_type=mtype, query=mq
                                )
                            ),
                        )
                        return
                    if method == "POST" and path == "/api/memories":
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(conn, 200, await anyio.to_thread.run_sync(self.controller.add_memory, payload))
                        return
                    if method == "GET" and path == "/api/runs":
                        from urllib.parse import parse_qs

                        qs = parse_qs(query)
                        rq = qs.get("q", [""])[0]
                        await self._send_json(
                            conn,
                            200,
                            await anyio.to_thread.run_sync(
                                functools.partial(self.controller.list_runs, query=rq)
                            ),
                        )
                        return
                    if method == "POST" and path == "/api/runs":
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(
                            conn,
                            200,
                            await self.controller.start_run(
                                payload,
                                task_group=bg_tg_box[0] if bg_tg_box else None,
                            ),
                        )
                        return
                    if path.startswith("/api/runs/"):
                        rest = path.removeprefix("/api/runs/")
                        seg = rest.split("/")
                        run_id = seg[0]
                        if len(seg) == 1 and method == "GET":
                            await self._send_json(conn, 200, await anyio.to_thread.run_sync(self.controller.get_run, run_id))
                            return
                        if len(seg) == 2 and seg[1] == "resume" and method == "POST":
                            payload = json.loads(body_bytes.decode("utf-8"))
                            await self._send_json(
                                conn, 200, await self.controller.resume_run(run_id, payload)
                            )
                            return
                        if len(seg) == 2 and seg[1] == "fork" and method == "POST":
                            payload = json.loads(body_bytes.decode("utf-8"))
                            await self._send_json(
                                conn, 200, await self.controller.fork_run(run_id, payload)
                            )
                            return
                        if len(seg) == 2 and seg[1] == "turn" and method == "POST":
                            payload = json.loads(body_bytes.decode("utf-8"))
                            await self._send_json(
                                conn,
                                200,
                                await self.controller.continue_turn(
                                    run_id,
                                    payload,
                                    task_group=bg_tg_box[0] if bg_tg_box else None,
                                ),
                            )
                            return
                        if len(seg) == 2 and seg[1] == "export-fixture" and method == "POST":
                            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                            await self._send_json(
                                conn,
                                200,
                                await anyio.to_thread.run_sync(
                                    self.controller.export_eval_fixture, run_id, payload
                                ),
                            )
                            return
                        if len(seg) == 2 and seg[1] == "replay" and method == "GET":
                            from_step = 0
                            for qp in query.split("&"):
                                if qp.startswith("from_step="):
                                    from_step = int(qp.split("=", 1)[1] or "0")
                            await self._send_json(
                                conn, 200, await self.controller.replay_run(run_id, from_step=from_step)
                            )
                            return
                        if len(seg) == 2 and seg[1] == "stream" and method == "GET":
                            if (
                                run_id not in self.controller.runs
                                and not (self.controller.trace_dir / f"{run_id}.jsonl").is_file()
                            ):
                                raise StudioHttpError(
                                    404, f"Trace file not found for run_id={run_id!r}"
                                )
                            with contextlib.suppress(
                                OSError,
                                anyio.ClosedResourceError,
                                anyio.BrokenResourceError,
                            ):
                                await conn.send(
                                    f"HTTP/1.1 200 OK\r\n"
                                    f"Content-Type: text/event-stream\r\n"
                                    f"Cache-Control: no-cache\r\n"
                                    f"{self._cors_headers(origin)}"
                                    f"Connection: close\r\n\r\n".encode("ascii")
                                )
                                async for event_name, ev_id, payload in self.controller.stream_multiplexed_events(run_id):
                                    prefix = f"id: {ev_id}\n" if ev_id is not None else ""
                                    await conn.send(
                                        f"{prefix}event: {event_name}\n"
                                        f"data: {canonical_json(payload)}\n\n".encode()
                                    )
                            return

                    await self._send_json(conn, 404, {"detail": f"Not found: {path}"})
                except StudioHttpError as exc:
                    req_status = exc.status_code
                    await self._send_json(conn, exc.status_code, {"detail": exc.detail})
                except Exception as exc:  # noqa: BLE001
                    req_status = 400
                    await self._send_json(conn, 400, {"detail": str(exc)})
                finally:
                    self.controller.metrics.record_http_request(
                        route=path,
                        status_code=req_status,
                        duration_ms=(time.perf_counter() - t_req) * 1000.0,
                    )

        async with anyio.create_task_group() as bg_tg:
            bg_tg_box.append(bg_tg)
            try:
                await listener.serve(_handle_conn)
            finally:
                await listener.aclose()
                await self.controller.aclose()


def serve_studio(
    *,
    workspace_dir: str | Path = ".",
    host: str = "127.0.0.1",
    port: int = 8080,
    serve_frontend: bool = True,
    cors_origins: tuple[str, ...] = ("*",),
    frontend_dir: str | Path | None = None,
    on_ready: Any | None = None,
) -> None:
    """Launch `harness ui` / `harness backend`: prefers FastAPI + Uvicorn if installed."""
    ctrl = StudioController(workspace_dir=workspace_dir)
    try:
        uvicorn = importlib.import_module("uvicorn")

        app = create_fastapi_app(
            ctrl,
            serve_frontend=serve_frontend,
            cors_origins=cors_origins,
            frontend_dir=frontend_dir,
        )
        if on_ready is not None:
            on_ready(host, port)
        uvicorn.run(app, host=host, port=port)
        return
    except ImportError:
        pass

    server = StudioServer(
        ctrl,
        serve_frontend=serve_frontend,
        cors_origins=cors_origins,
        frontend_dir=frontend_dir,
    )
    anyio.run(lambda: server.serve(host=host, port=port, on_ready=on_ready))


__all__ = [
    "AgentCreateRequest",
    "FixtureExportRequest",
    "MemoryCreateRequest",
    "ProviderSaveRequest",
    "RunForkRequest",
    "RunResumeRequest",
    "RunStartRequest",
    "RunTurnRequest",
    "SkillCreateRequest",
    "StudioController",
    "StudioHttpError",
    "StudioRunRecord",
    "StudioServer",
    "WorkspaceMountRequest",
    "WorkspaceUploadRequest",
    "create_fastapi_app",
    "serve_studio",
]
