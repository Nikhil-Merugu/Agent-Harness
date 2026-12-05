"""FastAPI & zero-dependency HTTP/SSE Control Plane for `harness ui`."""
from __future__ import annotations

import contextlib
import importlib
import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import anyio
from anyio.abc import SocketStream
from pydantic import Field

from harness.agents.spawner import AgentDefinition, AgentRegistry
from harness.core.hashing import canonical_json
from harness.core.models import (
    Budgets,
    ContractViolation,
    ExecutionMode,
    Frozen,
    Halt,
    Ok,
    ReasonCode,
    RunStatus,
    SideEffect,
    ToolCall,
)
from harness.core.session import Harness, Session
from harness.core.state import SessionState
from harness.providers.registry import ChatMessage, ProviderRegistry
from harness.providers.vault import (
    PROVIDER_MODEL_CATALOG,
    CredentialVault,
    ProviderConfig,
    ProviderName,
)
from harness.skills.loader import SkillDefinition, SkillRegistry
from harness.trace.events import RunFinished
from harness.trace.replay import TraceReplayEngine
from harness.trace.writer import JsonlSink, Tracer, read_trace

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class StudioHttpError(Exception):
    """Typed HTTP error raised cleanly by `StudioController`."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class ProviderSaveRequest(Frozen):
    provider: ProviderName
    api_key: str | None = None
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
    budgets: Budgets | None = None
    planned_calls: list[dict[str, Any]] | None = None
    background: bool = False
    step_delay_ms: float = 0.0


class RunResumeRequest(Frozen):
    decision: Literal["approve", "edit", "deny"]
    edited_args: dict[str, Any] | None = None
    clear_taint: bool = False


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
    checkpoint: dict[str, Any] | None = None
    pending_call: dict[str, Any] | None = None
    remaining_calls: list[dict[str, Any]] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)


def _default_studio_harness(trace_dir: Path, workspace_dir: Path) -> Harness:
    """Build a safe default Harness containing workspace + demo tools when none is injected."""
    h = Harness(budgets=Budgets(max_steps=25, max_tool_calls=20), trace_dir=trace_dir)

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

    @h.tool(side_effect=SideEffect.READ)
    def inspect_schema() -> dict[str, Any]:
        """Inspect analytical workspace schema."""
        return {"tables": ["orders", "customers"]}

    @h.tool(side_effect=SideEffect.READ)
    def query_sql(sql: str) -> dict[str, Any]:
        """Run a read-only SELECT query."""
        return {"sql": sql, "rows": [{"order_id": "ord_1", "total": 120.0}]}

    @h.tool(side_effect=SideEffect.READ)
    def list_dir(path: str = ".") -> dict[str, Any]:
        """List workspace files safely."""
        target = (workspace_dir / path).resolve()
        if not target.is_relative_to(workspace_dir.resolve()):
            raise ValueError("Path traversal forbidden")
        if not target.exists():
            return {"entries": []}
        return {"entries": sorted(p.name for p in target.iterdir())}

    @h.tool(side_effect=SideEffect.WRITE, requires=["verify_user"], pre_flight=[_refund_limit])
    def refund(order_id: str, refund_amount: float) -> dict[str, Any]:
        """Issue a customer refund for a verified order."""
        return {"order_id": order_id, "refunded": refund_amount, "status": "ok"}

    @h.tool(side_effect=SideEffect.WRITE, allow_when_tainted=True)
    def write_draft(path: str, content: str) -> dict[str, Any]:
        """Write a draft markdown report under ./drafts/."""
        drafts_root = (workspace_dir / "drafts").resolve()
        target = (workspace_dir / path).resolve()
        if not target.is_relative_to(drafts_root):
            raise ValueError("write_draft must target ./drafts/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": str(target.relative_to(workspace_dir.resolve()).as_posix()), "saved": True}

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
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.trace_dir = self.workspace_dir / ".harness" / "traces"
        self.trace_dir.mkdir(parents=True, exist_ok=True)

        self.vault = vault or CredentialVault()
        self.providers = providers or ProviderRegistry(self.vault)

        self.skills = skills or SkillRegistry.from_directory(
            self.workspace_dir / "skills", include_defaults=True
        )
        self.agents = agents or AgentRegistry.from_directory(
            self.workspace_dir / "agents", include_defaults=True
        )
        self._custom_harness = harness
        self._harness = harness or _default_studio_harness(self.trace_dir, self.workspace_dir)
        self.runs: dict[str, StudioRunRecord] = {}

    def get_providers(self) -> dict[str, Any]:
        return {
            "active_provider": self.vault.active_provider().value,
            "providers": self.vault.list_public(),
            "model_catalog": {p.value: list(models) for p, models in PROVIDER_MODEL_CATALOG.items()},
        }

    async def save_provider(self, body: dict[str, Any]) -> dict[str, Any]:
        req = ProviderSaveRequest.model_validate(body)
        existing = self.vault.get(req.provider)
        from pydantic import SecretStr

        secret_obj = (
            SecretStr(req.api_key)
            if req.api_key
            else existing.api_key
        )
        cfg = ProviderConfig(
            provider=req.provider,
            api_key=secret_obj,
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

    def _default_calls_for_skill(self, skill: SkillDefinition | None, task: str) -> list[dict[str, Any]]:
        if skill is None or skill.name == "refund-operator":
            return [
                {"tool": "verify_user", "args": {"user_id": "u_42"}},
                {"tool": "lookup_order", "args": {"order_id": "ord_1"}},
                {"tool": "refund", "args": {"order_id": "ord_1", "refund_amount": 120.0}},
            ]
        if skill.name == "sql-analyst":
            return [
                {"tool": "inspect_schema", "args": {}},
                {"tool": "query_sql", "args": {"sql": "SELECT * FROM orders"}},
            ]
        if skill.name == "workspace-researcher":
            return [
                {"tool": "list_dir", "args": {"path": "."}},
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

    async def start_run(
        self,
        body: dict[str, Any],
        *,
        task_group: Any | None = None,
    ) -> dict[str, Any]:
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

        run_id = f"run_{uuid.uuid4().hex[:12]}"
        trace_path = self.trace_dir / f"{run_id}.jsonl"
        calls = (
            [dict(c) for c in req.planned_calls]
            if req.planned_calls is not None
            else self._default_calls_for_skill(skill_obj, req.task)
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
        )
        self.runs[run_id] = rec

        sink = JsonlSink(trace_path)
        session = Session(
            self._harness.registry,
            task=req.task,
            run_id=run_id,
            budgets=req.budgets or self._harness.default_budgets or Budgets(),
            initial_state=dict(req.initial_state),
            mode=req.mode,
            skill=skill_obj,
            sink=sink,
            _owns_sink=True,
        )

        async def _execute_session() -> None:
            halted = False
            try:
                with session:
                    for idx, item in enumerate(calls):
                        if req.step_delay_ms > 0:
                            await anyio.sleep(req.step_delay_ms / 1000.0)
                        call_id = str(item.get("call_id") or f"step_{idx + 1}")
                        tool_name = str(item["tool"])
                        args = dict(item.get("args") or {})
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
                        session.finish()
                        rec.status = RunStatus.DONE.value
            except BaseException:
                if rec.status == RunStatus.RUNNING.value:
                    rec.status = RunStatus.FAILED.value
                raise
            finally:
                sink.close()

        if req.background and task_group is not None:
            task_group.start_soon(_execute_session)
            return self.get_run(run_id)

        await _execute_session()
        return self.get_run(run_id)

    def get_run(self, run_id: str) -> dict[str, Any]:
        rec = self.runs.get(run_id)
        if rec is None:
            raise StudioHttpError(404, f"Unknown run_id {run_id!r}")
        return {
            "run_id": rec.run_id,
            "task": rec.task,
            "mode": rec.mode.value,
            "status": rec.status,
            "skill_name": rec.skill_name,
            "agent_name": rec.agent_name,
            "provider": rec.provider,
            "model": rec.model,
            "pending_call": rec.pending_call,
            "results": rec.results,
        }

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
                events = self.read_run_events(run_id)
                if cursor < len(events):
                    for ev in events[cursor:]:
                        yield ev
                    cursor = len(events)
            if is_terminal:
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
            prior = read_trace(rec.trace_path, run_id=run_id)
            next_seq = max((e.seq for e in prior), default=-1) + 1
            with JsonlSink(rec.trace_path, mode="a") as sink:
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
            return self.get_run(run_id)

        pending = rec.pending_call
        if pending is None:
            raise StudioHttpError(400, f"Run {run_id} has no pending_call to resume")

        call_id = str(pending["call_id"])
        call_args = dict(req.edited_args) if (req.decision == "edit" and req.edited_args is not None) else dict(pending["args"])
        prior_events = read_trace(rec.trace_path, run_id=run_id)
        sink = JsonlSink(rec.trace_path, mode="a")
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
        )
        session._owns_sink = True
        if skill_obj is not None:
            session.activate_skill(skill_obj)

        queued = [{"call_id": call_id, "tool": pending["tool"], "args": call_args}, *rec.remaining_calls]
        rec.pending_call = None
        rec.remaining_calls = []
        rec.checkpoint = None

        try:
            with session:
                for idx, item in enumerate(queued):
                    cid = str(item.get("call_id") or f"resumed_{idx}")
                    tname = str(item["tool"])
                    targs = dict(item.get("args") or {})
                    res = await session.execute(ToolCall(call_id=cid, tool=tname, args=targs))
                    self._record_result(rec, res)
                    if isinstance(res, Halt):
                        rec.status = res.status.value
                        rec.checkpoint = res.checkpoint
                        rec.pending_call = session.pending_call or {
                            "call_id": cid,
                            "tool": tname,
                            "args": targs,
                        }
                        rec.remaining_calls = queued[idx + 1 :]
                        break
                if session.status is RunStatus.RUNNING:
                    session.finish()
                    rec.status = RunStatus.DONE.value
        finally:
            sink.close()

        return self.get_run(run_id)

    async def replay_run(self, run_id: str, *, from_step: int = 0) -> dict[str, Any]:
        trace_path = self.trace_dir / f"{run_id}.jsonl"
        if not trace_path.is_file():
            raise StudioHttpError(404, f"Trace file not found for run_id={run_id!r}")
        events = read_trace(trace_path, run_id=run_id)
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


def create_fastapi_app(controller: StudioController | None = None) -> Any:
    """Build a FastAPI application (`pip install 'agent-harness[studio]'`)."""
    try:
        fastapi_mod = importlib.import_module("fastapi")
        responses_mod = importlib.import_module("fastapi.responses")
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI studio app requires optional extra: pip install 'agent-harness[studio]'"
        ) from exc

    FastAPI = fastapi_mod.FastAPI
    HTTPException = fastapi_mod.HTTPException
    HTMLResponse = responses_mod.HTMLResponse
    JSONResponse = responses_mod.JSONResponse
    StreamingResponse = responses_mod.StreamingResponse

    ctrl = controller or StudioController()
    app: Any = FastAPI(title="agent-harness Studio", version="2.0.0")

    async def index() -> str:
        return (_STATIC_DIR / "index.html").read_text(encoding="utf-8")

    async def api_get_providers() -> dict[str, Any]:
        return ctrl.get_providers()

    async def api_save_provider(body: dict[str, Any]) -> dict[str, Any]:
        try:
            return await ctrl.save_provider(body)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def api_get_skills() -> dict[str, Any]:
        return ctrl.list_skills()

    async def api_create_skill(body: dict[str, Any]) -> dict[str, Any]:
        try:
            return ctrl.create_skill(body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def api_get_agents() -> dict[str, Any]:
        return ctrl.list_agents()

    async def api_create_agent(body: dict[str, Any]) -> dict[str, Any]:
        try:
            return ctrl.create_agent(body)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def api_start_run(body: dict[str, Any]) -> dict[str, Any]:
        try:
            return await ctrl.start_run(body)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def api_get_run(run_id: str) -> dict[str, Any]:
        try:
            return ctrl.get_run(run_id)
        except StudioHttpError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    async def api_stream_run(run_id: str) -> Any:
        try:
            ctrl.read_run_events(run_id)
        except StudioHttpError as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

        async def _gen() -> Any:
            async for ev in ctrl.stream_run_events(run_id):
                yield f"id: {ev.get('seq', 0)}\nevent: trace\ndata: {canonical_json(ev)}\n\n"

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

    app.add_api_route("/", index, methods=["GET"], response_class=HTMLResponse)
    app.add_api_route("/api/providers", api_get_providers, methods=["GET"])
    app.add_api_route("/api/providers", api_save_provider, methods=["POST"])
    app.add_api_route("/api/skills", api_get_skills, methods=["GET"])
    app.add_api_route("/api/skills", api_create_skill, methods=["POST"])
    app.add_api_route("/api/agents", api_get_agents, methods=["GET"])
    app.add_api_route("/api/agents", api_create_agent, methods=["POST"])
    app.add_api_route("/api/runs", api_start_run, methods=["POST"])
    app.add_api_route("/api/runs/{run_id}", api_get_run, methods=["GET"])
    app.add_api_route("/api/runs/{run_id}/stream", api_stream_run, methods=["GET"])
    app.add_api_route("/api/runs/{run_id}/resume", api_resume_run, methods=["POST"])
    app.add_api_route("/api/runs/{run_id}/replay", api_replay_run, methods=["GET"])

    return app


class StudioServer:
    """Zero-dependency async HTTP/SSE server backing `harness ui` when uvicorn isn't used."""

    def __init__(self, controller: StudioController | None = None) -> None:
        self.controller = controller or StudioController()

    async def _send_json(self, conn: SocketStream, status: int, data: Any) -> None:
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 409: "Conflict"}.get(status, "OK")
        body = canonical_json(data).encode()
        await conn.send(
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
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

                if method == "GET" and path == "/":
                    html = (_STATIC_DIR / "index.html").read_bytes()
                    await conn.send(
                        f"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                        f"Content-Length: {len(html)}\r\nConnection: close\r\n\r\n".encode("ascii")
                        + html
                    )
                    return

                try:
                    if method == "GET" and path == "/api/providers":
                        await self._send_json(conn, 200, self.controller.get_providers())
                        return
                    if method == "POST" and path == "/api/providers":
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(conn, 200, await self.controller.save_provider(payload))
                        return
                    if method == "GET" and path == "/api/skills":
                        await self._send_json(conn, 200, self.controller.list_skills())
                        return
                    if method == "POST" and path == "/api/skills":
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(conn, 200, self.controller.create_skill(payload))
                        return
                    if method == "GET" and path == "/api/agents":
                        await self._send_json(conn, 200, self.controller.list_agents())
                        return
                    if method == "POST" and path == "/api/agents":
                        payload = json.loads(body_bytes.decode("utf-8"))
                        await self._send_json(conn, 200, self.controller.create_agent(payload))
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
                            await self._send_json(conn, 200, self.controller.get_run(run_id))
                            return
                        if len(seg) == 2 and seg[1] == "resume" and method == "POST":
                            payload = json.loads(body_bytes.decode("utf-8"))
                            await self._send_json(
                                conn, 200, await self.controller.resume_run(run_id, payload)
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
                                    b"HTTP/1.1 200 OK\r\n"
                                    b"Content-Type: text/event-stream\r\n"
                                    b"Cache-Control: no-cache\r\n"
                                    b"Connection: close\r\n\r\n"
                                )
                                async for ev in self.controller.stream_run_events(run_id):
                                    await conn.send(
                                        f"id: {ev.get('seq', 0)}\n"
                                        f"event: trace\n"
                                        f"data: {canonical_json(ev)}\n\n".encode()
                                    )
                            return

                    await self._send_json(conn, 404, {"detail": f"Not found: {path}"})
                except StudioHttpError as exc:
                    await self._send_json(conn, exc.status_code, {"detail": exc.detail})
                except Exception as exc:  # noqa: BLE001
                    await self._send_json(conn, 400, {"detail": str(exc)})

        async with anyio.create_task_group() as bg_tg:
            bg_tg_box.append(bg_tg)
            try:
                await listener.serve(_handle_conn)
            finally:
                await listener.aclose()


def serve_studio(
    *,
    workspace_dir: str | Path = ".",
    host: str = "127.0.0.1",
    port: int = 8080,
    on_ready: Any | None = None,
) -> None:
    """Launch `harness ui`: prefers FastAPI + Uvicorn if installed, else built-in async server."""
    ctrl = StudioController(workspace_dir=workspace_dir)
    try:
        uvicorn = importlib.import_module("uvicorn")

        app = create_fastapi_app(ctrl)
        if on_ready is not None:
            on_ready(host, port)
        uvicorn.run(app, host=host, port=port)
        return
    except ImportError:
        pass

    server = StudioServer(ctrl)
    anyio.run(lambda: server.serve(host=host, port=port, on_ready=on_ready))


__all__ = [
    "AgentCreateRequest",
    "ProviderSaveRequest",
    "RunResumeRequest",
    "RunStartRequest",
    "SkillCreateRequest",
    "StudioController",
    "StudioHttpError",
    "StudioRunRecord",
    "StudioServer",
    "create_fastapi_app",
    "serve_studio",
]
