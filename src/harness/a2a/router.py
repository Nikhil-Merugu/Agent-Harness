"""A2A v1.0 registry, OAuth scope verification, traced message router, & typed agent client."""
from __future__ import annotations

import functools
import inspect
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import Any, TypeVar

import anyio

from harness.a2a.models import (
    A2AIntent,
    A2AMessage,
    A2ATaskRecord,
    A2ATaskState,
    AgentCard,
)
from harness.telemetry import extracted_context_scope, inject_w3c_headers, start_span

_T = TypeVar("_T")

A2AHandlerFn = Callable[[A2AMessage], Any]
TokenVerifierFn = Callable[[str], Iterable[str] | None]


class A2AAuthError(PermissionError):
    """Raised when an A2A message lacks valid credentials or required OAuth scopes."""


class A2ATimeoutError(TimeoutError):
    """Raised when an A2A delegated task exceeds `deadline_ms`."""


class A2ARouteNotFoundError(LookupError):
    """Raised when no registered agent matches the receiver ID or capability query."""


def _run_coro_sync(fn: Callable[[], Awaitable[_T]]) -> _T:
    async def _runner() -> _T:
        return await fn()

    try:
        return anyio.run(_runner)
    except RuntimeError:
        import asyncio
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, _runner()).result()


class _RegisteredAgent:
    def __init__(self, card: AgentCard, handler: A2AHandlerFn, max_retries: int = 0) -> None:
        self.card = card
        self.handler = handler
        self.max_retries = max(0, max_retries)


class A2AAgentClient:
    """Ergonomic sender handle exposing `await agent.delegate_task(...)` over `A2ARouter`."""

    def __init__(
        self,
        router: A2ARouter,
        *,
        agent_id: str,
        auth_token: str | None = None,
        default_deadline_ms: int | None = None,
    ) -> None:
        self.router = router
        self.agent_id = agent_id
        self.auth_token = auth_token
        self.default_deadline_ms = default_deadline_ms

    def fetch_agent_card(self, target_agent_id: str) -> AgentCard | None:
        return self.router.get_card(target_agent_id)

    def discover(
        self,
        *,
        intent: A2AIntent | None = None,
        skill_id: str | None = None,
        query: str = "",
    ) -> list[AgentCard]:
        return self.router.discover(intent=intent, skill_id=skill_id, query=query)

    async def delegate_task(
        self,
        receiver_agent_id: str,
        task_description: str,
        *,
        context: Mapping[str, Any] | None = None,
        deadline_ms: int | None = None,
        reply_to_message_id: str | None = None,
        skill_id: str | None = None,
        scopes: tuple[str, ...] = (),
        auth_token: str | None = None,
    ) -> A2ATaskRecord:
        msg = A2AMessage(
            sender_agent_id=self.agent_id,
            receiver_agent_id=receiver_agent_id,
            intent=A2AIntent.DELEGATE_TASK,
            task_description=task_description,
            context=dict(context or {}),
            deadline_ms=deadline_ms if deadline_ms is not None else self.default_deadline_ms,
            reply_to_message_id=reply_to_message_id,
            skill_id=skill_id,
            required_scopes=scopes,
            auth_token=auth_token if auth_token is not None else self.auth_token,
        )
        return await self.router.send(msg)

    async def request_info(
        self,
        receiver_agent_id: str,
        question: str,
        *,
        context: Mapping[str, Any] | None = None,
        deadline_ms: int | None = None,
        reply_to_message_id: str | None = None,
        auth_token: str | None = None,
    ) -> A2ATaskRecord:
        msg = A2AMessage(
            sender_agent_id=self.agent_id,
            receiver_agent_id=receiver_agent_id,
            intent=A2AIntent.REQUEST_INFO,
            task_description=question,
            context=dict(context or {}),
            deadline_ms=deadline_ms if deadline_ms is not None else self.default_deadline_ms,
            reply_to_message_id=reply_to_message_id,
            auth_token=auth_token if auth_token is not None else self.auth_token,
        )
        return await self.router.send(msg)

    async def send_async_result(
        self,
        receiver_agent_id: str,
        *,
        reply_to_message_id: str,
        result_summary: str = "async_result",
        context: Mapping[str, Any] | None = None,
        auth_token: str | None = None,
    ) -> A2ATaskRecord:
        msg = A2AMessage(
            sender_agent_id=self.agent_id,
            receiver_agent_id=receiver_agent_id,
            intent=A2AIntent.ASYNC_RESULT,
            task_description=result_summary,
            context=dict(context or {}),
            reply_to_message_id=reply_to_message_id,
            auth_token=auth_token if auth_token is not None else self.auth_token,
        )
        return await self.router.send(msg)

    def delegate_task_sync(
        self,
        receiver_agent_id: str,
        task_description: str,
        **kwargs: Any,
    ) -> A2ATaskRecord:
        return _run_coro_sync(
            functools.partial(self.delegate_task, receiver_agent_id, task_description, **kwargs)
        )


class A2ARouter:
    """Central A2A registry & dispatcher with OAuth scope checks, retries, timeouts, & tracing."""

    def __init__(
        self,
        *,
        token_verifier: TokenVerifierFn | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._agents: dict[str, _RegisteredAgent] = {}
        self._token_scopes: dict[str, set[str]] = {}
        self._custom_verifier = token_verifier
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._tasks: dict[str, A2ATaskRecord] = {}
        self._messages: dict[str, A2AMessage] = {}
        self._async_replies: dict[str, list[A2AMessage]] = {}

    def register_token(self, token: str, *, scopes: Iterable[str]) -> None:
        """Authorize a static/OAuth bearer token with explicit OAuth scopes."""
        self._token_scopes[token] = set(scopes)

    def register_agent(
        self,
        card: AgentCard,
        handler: A2AHandlerFn,
        *,
        max_retries: int = 0,
        replace: bool = False,
    ) -> AgentCard:
        """Register an A2A agent endpoint by `card.agent_id`."""
        if not replace and card.agent_id in self._agents:
            raise ValueError(f"Agent '{card.agent_id}' is already registered on A2ARouter")
        self._agents[card.agent_id] = _RegisteredAgent(card, handler, max_retries=max_retries)
        return card

    def get_card(self, agent_id: str) -> AgentCard | None:
        reg = self._agents.get(agent_id)
        return reg.card if reg is not None else None

    def list_cards(self) -> list[AgentCard]:
        return [self._agents[k].card for k in sorted(self._agents)]

    def discover(
        self,
        *,
        intent: A2AIntent | None = None,
        skill_id: str | None = None,
        query: str = "",
    ) -> list[AgentCard]:
        """Discover registered agents filtered by intent, skill ID, or capability description."""
        q = query.strip().lower()
        out: list[AgentCard] = []
        for card in self.list_cards():
            if intent is not None and intent not in card.available_intents:
                continue
            if skill_id is not None and not any(s.id == skill_id for s in card.skills):
                continue
            if q and q not in card.name.lower() and q not in card.description.lower() and not any(
                q in s.id.lower() or q in s.description.lower() for s in card.skills
            ):
                continue
            out.append(card)
        return out

    def get_well_known_card(self, agent_id: str | None = None) -> dict[str, Any]:
        """Return `/.well-known/agent-card.json` discovery payload for one agent or router card."""
        if agent_id is not None:
            card = self.get_card(agent_id)
            if card is None:
                raise A2ARouteNotFoundError(f"Unknown A2A agent '{agent_id}'")
            return card.well_known_dict()
        cards = self.list_cards()
        if len(cards) == 1:
            return cards[0].well_known_dict()
        return {
            "protocol_version": "1.0",
            "agent_id": "a2a-router",
            "name": "agent-harness-a2a-router",
            "description": "Agent2Agent (A2A) v1.0 multi-agent discovery card",
            "available_intents": [i.value for i in A2AIntent],
            "agents": [c.well_known_dict() for c in cards],
        }

    def client(
        self,
        agent_id: str,
        *,
        auth_token: str | None = None,
        default_deadline_ms: int | None = None,
    ) -> A2AAgentClient:
        """Create a typed `A2AAgentClient` handle bound to this router."""
        return A2AAgentClient(
            self,
            agent_id=agent_id,
            auth_token=auth_token,
            default_deadline_ms=default_deadline_ms,
        )

    def get_task(self, task_id: str) -> A2ATaskRecord | None:
        return self._tasks.get(task_id)

    def replies_for(self, message_id: str) -> list[A2AMessage]:
        return list(self._async_replies.get(message_id, ()))

    def _authorize(self, reg: _RegisteredAgent, msg: A2AMessage) -> None:
        needed: set[str] = set(reg.card.required_scopes) | set(msg.required_scopes)
        if msg.skill_id is not None:
            for sk in reg.card.skills:
                if sk.id == msg.skill_id:
                    needed.update(sk.required_scopes)
                    break

        requires_auth = reg.card.authentication.scheme != "none" or bool(needed)
        if not requires_auth:
            return
        if not msg.auth_token:
            raise A2AAuthError(
                f"Agent '{reg.card.agent_id}' requires auth_token with scopes {sorted(needed)}"
            )

        granted: set[str] | None = None
        if self._custom_verifier is not None:
            verified = self._custom_verifier(msg.auth_token)
            if verified is not None:
                granted = set(verified)
        elif msg.auth_token in self._token_scopes:
            granted = set(self._token_scopes[msg.auth_token])

        if granted is None:
            raise A2AAuthError(f"Invalid A2A auth_token for agent '{reg.card.agent_id}'")
        missing = sorted(needed - granted)
        if missing:
            raise A2AAuthError(
                f"Agent '{reg.card.agent_id}' denied: missing required scopes {missing}"
            )

    def _save_task(self, rec: A2ATaskRecord) -> A2ATaskRecord:
        self._tasks[rec.task_id] = rec
        return rec

    async def send(
        self,
        message: A2AMessage,
        *,
        retries: int | None = None,
    ) -> A2ATaskRecord:
        """Dispatch an `A2AMessage` cleanly across agent boundaries with tracing, auth, & retries."""
        reg = self._agents.get(message.receiver_agent_id)
        if reg is None:
            raise A2ARouteNotFoundError(
                f"No registered A2A agent '{message.receiver_agent_id}'"
            )

        now_ms = self._clock_ms()
        task_id = f"task_{uuid.uuid4().hex[:12]}"
        history: list[A2ATaskState] = [A2ATaskState.SUBMITTED]
        self._messages[message.message_id] = message
        if message.reply_to_message_id:
            self._async_replies.setdefault(message.reply_to_message_id, []).append(message)

        injected = inject_w3c_headers(dict(message.trace_headers))
        traced_msg = message.model_copy(update={"trace_headers": injected})

        with start_span(
            f"a2a.{message.intent.value}",
            component="a2a",
            kind="client",
            attributes={
                "a2a.task_id": task_id,
                "a2a.message_id": message.message_id,
                "a2a.sender": message.sender_agent_id,
                "a2a.receiver": message.receiver_agent_id,
                "a2a.intent": message.intent.value,
            },
        ) as span:
            if message.intent not in reg.card.available_intents:
                history.append(A2ATaskState.REJECTED)
                span.set_status("ERROR", f"Intent '{message.intent.value}' not supported")
                self._save_task(
                    A2ATaskRecord(
                        task_id=task_id,
                        message_id=message.message_id,
                        reply_to_message_id=message.reply_to_message_id,
                        sender_agent_id=message.sender_agent_id,
                        receiver_agent_id=message.receiver_agent_id,
                        intent=message.intent,
                        state=A2ATaskState.REJECTED,
                        error=f"Unsupported intent '{message.intent.value}'",
                        history=tuple(history),
                        created_at_ms=now_ms,
                        updated_at_ms=self._clock_ms(),
                    )
                )
                raise ValueError(
                    f"Agent '{reg.card.agent_id}' does not accept intent '{message.intent.value}'"
                )

            try:
                self._authorize(reg, traced_msg)
            except A2AAuthError as exc:
                history.append(A2ATaskState.REJECTED)
                span.set_status("ERROR", str(exc))
                self._save_task(
                    A2ATaskRecord(
                        task_id=task_id,
                        message_id=message.message_id,
                        reply_to_message_id=message.reply_to_message_id,
                        sender_agent_id=message.sender_agent_id,
                        receiver_agent_id=message.receiver_agent_id,
                        intent=message.intent,
                        state=A2ATaskState.REJECTED,
                        error=str(exc),
                        history=tuple(history),
                        created_at_ms=now_ms,
                        updated_at_ms=self._clock_ms(),
                    )
                )
                raise

            history.append(A2ATaskState.WORKING)
            self._save_task(
                A2ATaskRecord(
                    task_id=task_id,
                    message_id=message.message_id,
                    reply_to_message_id=message.reply_to_message_id,
                    sender_agent_id=message.sender_agent_id,
                    receiver_agent_id=message.receiver_agent_id,
                    intent=message.intent,
                    state=A2ATaskState.WORKING,
                    history=tuple(history),
                    created_at_ms=now_ms,
                    updated_at_ms=self._clock_ms(),
                )
            )

            max_retries = reg.max_retries if retries is None else max(0, retries)
            t0 = time.monotonic()
            attempts = 0
            last_exc: BaseException | None = None

            while attempts <= max_retries:
                attempts += 1
                try:
                    with (
                        extracted_context_scope(traced_msg.trace_headers),
                        start_span(
                            f"a2a.handle.{reg.card.agent_id}",
                            component="a2a",
                            kind="server",
                            attributes={"a2a.task_id": task_id, "attempt": attempts},
                        ),
                    ):
                        if traced_msg.deadline_ms is not None:
                            with anyio.fail_after(max(0.001, traced_msg.deadline_ms / 1000.0)):
                                raw_out = reg.handler(traced_msg)
                                out = await raw_out if inspect.isawaitable(raw_out) else raw_out
                        else:
                            raw_out = reg.handler(traced_msg)
                            out = await raw_out if inspect.isawaitable(raw_out) else raw_out

                    dt_ms = max(0.0, (time.monotonic() - t0) * 1000.0)
                    history.append(A2ATaskState.COMPLETED)
                    return self._save_task(
                        A2ATaskRecord(
                            task_id=task_id,
                            message_id=message.message_id,
                            reply_to_message_id=message.reply_to_message_id,
                            sender_agent_id=message.sender_agent_id,
                            receiver_agent_id=message.receiver_agent_id,
                            intent=message.intent,
                            state=A2ATaskState.COMPLETED,
                            output=out,
                            attempts=attempts,
                            latency_ms=round(dt_ms, 3),
                            history=tuple(history),
                            created_at_ms=now_ms,
                            updated_at_ms=self._clock_ms(),
                        )
                    )
                except TimeoutError as exc:
                    last_exc = exc
                    if attempts <= max_retries:
                        continue
                    dt_ms = max(0.0, (time.monotonic() - t0) * 1000.0)
                    history.append(A2ATaskState.FAILED)
                    span.set_status("ERROR", f"A2A deadline_ms={traced_msg.deadline_ms} exceeded")
                    self._save_task(
                        A2ATaskRecord(
                            task_id=task_id,
                            message_id=message.message_id,
                            reply_to_message_id=message.reply_to_message_id,
                            sender_agent_id=message.sender_agent_id,
                            receiver_agent_id=message.receiver_agent_id,
                            intent=message.intent,
                            state=A2ATaskState.FAILED,
                            error=f"Deadline exceeded ({traced_msg.deadline_ms}ms)",
                            attempts=attempts,
                            latency_ms=round(dt_ms, 3),
                            history=tuple(history),
                            created_at_ms=now_ms,
                            updated_at_ms=self._clock_ms(),
                        )
                    )
                    raise A2ATimeoutError(
                        f"A2A task to '{reg.card.agent_id}' exceeded deadline_ms={traced_msg.deadline_ms}"
                    ) from exc
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if attempts <= max_retries:
                        continue
                    dt_ms = max(0.0, (time.monotonic() - t0) * 1000.0)
                    history.append(A2ATaskState.FAILED)
                    span.set_status("ERROR", str(exc))
                    return self._save_task(
                        A2ATaskRecord(
                            task_id=task_id,
                            message_id=message.message_id,
                            reply_to_message_id=message.reply_to_message_id,
                            sender_agent_id=message.sender_agent_id,
                            receiver_agent_id=message.receiver_agent_id,
                            intent=message.intent,
                            state=A2ATaskState.FAILED,
                            error=str(exc),
                            attempts=attempts,
                            latency_ms=round(dt_ms, 3),
                            history=tuple(history),
                            created_at_ms=now_ms,
                            updated_at_ms=self._clock_ms(),
                        )
                    )

            assert last_exc is not None
            raise last_exc


__all__ = [
    "A2AAgentClient",
    "A2AAuthError",
    "A2AHandlerFn",
    "A2ARouteNotFoundError",
    "A2ARouter",
    "A2ATimeoutError",
    "TokenVerifierFn",
]
