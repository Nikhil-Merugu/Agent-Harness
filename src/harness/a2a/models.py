"""Agent2Agent (A2A) v1.0 protocol models: Agent Card, Task lifecycle, and A2A Messages."""
from __future__ import annotations

import uuid
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field

from harness.core.models import Frozen, Identifier, NonNegativeInt


class A2AIntent(StrEnum):
    """Standard A2A coordination message intents."""

    DELEGATE_TASK = "delegate_task"
    REQUEST_INFO = "request_info"
    ASYNC_RESULT = "async_result"


class A2ATaskState(StrEnum):
    """Explicit A2A v1.0 Task lifecycle states."""

    SUBMITTED = "submitted"
    WORKING = "working"
    INPUT_REQUIRED = "input_required"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    REJECTED = "rejected"


class AuthSchemeConfig(Frozen):
    """Authentication & OAuth scope metadata advertised in an Agent Card."""

    scheme: Literal["none", "bearer", "oauth2", "api_key"] = "none"
    issuer: str | None = None
    scopes_supported: tuple[str, ...] = ()


class AgentSkillCard(Frozen):
    """Granular capability entry inside an A2A Agent Card with OAuth scope requirements."""

    id: Identifier
    name: str
    description: str = ""
    intents: tuple[A2AIntent, ...] = (A2AIntent.DELEGATE_TASK,)
    required_scopes: tuple[str, ...] = ()


class AgentCard(Frozen):
    """A2A discovery document served at `/.well-known/agent-card.json`."""

    protocol_version: str = "1.0"
    agent_id: Identifier
    name: str
    description: str = ""
    url: str = "http://localhost:8080/a2a"
    version: str = "1.0.0"
    available_intents: tuple[A2AIntent, ...] = (
        A2AIntent.DELEGATE_TASK,
        A2AIntent.REQUEST_INFO,
        A2AIntent.ASYNC_RESULT,
    )
    required_scopes: tuple[str, ...] = ()
    authentication: AuthSchemeConfig = Field(default_factory=AuthSchemeConfig)
    capabilities: dict[str, Any] = Field(
        default_factory=lambda: {"streaming": False, "async_results": True}
    )
    skills: tuple[AgentSkillCard, ...] = ()
    default_input_modes: tuple[str, ...] = ("application/json", "text/plain")
    default_output_modes: tuple[str, ...] = ("application/json", "text/plain")

    def well_known_dict(self) -> dict[str, Any]:
        """Serialize as canonical `/.well-known/agent-card.json` discovery payload."""
        return self.model_dump(mode="json")


class A2AMessage(Frozen):
    """Structured cross-agent A2A message carrying intent, shared context, deadline, & auth."""

    message_id: str = Field(default_factory=lambda: f"msg_{uuid.uuid4().hex[:12]}")
    sender_agent_id: Identifier
    receiver_agent_id: Identifier
    intent: A2AIntent = A2AIntent.DELEGATE_TASK
    task_description: str
    context: dict[str, Any] = Field(default_factory=dict)
    deadline_ms: NonNegativeInt | None = None
    reply_to_message_id: str | None = None
    skill_id: str | None = None
    required_scopes: tuple[str, ...] = ()
    auth_token: str | None = None
    trace_headers: dict[str, str] = Field(default_factory=dict)


class A2ATaskRecord(Frozen):
    """Tracked A2A task state with lifecycle history, reply pointer, and execution output."""

    task_id: str
    message_id: str
    reply_to_message_id: str | None = None
    sender_agent_id: str
    receiver_agent_id: str
    intent: A2AIntent
    state: A2ATaskState
    output: Any = None
    error: str | None = None
    attempts: int = 1
    latency_ms: float = 0.0
    history: tuple[A2ATaskState, ...] = ()
    created_at_ms: int = 0
    updated_at_ms: int = 0


__all__ = [
    "A2AIntent",
    "A2AMessage",
    "A2ATaskRecord",
    "A2ATaskState",
    "AgentCard",
    "AgentSkillCard",
    "AuthSchemeConfig",
]
