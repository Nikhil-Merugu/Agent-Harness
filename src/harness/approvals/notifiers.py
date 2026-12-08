"""Pluggable HITL checkpoint notification adapters (In-App, Webhook, Slack, Teams, Email)."""
from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, Protocol

from harness.approvals.models import ApprovalCheckpoint

NotifyDeliveryFn = Callable[[str, dict[str, Any]], Any]


class ApprovalNotifier(Protocol):
    """Adapter delivering rich approval checkpoints to external channels or Studio UI."""

    channel: str

    async def notify(
        self,
        checkpoint: ApprovalCheckpoint,
        *,
        escalated_to: str | None = None,
    ) -> dict[str, Any]: ...


def _base_payload(checkpoint: ApprovalCheckpoint, *, escalated_to: str | None = None) -> dict[str, Any]:
    return {
        "checkpoint_id": checkpoint.checkpoint_id,
        "agent_id": checkpoint.agent_id,
        "run_id": checkpoint.run_id,
        "reason": checkpoint.reason,
        "suggested_action": checkpoint.suggested_action,
        "pending_action": checkpoint.pending_action.model_dump(mode="json"),
        "alternatives": [a.model_dump(mode="json") for a in checkpoint.alternatives],
        "deadline_ms": checkpoint.deadline_ms,
        "escalated_to": escalated_to or checkpoint.escalation_target,
    }


async def _dispatch_sender(
    sender: NotifyDeliveryFn | None,
    target: str,
    payload: dict[str, Any],
) -> None:
    if sender is None:
        return
    res = sender(target, payload)
    if inspect.isawaitable(res):
        await res


class InAppNotifier:
    """Buffers formatted approval cards in-memory for Studio UI / API polling."""

    channel: str = "in_app"

    def __init__(self) -> None:
        self.deliveries: list[dict[str, Any]] = []

    async def notify(
        self,
        checkpoint: ApprovalCheckpoint,
        *,
        escalated_to: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "channel": self.channel,
            **_base_payload(checkpoint, escalated_to=escalated_to),
        }
        self.deliveries.append(payload)
        return payload


class WebhookNotifier:
    """Formats generic webhook JSON payloads with approve/edit/deny callback metadata."""

    channel: str = "webhook"

    def __init__(
        self,
        url: str,
        *,
        sender: NotifyDeliveryFn | None = None,
    ) -> None:
        self.url = url
        self._sender = sender
        self.deliveries: list[dict[str, Any]] = []

    async def notify(
        self,
        checkpoint: ApprovalCheckpoint,
        *,
        escalated_to: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "channel": self.channel,
            "url": self.url,
            **_base_payload(checkpoint, escalated_to=escalated_to),
        }
        await _dispatch_sender(self._sender, self.url, payload)
        self.deliveries.append(payload)
        return payload


class SlackNotifier:
    """Formats Slack Block Kit interactive approval message payloads."""

    channel: str = "slack"

    def __init__(
        self,
        webhook_url: str = "",
        *,
        slack_channel: str = "#approvals",
        sender: NotifyDeliveryFn | None = None,
    ) -> None:
        self.webhook_url = webhook_url
        self.slack_channel = slack_channel
        self._sender = sender
        self.deliveries: list[dict[str, Any]] = []

    async def notify(
        self,
        checkpoint: ApprovalCheckpoint,
        *,
        escalated_to: str | None = None,
    ) -> dict[str, Any]:
        actions = [
            {"text": choice.label, "action_id": choice.id, "decision": choice.decision}
            for choice in checkpoint.alternatives
        ] or [
            {"text": "Approve", "action_id": "approve", "decision": "approve"},
            {"text": "Edit Args", "action_id": "edit", "decision": "edit"},
            {"text": "Deny", "action_id": "deny", "decision": "deny"},
        ]
        blocks = [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": f"Approval Required: {checkpoint.pending_action.tool}"},
            },
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        f"*Agent:* `{checkpoint.agent_id}`\n"
                        f"*Reason:* {checkpoint.reason}\n"
                        f"*Args:* `{checkpoint.pending_action.args}`"
                        + (f"\n*Escalated To:* `{escalated_to}`" if escalated_to else "")
                    ),
                },
            },
            {"type": "actions", "elements": actions},
        ]
        payload = {
            "channel": self.slack_channel,
            "checkpoint_id": checkpoint.checkpoint_id,
            "blocks": blocks,
            "metadata": _base_payload(checkpoint, escalated_to=escalated_to),
        }
        await _dispatch_sender(self._sender, self.webhook_url or self.slack_channel, payload)
        self.deliveries.append(payload)
        return payload


class TeamsNotifier:
    """Formats Microsoft Teams Adaptive Card approval notification payloads."""

    channel: str = "teams"

    def __init__(
        self,
        webhook_url: str = "",
        *,
        sender: NotifyDeliveryFn | None = None,
    ) -> None:
        self.webhook_url = webhook_url
        self._sender = sender
        self.deliveries: list[dict[str, Any]] = []

    async def notify(
        self,
        checkpoint: ApprovalCheckpoint,
        *,
        escalated_to: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "type": "AdaptiveCard",
            "channel": self.channel,
            "title": f"Approval Required: {checkpoint.pending_action.tool}",
            "summary": checkpoint.reason,
            **_base_payload(checkpoint, escalated_to=escalated_to),
        }
        await _dispatch_sender(self._sender, self.webhook_url, payload)
        self.deliveries.append(payload)
        return payload


class EmailNotifier:
    """Formats email subject + structured text/HTML checkpoint payloads."""

    channel: str = "email"

    def __init__(
        self,
        recipients: tuple[str, ...] | list[str] = (),
        *,
        sender: NotifyDeliveryFn | None = None,
    ) -> None:
        self.recipients = tuple(recipients)
        self._sender = sender
        self.deliveries: list[dict[str, Any]] = []

    async def notify(
        self,
        checkpoint: ApprovalCheckpoint,
        *,
        escalated_to: str | None = None,
    ) -> dict[str, Any]:
        to_addr = escalated_to or (self.recipients[0] if self.recipients else "")
        subject = f"[Agent Approval] {checkpoint.pending_action.tool} ({checkpoint.checkpoint_id})"
        body = (
            f"Agent: {checkpoint.agent_id}\n"
            f"Run: {checkpoint.run_id}\n"
            f"Action: {checkpoint.pending_action.tool} {checkpoint.pending_action.args}\n"
            f"Reason: {checkpoint.reason}\n"
            f"Suggested: {checkpoint.suggested_action or 'None'}\n"
        )
        payload = {
            "channel": self.channel,
            "to": to_addr,
            "recipients": list(self.recipients),
            "subject": subject,
            "body": body,
            "metadata": _base_payload(checkpoint, escalated_to=escalated_to),
        }
        await _dispatch_sender(self._sender, to_addr, payload)
        self.deliveries.append(payload)
        return payload


__all__ = [
    "ApprovalNotifier",
    "EmailNotifier",
    "InAppNotifier",
    "SlackNotifier",
    "TeamsNotifier",
    "WebhookNotifier",
]
