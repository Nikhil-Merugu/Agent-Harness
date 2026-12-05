"""Deterministic 4-slot prompt compiler (`SystemPolicy -> ActiveSkill -> PinnedSessionState -> RollingTraceWindow`)."""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from harness.core.hashing import canonical_json
from harness.core.models import Budgets
from harness.providers.registry import ChatMessage
from harness.trace.events import (
    Event,
    GuardVerdict,
    MemoryRetrieved,
    ModelProposed,
    ToolFinished,
    ToolStarted,
)


def default_token_counter(text: str) -> int:
    """Deterministic cross-platform token approximation (~4 UTF-8 bytes per token)."""
    if not text:
        return 0
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


@dataclass(frozen=True)
class AssembledContext:
    """Compiled prompt messages plus exact truncation telemetry."""

    messages: tuple[ChatMessage, ...]
    system_policy: str
    active_skill: str
    pinned_state_json: str
    retrieved_memories: tuple[dict[str, Any], ...]
    total_tokens: int
    token_limit: int
    truncated_steps: tuple[int, ...]


def _format_memory_block(memories: Sequence[dict[str, Any]]) -> str:
    if not memories:
        return ""
    lines = ["[RETRIEVED MEMORIES]"]
    for item in memories:
        mtype = item.get("memory_type", "domain_fact")
        content = item.get("content", "")
        lines.append(f"- ({mtype}) {content}")
    return "\n".join(lines)


class ContextAssembler:
    """Deterministic 4-slot prompt compiler with 75% budget truncation."""

    def __init__(
        self,
        *,
        truncation_ratio: float = 0.75,
        token_counter: Callable[[str], int] = default_token_counter,
    ) -> None:
        if not 0.0 < truncation_ratio <= 1.0:
            raise ValueError(f"truncation_ratio must be in (0, 1], got {truncation_ratio}")
        self.truncation_ratio = truncation_ratio
        self._count_tokens = token_counter

    def _messages_tokens(self, msgs: Sequence[ChatMessage]) -> int:
        # Include tiny fixed per-message framing overhead so accounting stays monotonic.
        return sum(self._count_tokens(m.content) + 4 for m in msgs)

    def assemble(
        self,
        *,
        system_policy: str,
        active_skill: str = "",
        session_state: dict[str, Any] | None = None,
        events: Sequence[Event] = (),
        budgets: Budgets | None = None,
        user_goal: str = "",
    ) -> AssembledContext:
        resolved_budgets = budgets or Budgets()
        token_limit = max(1, int(resolved_budgets.max_tokens * self.truncation_ratio))

        # Extract MemoryRetrieved snapshots directly from trace events for replay determinism.
        memories: list[dict[str, Any]] = []
        seen_mem_keys: set[str] = set()
        for ev in events:
            if isinstance(ev, MemoryRetrieved):
                for item in ev.items:
                    sig = canonical_json(item)
                    if sig not in seen_mem_keys:
                        seen_mem_keys.add(sig)
                        memories.append(dict(item))

        # Slot 1: SystemPolicy
        slot1 = ChatMessage(role="system", content=system_policy.strip())

        # Slot 2: ActiveSkill (+ retrieved trace memory snapshots if present)
        skill_parts: list[str] = []
        if active_skill.strip():
            skill_parts.append(f"[ACTIVE SKILL]\n{active_skill.strip()}")
        mem_block = _format_memory_block(memories)
        if mem_block:
            skill_parts.append(mem_block)
        slot2 = (
            ChatMessage(role="system", content="\n\n".join(skill_parts))
            if skill_parts
            else None
        )

        # Slot 3: PinnedSessionState (immutable canonical JSON)
        pinned_json = canonical_json(session_state or {})
        slot3 = ChatMessage(
            role="system",
            content=f"[PINNED SESSION STATE]\n{pinned_json}",
        )

        # Slot 4: RollingTraceWindow built deterministically from trace events
        # Keep track of entries along with their source step so verbose tool outputs can truncate cleanly.
        window_entries: list[tuple[int | None, bool, ChatMessage]] = []
        if user_goal.strip():
            window_entries.append((None, False, ChatMessage(role="user", content=user_goal.strip())))

        started_tool_by_call: dict[str, str] = {}
        for ev in events:
            if isinstance(ev, ModelProposed):
                window_entries.append(
                    (ev.step, False, ChatMessage(role="assistant", content=ev.text))
                )
            elif isinstance(ev, ToolStarted):
                started_tool_by_call[ev.call.call_id] = ev.call.tool
                args_str = canonical_json(ev.call.args)
                window_entries.append(
                    (
                        ev.step,
                        False,
                        ChatMessage(
                            role="assistant",
                            content=f"[Step #{ev.step}] Call `{ev.call.tool}` args={args_str}",
                        ),
                    )
                )
            elif isinstance(ev, GuardVerdict):
                if ev.verdict.kind.value != "allow":
                    reason = ev.verdict.reason.value if ev.verdict.reason else "REJECTED"
                    window_entries.append(
                        (
                            ev.step,
                            False,
                            ChatMessage(
                                role="tool",
                                name=ev.guard,
                                tool_call_id=ev.call_id,
                                content=(
                                    f"[Step #{ev.step}] Guard `{ev.guard}` -> "
                                    f"{ev.verdict.kind.value} [{reason}]: {ev.verdict.message}"
                                ),
                            ),
                        )
                    )
            elif isinstance(ev, ToolFinished):
                tool_name = started_tool_by_call.get(ev.call_id, "tool")
                payload = (
                    ev.outcome.output
                    if ev.outcome.ok
                    else {"error": str(ev.outcome.error), "detail": ev.outcome.error_detail}
                )
                body = payload if isinstance(payload, str) else json.dumps(payload, sort_keys=True)
                window_entries.append(
                    (
                        ev.step,
                        True,
                        ChatMessage(
                            role="tool",
                            name=tool_name,
                            tool_call_id=ev.call_id,
                            content=f"[Step #{ev.step}] `{tool_name}` output={body}",
                        ),
                    )
                )

        def _compile_messages() -> list[ChatMessage]:
            pinned: list[ChatMessage] = [slot1]
            if slot2 is not None:
                pinned.append(slot2)
            pinned.append(slot3)
            return [*pinned, *(m for _, _, m in window_entries)]

        truncated_steps: list[int] = []
        compiled = _compile_messages()
        if self._messages_tokens(compiled) > token_limit:
            # Replace oldest verbose ToolFinished outputs first with `[Truncated: see trace step #N]`.
            for idx, (step_num, is_tool_out, msg) in enumerate(window_entries):
                if not is_tool_out or step_num is None:
                    continue
                marker = f"[Truncated: see trace step #{step_num}]"
                if msg.content == marker:
                    continue
                window_entries[idx] = (
                    step_num,
                    False,
                    ChatMessage(
                        role=msg.role,
                        name=msg.name,
                        tool_call_id=msg.tool_call_id,
                        content=marker,
                    ),
                )
                truncated_steps.append(step_num)
                compiled = _compile_messages()
                if self._messages_tokens(compiled) <= token_limit:
                    break

        total_tokens = self._messages_tokens(compiled)
        return AssembledContext(
            messages=tuple(compiled),
            system_policy=system_policy,
            active_skill=active_skill,
            pinned_state_json=pinned_json,
            retrieved_memories=tuple(memories),
            total_tokens=total_tokens,
            token_limit=token_limit,
            truncated_steps=tuple(truncated_steps),
        )
