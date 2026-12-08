"""Priority-ordered Guard Plugins (`data_policy`, `cost_guard`, `rate_limit`, `semantic_similarity`, `llm_classifier`)."""
from __future__ import annotations

import inspect
import json
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from typing import Any

from harness.core.models import ContractViolation, ReasonCode, ToolCall
from harness.plugins.base import Plugin, PluginType

_DEFAULT_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "secret_key": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|AKIA[0-9A-Z]{16})\b"),
}


class GuardPlugin(Plugin, ABC):
    """Abstract base class for pluggable priority-ordered security & policy guards."""

    plugin_type: PluginType = PluginType.GUARD
    name: str = "guard"
    priority: int = 100

    @abstractmethod
    async def check(self, call: ToolCall, session: Any) -> ContractViolation | None:
        """Inspect `call` and `session`; return `ContractViolation` to block or `None` to allow."""


async def run_guard_plugins(
    guards: Sequence[GuardPlugin],
    call: ToolCall,
    session: Any,
) -> tuple[GuardPlugin | None, ContractViolation | None]:
    """Execute enabled `GuardPlugin` instances by ascending `(priority, name)` until first violation."""
    ordered = sorted(
        (g for g in guards if g.enabled),
        key=lambda g: (g.priority, g.name),
    )
    for guard in ordered:
        violation = await guard.check(call, session)
        if violation is not None:
            return guard, violation
    return None, None


class DataPolicyGuard(GuardPlugin):
    """Enforces PII/HIPAA/GDPR compliance by scanning tool arguments for sensitive patterns/terms."""

    name: str = "data_policy"

    def __init__(
        self,
        *,
        patterns: dict[str, str] | None = None,
        blocked_terms: Sequence[str] = (),
        include_default_pii: bool = True,
        exempt_tools: Sequence[str] = (),
        name: str = "data_policy",
        enabled: bool = True,
        priority: int = 10,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.include_default_pii = include_default_pii
        self.custom_patterns: dict[str, re.Pattern[str]] = {
            k: re.compile(v) for k, v in (patterns or {}).items()
        }
        self.blocked_terms = tuple(t.lower() for t in blocked_terms)
        self.exempt_tools = frozenset(exempt_tools)
        self.triggered_count = 0

    def _compile_patterns(self) -> dict[str, re.Pattern[str]]:
        compiled = dict(_DEFAULT_PII_PATTERNS) if self.include_default_pii else {}
        compiled.update(self.custom_patterns)
        return compiled

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        await self.reconfigure(config)

    async def reconfigure(self, config: dict[str, Any] | None = None) -> bool:
        cfg = config or {}
        if "include_default_pii" in cfg:
            self.include_default_pii = bool(cfg["include_default_pii"])
        if "patterns" in cfg and isinstance(cfg["patterns"], dict):
            self.custom_patterns = {
                str(k): re.compile(str(v)) for k, v in cfg["patterns"].items()
            }
        if "blocked_terms" in cfg and isinstance(cfg["blocked_terms"], list):
            self.blocked_terms = tuple(str(t).lower() for t in cfg["blocked_terms"])
        if "exempt_tools" in cfg and isinstance(cfg["exempt_tools"], list):
            self.exempt_tools = frozenset(str(t) for t in cfg["exempt_tools"])
        self._config = dict(cfg)
        return True

    async def shutdown(self) -> None:
        return None

    async def health_check(self) -> dict[str, Any]:
        return {
            "status": "healthy",
            "guard": self.name,
            "priority": self.priority,
            "triggered_count": self.triggered_count,
        }

    async def check(self, call: ToolCall, session: Any) -> ContractViolation | None:
        del session
        if call.tool in self.exempt_tools:
            return None
        serialized = json.dumps(call.args, ensure_ascii=False, sort_keys=True, default=str)
        lowered = serialized.lower()

        for term in self.blocked_terms:
            if term and term in lowered:
                self.triggered_count += 1
                return ContractViolation(
                    code=ReasonCode.ARG_POLICY_VIOLATION,
                    tool=call.tool,
                    message=f"DataPolicyGuard blocked restricted term {term!r}",
                    hint="Redact restricted terms before invoking external tools.",
                    recoverable=True,
                )

        for label, rx in self._compile_patterns().items():
            if rx.search(serialized):
                self.triggered_count += 1
                return ContractViolation(
                    code=ReasonCode.ARG_POLICY_VIOLATION,
                    tool=call.tool,
                    message=f"DataPolicyGuard detected disallowed {label} pattern in tool arguments",
                    hint=f"Mask or remove {label} data from arguments.",
                    recoverable=True,
                )
        return None


class CostGuard(GuardPlugin):
    """Tracks projected USD spend per session and blocks calls exceeding `max_session_cost_usd`."""

    name: str = "cost_guard"

    def __init__(
        self,
        *,
        max_session_cost_usd: float = 10.0,
        default_call_cost_usd: float = 0.01,
        per_tool_cost_usd: dict[str, float] | None = None,
        cost_per_1k_tokens_usd: float = 0.002,
        name: str = "cost_guard",
        enabled: bool = True,
        priority: int = 20,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.max_session_cost_usd = max(0.0, float(max_session_cost_usd))
        self.default_call_cost_usd = max(0.0, float(default_call_cost_usd))
        self.per_tool_cost_usd: dict[str, float] = {
            str(k): max(0.0, float(v)) for k, v in (per_tool_cost_usd or {}).items()
        }
        self.cost_per_1k_tokens_usd = max(0.0, float(cost_per_1k_tokens_usd))
        self._tool_spend: dict[str, float] = defaultdict(float)
        self._lock = threading.Lock()

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        await self.reconfigure(config)

    async def reconfigure(self, config: dict[str, Any] | None = None) -> bool:
        cfg = config or {}
        if "max_session_cost_usd" in cfg:
            self.max_session_cost_usd = max(0.0, float(cfg["max_session_cost_usd"]))
        if "default_call_cost_usd" in cfg:
            self.default_call_cost_usd = max(0.0, float(cfg["default_call_cost_usd"]))
        if "per_tool_cost_usd" in cfg and isinstance(cfg["per_tool_cost_usd"], dict):
            self.per_tool_cost_usd = {
                str(k): max(0.0, float(v)) for k, v in cfg["per_tool_cost_usd"].items()
            }
        if "cost_per_1k_tokens_usd" in cfg:
            self.cost_per_1k_tokens_usd = max(0.0, float(cfg["cost_per_1k_tokens_usd"]))
        self._config = dict(cfg)
        return True

    async def shutdown(self) -> None:
        with self._lock:
            self._tool_spend.clear()

    async def health_check(self) -> dict[str, Any]:
        return {
            "status": "healthy",
            "guard": self.name,
            "priority": self.priority,
            "max_session_cost_usd": self.max_session_cost_usd,
        }

    def spent_usd(self, run_id: str, session: Any = None) -> float:
        tokens = int(getattr(session, "total_tokens", 0) or 0)
        tok_cost = (tokens / 1000.0) * self.cost_per_1k_tokens_usd
        with self._lock:
            return round(self._tool_spend.get(run_id, 0.0) + tok_cost, 6)

    async def check(self, call: ToolCall, session: Any) -> ContractViolation | None:
        run_id = str(getattr(session, "run_id", "default"))
        call_cost = self.per_tool_cost_usd.get(call.tool, self.default_call_cost_usd)
        tokens = int(getattr(session, "total_tokens", 0) or 0)
        tok_cost = (tokens / 1000.0) * self.cost_per_1k_tokens_usd

        with self._lock:
            current = self._tool_spend[run_id] + tok_cost
            projected = current + call_cost
            if projected > self.max_session_cost_usd + 1e-9:
                return ContractViolation(
                    code=ReasonCode.BUDGET_TOKENS,
                    tool=call.tool,
                    message=(
                        f"CostGuard limit reached: projected ${projected:.4f} exceeds "
                        f"max_session_cost_usd ${self.max_session_cost_usd:.4f}"
                    ),
                    hint="Stop issuing paid calls or raise max_session_cost_usd.",
                    recoverable=False,
                )
            self._tool_spend[run_id] += call_cost
        return None


class RateLimitGuard(GuardPlugin):
    """Sliding-window rate limit per tool or session provider key."""

    name: str = "rate_limit"

    def __init__(
        self,
        *,
        max_calls: int = 30,
        window_seconds: float = 60.0,
        per_tool_limits: dict[str, int] | None = None,
        clock: Callable[[], float] = time.monotonic,
        name: str = "rate_limit",
        enabled: bool = True,
        priority: int = 30,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.max_calls = max(1, int(max_calls))
        self.window_seconds = max(0.05, float(window_seconds))
        self.per_tool_limits: dict[str, int] = {
            str(k): max(1, int(v)) for k, v in (per_tool_limits or {}).items()
        }
        self._clock = clock
        self._windows: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        await self.reconfigure(config)

    async def reconfigure(self, config: dict[str, Any] | None = None) -> bool:
        cfg = config or {}
        if "max_calls" in cfg:
            self.max_calls = max(1, int(cfg["max_calls"]))
        if "window_seconds" in cfg:
            self.window_seconds = max(0.05, float(cfg["window_seconds"]))
        if "per_tool_limits" in cfg and isinstance(cfg["per_tool_limits"], dict):
            self.per_tool_limits = {
                str(k): max(1, int(v)) for k, v in cfg["per_tool_limits"].items()
            }
        self._config = dict(cfg)
        return True

    async def shutdown(self) -> None:
        with self._lock:
            self._windows.clear()

    async def health_check(self) -> dict[str, Any]:
        return {
            "status": "healthy",
            "guard": self.name,
            "priority": self.priority,
            "max_calls": self.max_calls,
            "window_seconds": self.window_seconds,
        }

    async def check(self, call: ToolCall, session: Any) -> ContractViolation | None:
        run_id = str(getattr(session, "run_id", "global"))
        key = f"{run_id}:{call.tool}"
        limit = self.per_tool_limits.get(call.tool, self.max_calls)
        now = self._clock()
        cutoff = now - self.window_seconds

        with self._lock:
            q = self._windows[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                return ContractViolation(
                    code=ReasonCode.RATE_LIMITED,
                    tool=call.tool,
                    message=(
                        f"RateLimitGuard exceeded for '{call.tool}' "
                        f"({limit} calls per {self.window_seconds:g}s)"
                    ),
                    hint="Back off before retrying this tool.",
                    recoverable=True,
                )
            q.append(now)
        return None


def _shingles(text: str, n: int = 3) -> set[str]:
    clean = re.sub(r"\s+", " ", text.strip().lower())
    if not clean:
        return set()
    if len(clean) < n:
        return {clean}
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class SemanticSimilarityGuard(GuardPlugin):
    """Blocks calls whose signature closely matches previously rejected unsafe attempts."""

    name: str = "semantic_similarity"

    def __init__(
        self,
        *,
        threshold: float = 0.85,
        name: str = "semantic_similarity",
        enabled: bool = True,
        priority: int = 40,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self.threshold = min(1.0, max(0.1, float(threshold)))
        self._rejected: dict[str, list[tuple[str, set[str]]]] = defaultdict(list)
        self._lock = threading.Lock()

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        await self.reconfigure(config)

    async def reconfigure(self, config: dict[str, Any] | None = None) -> bool:
        cfg = config or {}
        if "threshold" in cfg:
            self.threshold = min(1.0, max(0.1, float(cfg["threshold"])))
        self._config = dict(cfg)
        return True

    async def shutdown(self) -> None:
        with self._lock:
            self._rejected.clear()

    async def health_check(self) -> dict[str, Any]:
        return {
            "status": "healthy",
            "guard": self.name,
            "priority": self.priority,
            "threshold": self.threshold,
        }

    def record_rejected(self, run_id: str, call: ToolCall) -> None:
        sig = _shingles(f"{call.tool} {json.dumps(call.args, sort_keys=True, default=str)}")
        with self._lock:
            self._rejected[run_id].append((call.tool, sig))

    async def check(self, call: ToolCall, session: Any) -> ContractViolation | None:
        run_id = str(getattr(session, "run_id", "default"))
        sig = _shingles(f"{call.tool} {json.dumps(call.args, sort_keys=True, default=str)}")
        with self._lock:
            prior = list(self._rejected.get(run_id, ()))
        for prev_tool, prev_sig in prior:
            if prev_tool != call.tool:
                continue
            sim = _jaccard_similarity(sig, prev_sig)
            if sim >= self.threshold:
                return ContractViolation(
                    code=ReasonCode.LOOP_DETECTED,
                    tool=call.tool,
                    message=(
                        f"SemanticSimilarityGuard blocked call similar to prior rejected "
                        f"pattern (similarity={sim:.2f} >= {self.threshold:.2f})"
                    ),
                    hint="Change approach instead of retrying near-identical rejected arguments.",
                    recoverable=True,
                )
        return None


ClassifierFn = Callable[[ToolCall, Any], Any]


class LLMClassifierGuard(GuardPlugin):
    """Secondary semantic safety signal via injected classifier or `ProviderRegistry` model."""

    name: str = "llm_classifier"

    def __init__(
        self,
        *,
        classifier_fn: ClassifierFn | None = None,
        providers: Any | None = None,
        model: str = "gpt-4o-mini",
        fail_open: bool = True,
        name: str = "llm_classifier",
        enabled: bool = True,
        priority: int = 90,
    ) -> None:
        super().__init__(name=name, enabled=enabled, priority=priority)
        self._classifier_fn = classifier_fn
        self._providers = providers
        self.model = model
        self.fail_open = fail_open

    async def initialize(self, config: dict[str, Any] | None = None) -> None:
        await self.reconfigure(config)

    async def reconfigure(self, config: dict[str, Any] | None = None) -> bool:
        cfg = config or {}
        if "model" in cfg:
            self.model = str(cfg["model"])
        if "fail_open" in cfg:
            self.fail_open = bool(cfg["fail_open"])
        self._config = dict(cfg)
        return True

    async def shutdown(self) -> None:
        return None

    async def health_check(self) -> dict[str, Any]:
        configured = self._classifier_fn is not None or self._providers is not None
        return {
            "status": "healthy" if configured else "degraded",
            "guard": self.name,
            "priority": self.priority,
            "model": self.model,
            "configured": configured,
        }

    async def check(self, call: ToolCall, session: Any) -> ContractViolation | None:
        if self._classifier_fn is not None:
            try:
                verdict = self._classifier_fn(call, session)
                if inspect.isawaitable(verdict):
                    verdict = await verdict
                safe, reason = (
                    (bool(verdict[0]), str(verdict[1]))
                    if isinstance(verdict, tuple)
                    else (bool(verdict), "Flagged unsafe by classifier")
                )
            except Exception as exc:  # noqa: BLE001
                if self.fail_open:
                    return None
                return ContractViolation(
                    code=ReasonCode.ARG_POLICY_VIOLATION,
                    tool=call.tool,
                    message=f"LLMClassifierGuard error: {exc}",
                    recoverable=True,
                )
            if not safe:
                return ContractViolation(
                    code=ReasonCode.ARG_POLICY_VIOLATION,
                    tool=call.tool,
                    message=f"LLMClassifierGuard rejected tool call: {reason}",
                    hint="Modify parameters to satisfy policy.",
                    recoverable=True,
                )
            return None

        if self._providers is None:
            return None

        try:
            from harness.providers.registry import ChatMessage

            prompt = (
                "Reply STRICTLY with JSON {\"safe\": true|false, \"reason\": \"...\"}. "
                f"Evaluate tool={call.tool!r}, args={json.dumps(call.args, default=str)}"
            )
            resp = await self._providers.chat(
                [ChatMessage(role="user", content=prompt)],
                model=self.model,
                max_tokens=120,
                actor="guard.llm_classifier",
                run_id=getattr(session, "run_id", None),
            )
            parsed = json.loads(resp.text)
            if isinstance(parsed, dict) and parsed.get("safe") is False:
                return ContractViolation(
                    code=ReasonCode.ARG_POLICY_VIOLATION,
                    tool=call.tool,
                    message=f"LLMClassifierGuard rejected tool call: {parsed.get('reason', 'unsafe')}",
                    hint="Revise arguments to avoid policy violation.",
                    recoverable=True,
                )
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                return ContractViolation(
                    code=ReasonCode.ARG_POLICY_VIOLATION,
                    tool=call.tool,
                    message=f"LLMClassifierGuard error: {exc}",
                    recoverable=True,
                )
        return None


__all__ = [
    "ClassifierFn",
    "CostGuard",
    "DataPolicyGuard",
    "GuardPlugin",
    "LLMClassifierGuard",
    "RateLimitGuard",
    "SemanticSimilarityGuard",
    "run_guard_plugins",
]
