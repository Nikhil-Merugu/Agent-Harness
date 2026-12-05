"""Declarative `SKILL.md` parser, registry, and dynamic `ToolRegistry` masking."""
from __future__ import annotations

import builtins
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import field_validator

from harness.context.mem0_adapter import MemoryType
from harness.core.models import Budgets, Frozen, Identifier

_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n(.*))?\Z", re.DOTALL)


class SkillFrontmatter(Frozen):
    """Strict YAML frontmatter schema for `SKILL.md` bundles."""

    name: Identifier
    description: str
    allowed_tools: tuple[Identifier, ...] = ()
    memory_scopes: tuple[MemoryType, ...] = ()
    budget_override: Budgets | None = None
    taint_policy: Literal["strict", "allow_drafts", "inherit"] = "strict"

    @field_validator("budget_override", mode="before")
    @classmethod
    def _coerce_budget_override(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return Budgets.model_validate(value)
        return value


class SkillDefinition(Frozen):
    """Parsed `SKILL.md` bundle combining typed frontmatter and Markdown instructions."""

    name: Identifier
    description: str
    allowed_tools: tuple[Identifier, ...] = ()
    memory_scopes: tuple[MemoryType, ...] = ()
    budget_override: Budgets | None = None
    taint_policy: Literal["strict", "allow_drafts", "inherit"] = "strict"
    instructions: str = ""
    source_path: str | None = None

    def permits_tool(self, tool_name: str) -> bool:
        return tool_name in set(self.allowed_tools)

    def permits_memory_type(self, memory_type: MemoryType | str) -> bool:
        if not self.memory_scopes:
            return True
        return MemoryType(memory_type) in set(self.memory_scopes)


def parse_skill_markdown(
    raw_text: str,
    *,
    source_path: str | Path | None = None,
) -> SkillDefinition:
    """Parse a `SKILL.md` document (YAML frontmatter + Markdown body)."""
    match = _FRONTMATTER_RE.match(raw_text)
    if match is None:
        raise ValueError(
            "SKILL.md must begin with YAML frontmatter enclosed by `---` delimiters"
        )
    yaml_raw = match.group(1)
    body = (match.group(2) or "").strip()
    loaded = yaml.safe_load(yaml_raw)
    if not isinstance(loaded, dict):
        raise TypeError("SKILL.md YAML frontmatter must parse to a mapping")

    fm = SkillFrontmatter.model_validate(loaded)
    return SkillDefinition(
        name=fm.name,
        description=fm.description,
        allowed_tools=fm.allowed_tools,
        memory_scopes=fm.memory_scopes,
        budget_override=fm.budget_override,
        taint_policy=fm.taint_policy,
        instructions=body,
        source_path=str(source_path) if source_path is not None else None,
    )


def load_skill_file(path: str | Path) -> SkillDefinition:
    """Load and validate a single `SKILL.md` file from disk."""
    p = Path(path)
    return parse_skill_markdown(p.read_text(encoding="utf-8"), source_path=p)


def builtin_default_skills() -> list[SkillDefinition]:
    """Built-in starter skills so every tool category has an explicit skill contract."""
    return [
        SkillDefinition(
            name="sql-analyst",
            description="Read-only analytical querying over SQL/DuckDB connectors.",
            allowed_tools=("inspect_schema", "query_sql"),
            memory_scopes=(MemoryType.DOMAIN_FACT,),
            taint_policy="strict",
            instructions=(
                "Inspect table schemas first, then issue read-only SELECT queries with bounded rows. "
                "Never attempt DDL/DML mutations."
            ),
        ),
        SkillDefinition(
            name="workspace-researcher",
            description="Read workspace files and synthesize findings into ./drafts/.",
            allowed_tools=("list_dir", "read_file", "search_text", "write_draft"),
            memory_scopes=(MemoryType.DOMAIN_FACT, MemoryType.USER_PREFERENCE),
            taint_policy="allow_drafts",
            instructions=(
                "Stay inside the workspace root, gather facts with read/search tools, and write summaries "
                "exclusively under ./drafts/."
            ),
        ),
        SkillDefinition(
            name="refund-operator",
            description="Verify user identity, inspect order totals, and process bounded refunds.",
            allowed_tools=("verify_user", "lookup_order", "refund"),
            memory_scopes=(MemoryType.DOMAIN_FACT, MemoryType.FAILURE_LESSON),
            taint_policy="strict",
            instructions=(
                "Always call verify_user and lookup_order before refund, and keep amounts <= order_total."
            ),
        ),
        SkillDefinition(
            name="coordinator",
            description="Plan multi-step workflows and delegate focused slices to bounded sub-agents.",
            allowed_tools=("spawn_agent", "verify_user", "lookup_order", "write_draft"),
            memory_scopes=(
                MemoryType.USER_PREFERENCE,
                MemoryType.DOMAIN_FACT,
                MemoryType.FAILURE_LESSON,
            ),
            taint_policy="allow_drafts",
            instructions=(
                "Delegate specialized work to sub-agents with explicit skill_name contracts and "
                "verify final outputs before finishing."
            ),
        ),
    ]


class SkillRegistry:
    """Catalog of declarative `SKILL.md` bundles."""

    def __init__(self, initial: builtins.list[SkillDefinition] | None = None) -> None:
        self._skills: dict[str, SkillDefinition] = {}
        for item in initial or ():
            self.register(item)

    @classmethod
    def with_defaults(cls) -> SkillRegistry:
        return cls(initial=builtin_default_skills())

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        *,
        include_defaults: bool = False,
    ) -> SkillRegistry:
        reg = cls.with_defaults() if include_defaults else cls()
        root = Path(directory)
        if not root.exists():
            return reg
        candidates = sorted(
            {
                *root.rglob("SKILL.md"),
                *root.rglob("*.skill.md"),
            }
        )
        for skill_path in candidates:
            if skill_path.is_file():
                skill = load_skill_file(skill_path)
                reg.register(skill, replace=True)
        return reg

    def register(self, skill: SkillDefinition, *, replace: bool = False) -> SkillDefinition:
        if not replace and skill.name in self._skills:
            raise ValueError(f"Skill '{skill.name}' is already registered")
        self._skills[skill.name] = skill
        return skill

    def get(self, name: str) -> SkillDefinition | None:
        return self._skills.get(name)

    def require(self, name: str) -> SkillDefinition:
        skill = self._skills.get(name)
        if skill is None:
            raise KeyError(f"Skill '{name}' is not registered")
        return skill

    def list(self) -> builtins.list[SkillDefinition]:
        return [self._skills[k] for k in sorted(self._skills)]

    def to_markdown(self, name: str) -> str:
        """Serialize a skill definition back into canonical `SKILL.md` text."""
        skill = self.require(name)
        fm: dict[str, Any] = {
            "name": skill.name,
            "description": skill.description,
            "allowed_tools": list(skill.allowed_tools),
            "memory_scopes": [m.value for m in skill.memory_scopes],
            "taint_policy": skill.taint_policy,
        }
        if skill.budget_override is not None:
            fm["budget_override"] = skill.budget_override.model_dump(mode="json")
        yaml_text = yaml.safe_dump(fm, sort_keys=False).strip()
        body = f"\n{skill.instructions.strip()}\n" if skill.instructions.strip() else "\n"
        return f"---\n{yaml_text}\n---\n{body}"

    def __contains__(self, name: str) -> bool:
        return name in self._skills


__all__ = [
    "SkillDefinition",
    "SkillFrontmatter",
    "SkillRegistry",
    "builtin_default_skills",
    "load_skill_file",
    "parse_skill_markdown",
]
