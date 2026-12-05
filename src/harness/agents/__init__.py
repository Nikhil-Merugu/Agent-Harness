"""Sub-agent spawning, `AGENTS.md` registry, LLM agent loop, and Goal-Check verification."""
from harness.agents.goal_check import GoalCheckVerifier, build_goal_check
from harness.agents.spawner import (
    AgentDefinition,
    AgentFrontmatter,
    AgentRegistry,
    ChildRunnerFn,
    LLMAgentLoop,
    SubAgentSpawner,
    builtin_default_agents,
    carve_child_budgets,
    parse_agent_markdown,
)

__all__ = [
    "AgentDefinition",
    "AgentFrontmatter",
    "AgentRegistry",
    "ChildRunnerFn",
    "GoalCheckVerifier",
    "LLMAgentLoop",
    "SubAgentSpawner",
    "build_goal_check",
    "builtin_default_agents",
    "carve_child_budgets",
    "parse_agent_markdown",
]
