"""Pydantic models for agent.yaml (spec version 1).

These models are the single source of truth: `schemas/agent.schema.json` is generated
from them (`forge schema`), and a test fails if the committed schema drifts.

The models check *structure*. Rules that depend on more than one field (provider
capabilities, data policy) live in `semantic_issues`, so their messages can point at
the exact field.
"""

from __future__ import annotations

import re
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_forge.spec.capabilities import BLOCKED_HOSTS, CAPABILITIES, Provider

NAME_PATTERN = r"^[a-z0-9][a-z0-9-]{0,62}$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CacheSpec(_Strict):
    """Prompt caching. Only valid when the provider supports it."""

    system: Literal["5m", "1h"] = Field(description="Cache lifetime for the system prompt.")


class ModelSpec(_Strict):
    provider: Provider = Field(description="Which adapter runs the agent.")
    id: str = Field(min_length=1, description="Model id as the provider names it.")
    max_tokens: int = Field(default=1024, ge=1, le=128_000)
    cache: CacheSpec | None = None
    vertex: bool = Field(
        default=False,
        description="anthropic only: call Claude through Vertex AI (AnthropicVertex) instead "
        "of the first-party API.",
    )


class PromptSpec(_Strict):
    system: str = Field(
        min_length=1,
        description=(
            "System prompt text, or a path to a file when the value starts with './' or "
            "'../' (resolved relative to the agent.yaml)."
        ),
    )


class McpServerSpec(_Strict):
    """An MCP server: either a local process (stdio) or a streamable HTTP endpoint."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        json_schema_extra={"oneOf": [{"required": ["command"]}, {"required": ["url"]}]},
    )

    command: str | None = Field(default=None, min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = Field(default=None, pattern=r"^https?://")

    @model_validator(mode="after")
    def _one_transport(self) -> McpServerSpec:
        if (self.command is None) == (self.url is None):
            raise ValueError("set exactly one of 'command' (stdio) or 'url' (HTTP)")
        if self.url is not None and (self.args or self.env):
            raise ValueError("'args' and 'env' only apply to 'command' (stdio) servers")
        return self


class ToolSpec(_Strict):
    mcp: McpServerSpec


class MemorySpec(_Strict):
    type: Literal["none", "window", "summary"] = Field(
        default="window",
        description="none: no history. window: last max_turns turns. summary: window plus a "
        "model-written summary of older turns.",
    )
    max_turns: int = Field(default=10, ge=1, le=1000)


class GuardrailsSpec(_Strict):
    max_steps: int = Field(default=8, ge=1, le=100, description="Model calls per run.")
    max_usd_per_run: float | None = Field(default=None, gt=0)
    allow_hosts: list[str] = Field(default_factory=list)
    require_approval: list[str] = Field(
        default_factory=list, description="Tool names that need a human yes before running."
    )
    tool_output_max_chars: int = Field(default=20_000, ge=100)
    max_output_chars: int | None = Field(default=None, ge=1)
    deny_patterns: list[str] = Field(
        default_factory=list, description="Regexes the final answer must not match."
    )


class JudgeSpec(_Strict):
    provider: Provider
    id: str = Field(min_length=1)


class GateSpec(_Strict):
    pass_rate: float = Field(default=1.0, ge=0, le=1)
    max_usd: float | None = Field(default=None, gt=0)


class EvalsSpec(_Strict):
    cases: str = Field(min_length=1, description="Path to the eval cases file.")
    judge: JudgeSpec | None = None
    gate: GateSpec = Field(default_factory=GateSpec)


class AgentSpec(_Strict):
    """One agent, declared once, portable across providers."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        title="Agent Forge agent spec",
    )

    version: Literal[1] = Field(description="Spec version. Only 1 exists.")
    name: str = Field(pattern=NAME_PATTERN, description="Lowercase letters, digits and '-'.")
    description: str | None = None
    model: ModelSpec
    prompt: PromptSpec
    tools: list[ToolSpec] = Field(default_factory=list[ToolSpec])
    memory: MemorySpec = Field(default_factory=MemorySpec)
    guardrails: GuardrailsSpec = Field(default_factory=GuardrailsSpec)
    evals: EvalsSpec | None = None


def _host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def semantic_issues(spec: AgentSpec) -> list[str]:
    """Cross-field rules: provider capabilities and data policy. Empty list means valid."""
    issues: list[str] = []
    caps = CAPABILITIES[spec.model.provider]

    if spec.model.cache is not None and not caps.caching:
        issues.append(
            f"model.cache: provider '{spec.model.provider}' does not support prompt caching; "
            "remove 'cache' or pick another provider"
        )
    if spec.tools and not caps.tools:
        issues.append(
            f"tools: provider '{spec.model.provider}' does not support tool calling; "
            "remove 'tools' or pick another provider"
        )

    if spec.model.vertex and spec.model.provider != "anthropic":
        issues.append("model.vertex: only valid with provider 'anthropic'")
    for i, pattern in enumerate(spec.guardrails.deny_patterns):
        try:
            re.compile(pattern)
        except re.error as err:
            issues.append(f"guardrails.deny_patterns[{i}]: invalid regex: {err}")

    for i, host in enumerate(spec.guardrails.allow_hosts):
        if host.lower() in BLOCKED_HOSTS:
            issues.append(
                f"guardrails.allow_hosts[{i}]: host '{host}' is blocked by data policy "
                "(hosted DeepSeek API; use deepseek-vertex or ollama)"
            )
    for i, tool in enumerate(spec.tools):
        if tool.mcp.url is not None and _host(tool.mcp.url) in BLOCKED_HOSTS:
            issues.append(
                f"tools[{i}].mcp.url: host '{_host(tool.mcp.url)}' is blocked by data policy"
            )
    return issues
