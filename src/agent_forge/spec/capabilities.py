"""What each provider supports, checked when a spec is validated.

Kept free of SDK imports so `forge validate` works without any provider installed.
Adapters declare the same values; a unit test keeps both in sync.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

Provider = Literal["anthropic", "gemini-vertex", "deepseek-vertex", "ollama", "fake"]
PROVIDERS: tuple[str, ...] = get_args(Provider)


@dataclass(frozen=True)
class Capabilities:
    tools: bool
    caching: bool
    thinking: bool


CAPABILITIES: dict[str, Capabilities] = {
    "anthropic": Capabilities(tools=True, caching=True, thinking=True),
    "gemini-vertex": Capabilities(tools=True, caching=True, thinking=True),
    # Tool calling on DeepSeek MaaS is unverified until the week-3 spike: stay conservative.
    "deepseek-vertex": Capabilities(tools=False, caching=False, thinking=True),
    "ollama": Capabilities(tools=True, caching=False, thinking=True),
    "fake": Capabilities(tools=True, caching=True, thinking=False),
}

# Data policy: the hosted DeepSeek API is never allowed. DeepSeek runs only on
# Vertex MaaS or a local Ollama.
BLOCKED_HOSTS: frozenset[str] = frozenset({"api.deepseek.com"})
