"""The adapter contract every provider implements."""

from __future__ import annotations

from typing import Protocol

from agent_forge.spec.capabilities import Capabilities
from agent_forge.types import CompletionRequest, CompletionResponse


class ChatAdapter(Protocol):
    """One provider behind one method. Swap the adapter, keep the agent."""

    @property
    def provider(self) -> str: ...

    @property
    def capabilities(self) -> Capabilities: ...

    @property
    def endpoint_host(self) -> str | None:
        """Host that receives the prompt (checked against guardrails), None if offline."""
        ...

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Run one model call. Raises `ProviderError` on failure."""
        ...
