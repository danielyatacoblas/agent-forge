"""Errors raised by Agent Forge. Every message is meant to be read by a human."""

from __future__ import annotations


class ForgeError(Exception):
    """Base class for Agent Forge errors."""


class SpecError(ForgeError):
    """An agent.yaml file is unreadable or invalid.

    ``issues`` holds one line per problem, each formatted ``location: message``.
    """

    def __init__(self, source: str, issues: list[str]) -> None:
        self.source = source
        self.issues = issues
        lines = "\n".join(f"  - {issue}" for issue in issues)
        super().__init__(f"{source}: invalid agent spec\n{lines}")


class ProviderError(ForgeError):
    """A model provider call failed after the SDK's own retries."""

    def __init__(
        self, provider: str, message: str, *, status: int | None = None, retryable: bool = False
    ) -> None:
        self.provider = provider
        self.status = status
        self.retryable = retryable
        prefix = f"{provider} error" + (f" ({status})" if status is not None else "")
        super().__init__(f"{prefix}: {message}")


class RunError(ForgeError):
    """The agent loop stopped for a reason the caller must handle (step cap, unsupported stop)."""
