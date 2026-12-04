"""Provider-neutral types shared by the runtime and every adapter.

Adapters translate these to and from each provider's SDK. Nothing outside
`agent_forge.adapters` should touch a provider SDK type.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant"]
StopReason = Literal["end_turn", "max_tokens", "tool_use", "refusal", "pause", "other"]


@dataclass(frozen=True)
class TextPart:
    text: str


@dataclass(frozen=True)
class ToolCall:
    """The model asks to run a tool. `arguments` is parsed JSON, never a raw string."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """Output of a tool, sent back to the model. Treated as untrusted data."""

    call_id: str
    content: str
    is_error: bool = False


Part = TextPart | ToolCall | ToolResult


@dataclass(frozen=True)
class Message:
    """One conversation turn.

    `raw` holds the provider's own content blocks for assistant turns. Adapters send it
    back unchanged on the next request (Claude requires thinking blocks to be replayed
    as received). It is only valid for the provider named in `raw_provider`.
    """

    role: Role
    parts: tuple[Part, ...]
    raw: tuple[dict[str, Any], ...] | None = None
    raw_provider: str | None = None

    @property
    def text(self) -> str:
        return "".join(p.text for p in self.parts if isinstance(p, TextPart))

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(p for p in self.parts if isinstance(p, ToolCall))

    @staticmethod
    def user(text: str) -> Message:
        return Message(role="user", parts=(TextPart(text),))


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
        )


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class CompletionRequest:
    model: str
    system: str
    messages: tuple[Message, ...]
    max_tokens: int = 1024
    tools: tuple[ToolDef, ...] = ()
    cache_system: Literal["5m", "1h"] | None = None


@dataclass(frozen=True)
class CompletionResponse:
    message: Message
    usage: Usage
    stop_reason: StopReason
    provider: str
    model: str
    raw_stop_reason: str | None = None
    request_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict[str, Any])
