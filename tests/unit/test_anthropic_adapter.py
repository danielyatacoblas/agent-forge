"""Claude adapter against SDK-typed responses. No network: `create` is a stub."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types import Message as SdkMessage

from agent_forge.adapters.anthropic import AnthropicAdapter, parse_response
from agent_forge.errors import ProviderError
from agent_forge.types import (
    CompletionRequest,
    Message,
    TextPart,
    ToolCall,
    ToolDef,
    ToolResult,
    Usage,
)
from tests.conftest import FIXTURES


def _fixture(name: str) -> SdkMessage:
    data = json.loads((FIXTURES / "anthropic" / name).read_text(encoding="utf-8"))
    return SdkMessage.model_validate(data)


class StubCreate:
    """Records the keyword arguments of `messages.create` and returns a canned response."""

    def __init__(self, response: SdkMessage | None = None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> SdkMessage:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


def _request(**overrides: Any) -> CompletionRequest:
    base: dict[str, Any] = {
        "model": "claude-haiku-5-5",
        "system": "Be brief.",
        "messages": (Message.user("hola"),),
        "max_tokens": 512,
    }
    base.update(overrides)
    return CompletionRequest(**base)


def test_basic_request_shape() -> None:
    stub = StubCreate(_fixture("text_with_thinking.json"))
    AnthropicAdapter(create=stub).complete(_request())
    assert stub.calls == [
        {
            "model": "claude-haiku-5-5",
            "max_tokens": 512,
            "system": "Be brief.",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hola"}]}],
        }
    ]


@pytest.mark.parametrize(
    ("ttl", "expected"),
    [("1h", {"type": "ephemeral", "ttl": "1h"}), ("5m", {"type": "ephemeral"})],
)
def test_system_prompt_caching(ttl: Any, expected: dict[str, str]) -> None:
    params = AnthropicAdapter(create=StubCreate()).build_params(_request(cache_system=ttl))
    assert params["system"] == [{"type": "text", "text": "Be brief.", "cache_control": expected}]


def test_tools_are_mapped() -> None:
    tool = ToolDef(
        name="buscar_stock",
        description="Stock by SKU",
        input_schema={"type": "object", "properties": {"sku": {"type": "string"}}},
    )
    params = AnthropicAdapter(create=StubCreate()).build_params(_request(tools=(tool,)))
    assert params["tools"] == [
        {
            "name": "buscar_stock",
            "description": "Stock by SKU",
            "input_schema": {"type": "object", "properties": {"sku": {"type": "string"}}},
        }
    ]


def test_text_response_with_thinking_is_normalized() -> None:
    resp = AnthropicAdapter(create=StubCreate(_fixture("text_with_thinking.json"))).complete(
        _request()
    )
    assert resp.message.text == "Hola, ¿en qué te ayudo?"
    assert resp.stop_reason == "end_turn"
    assert resp.provider == "anthropic"
    assert resp.model == "claude-haiku-5-5"
    assert resp.usage == Usage(
        input_tokens=120, output_tokens=18, cache_write_tokens=900, cache_read_tokens=0
    )
    # The thinking block is not a visible part but is kept for replay.
    assert all(isinstance(p, TextPart) for p in resp.message.parts)
    assert resp.message.raw is not None
    assert resp.message.raw[0] == {"type": "thinking", "thinking": "", "signature": "sig-fixture"}


def test_assistant_turn_is_replayed_unchanged() -> None:
    first = parse_response(_fixture("text_with_thinking.json"))
    history = (Message.user("hola"), first.message, Message.user("¿y el martillo?"))
    params = AnthropicAdapter(create=StubCreate()).build_params(_request(messages=history))
    assert params["messages"][1] == {"role": "assistant", "content": list(first.message.raw or ())}


def test_foreign_raw_is_not_replayed() -> None:
    """Raw blocks from another provider are ignored; the neutral parts are sent."""
    msg = Message(
        role="assistant",
        parts=(TextPart("hi"),),
        raw=({"type": "something-else"},),
        raw_provider="gemini-vertex",
    )
    params = AnthropicAdapter(create=StubCreate()).build_params(
        _request(messages=(Message.user("a"), msg))
    )
    assert params["messages"][1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "hi"}],
    }


def test_tool_use_response_and_tool_result_mapping() -> None:
    resp = parse_response(_fixture("tool_use.json"))
    assert resp.stop_reason == "tool_use"
    assert resp.message.tool_calls == (
        ToolCall(id="toolu_01", name="buscar_stock", arguments={"sku": "MART-16"}),
    )
    assert resp.usage.cache_read_tokens == 900
    assert resp.usage.cache_write_tokens == 0  # missing field counts as zero

    user = Message(
        role="user",
        parts=(TextPart("listo"), ToolResult(call_id="toolu_01", content="12 unidades")),
    )
    params = AnthropicAdapter(create=StubCreate()).build_params(_request(messages=(user,)))
    assert params["messages"][0]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_01",
            "content": "12 unidades",
            "is_error": False,
        },
        {"type": "text", "text": "listo"},
    ]


def test_assistant_without_raw_builds_tool_use_blocks() -> None:
    msg = Message(role="assistant", parts=(ToolCall(id="t1", name="f", arguments={"a": 1}),))
    params = AnthropicAdapter(create=StubCreate()).build_params(
        _request(messages=(Message.user("x"), msg))
    )
    assert params["messages"][1]["content"] == [
        {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}
    ]


def test_refusal_is_reported_with_details() -> None:
    resp = parse_response(_fixture("refusal.json"))
    assert resp.stop_reason == "refusal"
    assert resp.message.text == ""
    assert resp.metadata["stop_details"]["type"] == "refusal"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("end_turn", "end_turn"),
        ("stop_sequence", "end_turn"),
        ("max_tokens", "max_tokens"),
        ("model_context_window_exceeded", "max_tokens"),
        ("pause_turn", "pause"),
        ("tool_use", "tool_use"),
        ("refusal", "refusal"),
    ],
)
def test_stop_reason_mapping(raw: str, expected: str) -> None:
    msg = _fixture("text_with_thinking.json").model_copy(update={"stop_reason": raw})
    assert parse_response(msg).stop_reason == expected


_REQ = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize(
    ("error", "status", "retryable"),
    [
        (
            anthropic.RateLimitError(
                "slow down", response=httpx2.Response(429, request=_REQ), body=None
            ),
            429,
            True,
        ),
        (
            anthropic.InternalServerError(
                "boom", response=httpx2.Response(500, request=_REQ), body=None
            ),
            500,
            True,
        ),
        (
            anthropic.BadRequestError(
                "bad model", response=httpx2.Response(400, request=_REQ), body=None
            ),
            400,
            False,
        ),
        (anthropic.APIConnectionError(request=_REQ), None, True),
    ],
)
def test_sdk_errors_become_provider_errors(
    error: Exception, status: int | None, retryable: bool
) -> None:
    adapter = AnthropicAdapter(create=StubCreate(error=error))
    with pytest.raises(ProviderError) as exc:
        adapter.complete(_request())
    assert exc.value.provider == "anthropic"
    assert exc.value.status == status
    assert exc.value.retryable is retryable


def test_capabilities() -> None:
    caps = AnthropicAdapter(create=StubCreate()).capabilities
    assert caps.tools
    assert caps.caching
    assert caps.thinking


def test_client_creation_failure_is_a_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_client(*_: Any, **__: Any) -> Any:
        raise anthropic.AnthropicError("no credentials found")

    monkeypatch.setattr(anthropic, "Anthropic", no_client)
    with pytest.raises(ProviderError, match="ant auth login"):
        AnthropicAdapter().complete(_request())


def test_generic_sdk_error_is_wrapped() -> None:
    adapter = AnthropicAdapter(create=StubCreate(error=anthropic.AnthropicError("odd")))
    with pytest.raises(ProviderError, match="odd"):
        adapter.complete(_request())
