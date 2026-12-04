"""Ollama adapter over a mocked `/api/chat` NDJSON stream. No server needed."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from agent_forge.adapters import ollama as ollama_module
from agent_forge.adapters.ollama import OllamaAdapter, parse_chunks, split_thinking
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


@pytest.fixture(autouse=True)
def _no_ollama_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_HOST", raising=False)


def _lines(name: str) -> list[bytes]:
    text = (FIXTURES / "ollama" / name).read_text(encoding="utf-8")
    return [(line + "\n").encode() for line in text.splitlines() if line.strip()]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class TimedStream(httpx.SyncByteStream):
    """Yields one NDJSON line at a time, advancing a fake clock by `step` seconds."""

    def __init__(self, lines: list[bytes], clock: FakeClock, step: float) -> None:
        self.lines = lines
        self.clock = clock
        self.step = step

    def __iter__(self) -> Iterator[bytes]:
        for line in self.lines:
            self.clock.now += self.step
            yield line


class Server:
    """A MockTransport handler that records requests and streams a fixture."""

    def __init__(
        self,
        fixture: str | None = None,
        *,
        status: int = 200,
        body: bytes = b"",
        clock: FakeClock | None = None,
        step: float = 0.0,
    ) -> None:
        self.fixture = fixture
        self.status = status
        self.body = body
        self.clock = clock or FakeClock()
        self.step = step
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fixture is None:
            return httpx.Response(self.status, content=self.body)
        stream = TimedStream(_lines(self.fixture), self.clock, self.step)
        return httpx.Response(self.status, stream=stream)

    def adapter(self) -> OllamaAdapter:
        return OllamaAdapter(client=httpx.Client(transport=httpx.MockTransport(self)))

    def sent(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)


def _request(**overrides: Any) -> CompletionRequest:
    base: dict[str, Any] = {
        "model": "llama3.2",
        "system": "Be brief.",
        "messages": (Message.user("hola"),),
        "max_tokens": 256,
    }
    base.update(overrides)
    return CompletionRequest(**base)


def test_request_shape() -> None:
    server = Server("chat_text.ndjson")
    server.adapter().complete(_request())
    req = server.requests[0]
    assert req.method == "POST"
    assert str(req.url) == "http://localhost:11434/api/chat"
    assert server.sent() == {
        "model": "llama3.2",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hola"},
        ],
        "stream": True,
        "options": {"num_predict": 256},
    }


def test_text_response_and_usage() -> None:
    resp = Server("chat_text.ndjson").adapter().complete(_request())
    assert resp.message.parts == (TextPart("Hola, ¿en qué te ayudo?"),)
    assert resp.stop_reason == "end_turn"
    assert resp.raw_stop_reason == "stop"
    assert resp.provider == "ollama"
    assert resp.model == "llama3.2"
    assert resp.usage == Usage(input_tokens=26, output_tokens=9)
    assert resp.metadata["total_duration"] == 512000000
    assert "thinking" not in resp.metadata


def test_ttft_is_measured_at_first_token(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    monkeypatch.setattr(ollama_module.time, "perf_counter", clock)
    server = Server("chat_thinking_field.ndjson", clock=clock, step=0.05)
    resp = server.adapter().complete(_request(model="deepseek-r1:8b"))
    # First chunk (a thinking token) arrives after one step; the stream has four steps.
    assert resp.metadata["ttft_ms"] == pytest.approx(50.0)
    assert resp.metadata["total_ms"] == pytest.approx(200.0)


def test_tools_request_and_tool_call_response() -> None:
    schema = {"type": "object", "properties": {"sku": {"type": "string"}}}
    tool = ToolDef(name="buscar_stock", description="Stock by SKU", input_schema=schema)
    server = Server("chat_tool_call.ndjson")
    resp = server.adapter().complete(_request(model="qwen3", tools=(tool,)))
    assert server.sent()["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "buscar_stock",
                "description": "Stock by SKU",
                "parameters": schema,
            },
        }
    ]
    assert resp.stop_reason == "tool_use"
    assert resp.raw_stop_reason == "stop"
    (call,) = resp.message.tool_calls
    assert call.name == "buscar_stock"
    assert call.arguments == {"sku": "MART-16"}
    assert resp.usage == Usage(input_tokens=180, output_tokens=22)


def test_tool_result_messages() -> None:
    assistant = Message(
        role="assistant",
        parts=(TextPart("Busco."), ToolCall(id="c1", name="buscar_stock", arguments={"sku": "M"})),
    )
    result = Message(
        role="user",
        parts=(ToolResult(call_id="c1", content="12 unidades"), TextPart("¿y?")),
    )
    server = Server("chat_text.ndjson")
    server.adapter().complete(_request(messages=(Message.user("stock"), assistant, result)))
    assert server.sent()["messages"][1:] == [
        {"role": "user", "content": "stock"},
        {
            "role": "assistant",
            "content": "Busco.",
            "tool_calls": [{"function": {"name": "buscar_stock", "arguments": {"sku": "M"}}}],
        },
        {"role": "tool", "content": "12 unidades", "tool_name": "buscar_stock"},
        {"role": "user", "content": "¿y?"},
    ]


def test_thinking_field_is_kept_out_of_the_text() -> None:
    resp = Server("chat_thinking_field.ndjson").adapter().complete(_request())
    assert resp.message.text == "Hola."
    assert resp.metadata["thinking"] == "El usuario saluda. Respondo breve."


def test_think_tags_are_kept_out_of_the_text() -> None:
    resp = Server("chat_think_tags.ndjson").adapter().complete(_request())
    assert resp.message.text == "Hola."
    assert "<think>" not in resp.message.text
    assert resp.metadata["thinking"] == "El usuario saluda."
    assert resp.stop_reason == "max_tokens"
    assert resp.raw_stop_reason == "length"


def test_unterminated_think_tag_is_all_reasoning() -> None:
    assert split_thinking("<think>still going") == ("", "still going")
    assert split_thinking("plain answer") == ("plain answer", "")


def test_string_arguments_are_parsed() -> None:
    chunks = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_7", "function": {"name": "f", "arguments": '{"a": 1}'}}
                ],
            },
            "done": True,
            "done_reason": "stop",
        }
    ]
    resp = parse_chunks(chunks, model="m")
    assert resp.message.tool_calls == (ToolCall(id="call_7", name="f", arguments={"a": 1}),)
    assert resp.model == "m"


def test_connection_error_says_how_to_start_ollama() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    adapter = OllamaAdapter(client=httpx.Client(transport=httpx.MockTransport(refuse)))
    with pytest.raises(ProviderError, match=r"is Ollama running\? \(ollama serve\)") as exc:
        adapter.complete(_request())
    assert exc.value.retryable is True


@pytest.mark.parametrize(("status", "retryable"), [(404, False), (500, True)])
def test_http_errors(status: int, retryable: bool) -> None:
    body = json.dumps({"error": "model 'nope' not found"}).encode()
    server = Server(status=status, body=body)
    with pytest.raises(ProviderError, match="model 'nope' not found") as exc:
        server.adapter().complete(_request(model="nope"))
    assert exc.value.status == status
    assert exc.value.retryable is retryable


def test_error_inside_stream() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"error":"out of memory"}\n')

    adapter = OllamaAdapter(client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(ProviderError, match="out of memory"):
        adapter.complete(_request())


@pytest.mark.parametrize(
    ("env", "host", "url"),
    [
        (None, "localhost", "http://localhost:11434/api/chat"),
        ("http://gpu-box:11434", "gpu-box", "http://gpu-box:11434/api/chat"),
        ("0.0.0.0:11434", "0.0.0.0", "http://0.0.0.0:11434/api/chat"),
    ],
)
def test_endpoint_host_from_env(
    monkeypatch: pytest.MonkeyPatch, env: str | None, host: str, url: str
) -> None:
    if env is not None:
        monkeypatch.setenv("OLLAMA_HOST", env)
    server = Server("chat_text.ndjson")
    adapter = server.adapter()
    assert adapter.endpoint_host == host
    adapter.complete(_request())
    assert str(server.requests[0].url) == url


def test_capabilities() -> None:
    caps = OllamaAdapter(client=httpx.Client()).capabilities
    assert caps.tools
    assert not caps.caching
    assert caps.thinking
