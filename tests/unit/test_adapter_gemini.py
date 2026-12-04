"""Gemini on Vertex against SDK-typed responses. No network: `generate` is a stub."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest
from google.genai import errors as genai_errors
from google.genai import types

from agent_forge.adapters.gemini import (
    SYNTHETIC_ID_PREFIX,
    GeminiVertexAdapter,
    parse_response,
    vertex_host,
)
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
def _no_gcp_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_VERTEX_BASE_URL",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
    ):
        monkeypatch.delenv(var, raising=False)


def _fixture(name: str) -> types.GenerateContentResponse:
    data = json.loads((FIXTURES / "gemini" / name).read_text(encoding="utf-8"))
    return types.GenerateContentResponse.model_validate(data)


class StubGenerate:
    """Records the keyword arguments of `models.generate_content`."""

    def __init__(
        self,
        response: types.GenerateContentResponse | None = None,
        error: Exception | None = None,
    ):
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> types.GenerateContentResponse:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


def _request(**overrides: Any) -> CompletionRequest:
    base: dict[str, Any] = {
        "model": "gemini-3.8-flash",
        "system": "Be brief.",
        "messages": (Message.user("hola"),),
        "max_tokens": 512,
    }
    base.update(overrides)
    return CompletionRequest(**base)


def _contents(params: dict[str, Any]) -> list[dict[str, Any]]:
    return [c.model_dump(mode="json", exclude_none=True) for c in params["contents"]]


def test_basic_request_shape() -> None:
    stub = StubGenerate(_fixture("text_with_thought.json"))
    GeminiVertexAdapter(generate=stub).complete(_request())
    (call,) = stub.calls
    assert call["model"] == "gemini-3.8-flash"
    assert _contents(call) == [{"role": "user", "parts": [{"text": "hola"}]}]
    config: types.GenerateContentConfig = call["config"]
    assert config.system_instruction == "Be brief."
    assert config.max_output_tokens == 512
    assert config.tools is None
    assert config.automatic_function_calling is not None
    assert config.automatic_function_calling.disable is True


def test_tools_are_function_declarations() -> None:
    schema = {"type": "object", "properties": {"sku": {"type": "string"}}}
    tool = ToolDef(name="buscar_stock", description="Stock by SKU", input_schema=schema)
    params = GeminiVertexAdapter(generate=StubGenerate()).build_params(_request(tools=(tool,)))
    tools = params["config"].tools
    assert [t.model_dump(mode="json", exclude_none=True) for t in tools] == [
        {
            "function_declarations": [
                {
                    "name": "buscar_stock",
                    "description": "Stock by SKU",
                    "parameters_json_schema": schema,
                }
            ]
        }
    ]


def test_text_response_with_thought_is_normalized() -> None:
    resp = GeminiVertexAdapter(generate=StubGenerate(_fixture("text_with_thought.json"))).complete(
        _request()
    )
    assert resp.message.text == "Hola, ¿en qué te ayudo?"
    assert resp.message.parts == (TextPart("Hola, ¿en qué te ayudo?"),)
    assert resp.metadata["thinking"] == "El usuario saluda; respondo breve."
    assert resp.stop_reason == "end_turn"
    assert resp.raw_stop_reason == "STOP"
    assert resp.provider == "gemini-vertex"
    assert resp.model == "gemini-3.8-flash"
    assert resp.request_id == "resp_fixture_01"
    # prompt 1020 includes 900 cached; thoughts are billed as output.
    assert resp.usage == Usage(input_tokens=120, output_tokens=34, cache_read_tokens=900)
    assert resp.message.raw_provider == "gemini-vertex"
    assert resp.message.raw is not None
    assert resp.message.raw[1]["thought_signature"] == "c2lnLWZpeHR1cmU="


def test_assistant_turn_is_replayed_with_signatures() -> None:
    first = parse_response(_fixture("function_call.json"))
    history = (Message.user("hola"), first.message, Message.user("¿y el martillo?"))
    params = GeminiVertexAdapter(generate=StubGenerate()).build_params(_request(messages=history))
    model_turn = params["contents"][1]
    assert model_turn.role == "model"
    assert model_turn.parts[1].thought_signature == b"fn-sig"
    assert model_turn.parts[1].function_call.args == {"sku": "MART-16"}


def test_foreign_raw_is_not_replayed() -> None:
    msg = Message(
        role="assistant",
        parts=(TextPart("hi"),),
        raw=({"type": "thinking", "thinking": ""},),
        raw_provider="anthropic",
    )
    params = GeminiVertexAdapter(generate=StubGenerate()).build_params(
        _request(messages=(Message.user("a"), msg))
    )
    assert _contents(params)[1] == {"role": "model", "parts": [{"text": "hi"}]}


def test_function_call_without_id_gets_synthetic_id() -> None:
    resp = parse_response(_fixture("function_call.json"))
    assert resp.stop_reason == "tool_use"
    assert resp.raw_stop_reason == "STOP"
    (call,) = resp.message.tool_calls
    assert call.name == "buscar_stock"
    assert call.arguments == {"sku": "MART-16"}
    assert call.id.startswith(SYNTHETIC_ID_PREFIX)
    assert resp.usage == Usage(input_tokens=200, output_tokens=40)


def test_tool_result_becomes_function_response() -> None:
    first = parse_response(_fixture("function_call.json"))
    call = first.message.tool_calls[0]
    result = Message(role="user", parts=(ToolResult(call_id=call.id, content="12 unidades"),))
    params = GeminiVertexAdapter(generate=StubGenerate()).build_params(
        _request(messages=(Message.user("stock?"), first.message, result))
    )
    # Synthetic ids are never sent; the function name links call and result.
    assert _contents(params)[2] == {
        "role": "user",
        "parts": [
            {"function_response": {"name": "buscar_stock", "response": {"output": "12 unidades"}}}
        ],
    }


def test_tool_result_with_real_id_and_error() -> None:
    assistant = Message(
        role="assistant", parts=(ToolCall(id="fc_1", name="f", arguments={"a": 1}),)
    )
    result = Message(
        role="user", parts=(ToolResult(call_id="fc_1", content="boom", is_error=True),)
    )
    params = GeminiVertexAdapter(generate=StubGenerate()).build_params(
        _request(messages=(Message.user("x"), assistant, result))
    )
    contents = _contents(params)
    assert contents[1]["parts"] == [
        {"function_call": {"id": "fc_1", "name": "f", "args": {"a": 1}}}
    ]
    assert contents[2]["parts"] == [
        {"function_response": {"id": "fc_1", "name": "f", "response": {"error": "boom"}}}
    ]


def test_orphan_tool_result_is_an_error() -> None:
    result = Message(role="user", parts=(ToolResult(call_id="nope", content="x"),))
    with pytest.raises(ProviderError, match="no matching tool call"):
        GeminiVertexAdapter(generate=StubGenerate()).build_params(_request(messages=(result,)))


def test_blocked_prompt_is_a_refusal() -> None:
    resp = parse_response(_fixture("blocked_prompt.json"))
    assert resp.stop_reason == "refusal"
    assert resp.raw_stop_reason == "PROHIBITED_CONTENT"
    assert resp.message.parts == ()
    assert resp.usage.input_tokens == 12


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("STOP", "end_turn"),
        ("MAX_TOKENS", "max_tokens"),
        ("SAFETY", "refusal"),
        ("RECITATION", "refusal"),
        ("PROHIBITED_CONTENT", "refusal"),
        ("MALFORMED_FUNCTION_CALL", "other"),
        ("OTHER", "other"),
    ],
)
def test_stop_reason_mapping(raw: str, expected: str) -> None:
    data = json.loads((FIXTURES / "gemini" / "text_with_thought.json").read_text("utf-8"))
    data["candidates"][0]["finishReason"] = raw
    resp = parse_response(types.GenerateContentResponse.model_validate(data))
    assert resp.stop_reason == expected
    assert resp.raw_stop_reason == raw


@pytest.mark.parametrize(
    ("code", "retryable"),
    [(429, True), (500, True), (503, True), (400, False), (403, False), (404, False)],
)
def test_api_errors_become_provider_errors(code: int, retryable: bool) -> None:
    body = {"error": {"code": code, "message": "nope", "status": "X"}}
    error = genai_errors.APIError(code, body)
    adapter = GeminiVertexAdapter(generate=StubGenerate(error=error))
    with pytest.raises(ProviderError) as exc:
        adapter.complete(_request())
    assert exc.value.provider == "gemini-vertex"
    assert exc.value.status == code
    assert exc.value.retryable is retryable
    assert "nope" in str(exc.value)


def test_connection_error_is_retryable() -> None:
    error = httpx2.ConnectError("refused")
    adapter = GeminiVertexAdapter(generate=StubGenerate(error=error))
    with pytest.raises(ProviderError) as exc:
        adapter.complete(_request())
    assert exc.value.retryable is True


def test_client_is_lazy_and_failure_is_a_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from google import genai

    created: list[dict[str, Any]] = []

    def no_client(**kwargs: Any) -> Any:
        created.append(kwargs)
        raise ValueError("Project or API key must be set when using the Vertex AI API.")

    monkeypatch.setattr(genai, "Client", no_client)
    adapter = GeminiVertexAdapter()
    assert created == []  # nothing happens at construction
    with pytest.raises(ProviderError, match="GOOGLE_CLOUD_PROJECT"):
        adapter.complete(_request())
    assert created == [{"vertexai": True, "project": None, "location": "global"}]


def test_client_uses_env_project_and_location(monkeypatch: pytest.MonkeyPatch) -> None:
    from google import genai

    stub = StubGenerate(_fixture("text_with_thought.json"))
    created: list[dict[str, Any]] = []

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)
            self.models = type("M", (), {"generate_content": staticmethod(stub)})()

    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    GeminiVertexAdapter().complete(_request())
    assert created == [{"vertexai": True, "project": "demo-project", "location": "us-central1"}]
    assert len(stub.calls) == 1


@pytest.mark.parametrize(
    ("location", "host"),
    [
        (None, "aiplatform.googleapis.com"),
        ("global", "aiplatform.googleapis.com"),
        ("us-central1", "us-central1-aiplatform.googleapis.com"),
        ("eu", "aiplatform.eu.rep.googleapis.com"),
    ],
)
def test_endpoint_host(monkeypatch: pytest.MonkeyPatch, location: str | None, host: str) -> None:
    if location is not None:
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", location)
    assert GeminiVertexAdapter().endpoint_host == host
    assert vertex_host(location or "global") == host


def test_endpoint_host_matches_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """The host we report is the one the SDK builds (no network: only the URL is read)."""
    from google import genai

    for location in ("global", "us-central1", "eu"):
        client = genai.Client(vertexai=True, project="demo-project", location=location)
        base = client._api_client._http_options.base_url
        assert base is not None
        assert base == f"https://{vertex_host(location)}/"


def test_endpoint_host_from_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_VERTEX_BASE_URL", "https://proxy.internal.example/")
    assert GeminiVertexAdapter().endpoint_host == "proxy.internal.example"


def test_capabilities() -> None:
    caps = GeminiVertexAdapter(generate=StubGenerate()).capabilities
    assert caps.tools
    assert caps.caching
    assert caps.thinking
