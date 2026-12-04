"""DeepSeek on Vertex MaaS over a mocked OpenAI-compatible endpoint. No network, no ADC."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from agent_forge.adapters import deepseek_vertex as ds
from agent_forge.adapters.deepseek_vertex import DeepSeekVertexAdapter, parse_response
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

PROJECT = "demo-project"


@pytest.fixture(autouse=True)
def _no_gcp_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "DEEPSEEK_VERTEX_BASE_URL",
        "GOOGLE_APPLICATION_CREDENTIALS",
    ):
        monkeypatch.delenv(var, raising=False)


def _fixture(name: str) -> Any:
    return json.loads((FIXTURES / "deepseek" / name).read_text(encoding="utf-8"))


class Server:
    def __init__(self, status: int = 200, body: Any = None) -> None:
        self.status = status
        self.body = _fixture("chat_completion.json") if body is None else body
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(self.status, json=self.body)

    def adapter(self, **kwargs: Any) -> DeepSeekVertexAdapter:
        kwargs.setdefault("project", PROJECT)
        return DeepSeekVertexAdapter(
            client=httpx.Client(transport=httpx.MockTransport(self)),
            token=lambda: "test-token",
            **kwargs,
        )


def _request(**overrides: Any) -> CompletionRequest:
    base: dict[str, Any] = {
        "model": "deepseek-v4.1-flash-maas",
        "system": "Be brief.",
        "messages": (Message.user("hola"),),
        "max_tokens": 512,
    }
    base.update(overrides)
    return CompletionRequest(**base)


def test_request_shape_url_and_auth() -> None:
    server = Server()
    server.adapter().complete(_request())
    (req,) = server.requests
    assert req.method == "POST"
    assert str(req.url) == (
        "https://aiplatform.googleapis.com/v1/projects/demo-project/locations/global"
        "/endpoints/openapi/chat/completions"
    )
    assert req.headers["Authorization"] == "Bearer test-token"
    assert json.loads(req.content) == {
        "model": "deepseek-ai/deepseek-v4.1-flash-maas",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hola"},
        ],
        "max_tokens": 512,
        "stream": False,
    }


def test_model_with_publisher_is_kept() -> None:
    body = Server().adapter().build_body(_request(model="deepseek-ai/other-maas"))
    assert body["model"] == "deepseek-ai/other-maas"


def test_regional_location(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    server = Server()
    adapter = server.adapter()
    assert adapter.endpoint_host == "us-central1-aiplatform.googleapis.com"
    adapter.complete(_request())
    assert str(server.requests[0].url).startswith(
        "https://us-central1-aiplatform.googleapis.com/v1/projects/demo-project/locations/us-central1/"
    )


def test_text_response_usage_and_reasoning() -> None:
    resp = Server().adapter().complete(_request())
    assert resp.message.parts == (TextPart("Hola, ¿en qué te ayudo?"),)
    assert resp.metadata["thinking"] == "El usuario saluda."
    assert resp.stop_reason == "end_turn"
    assert resp.raw_stop_reason == "stop"
    assert resp.provider == "deepseek-vertex"
    assert resp.model == "deepseek-ai/deepseek-v4.1-flash-maas"
    assert resp.request_id == "chatcmpl-fixture-01"
    assert resp.usage == Usage(input_tokens=120, output_tokens=18, cache_read_tokens=900)
    assert resp.message.raw is None


def test_deepseek_native_cache_field() -> None:
    data = _fixture("chat_completion.json")
    data["usage"] = {"prompt_tokens": 100, "completion_tokens": 5, "prompt_cache_hit_tokens": 60}
    assert parse_response(data).usage == Usage(
        input_tokens=40, output_tokens=5, cache_read_tokens=60
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("stop", "end_turn"),
        ("length", "max_tokens"),
        ("content_filter", "refusal"),
        ("tool_calls", "tool_use"),
        ("weird", "other"),
    ],
)
def test_stop_reason_mapping(raw: str, expected: str) -> None:
    data = _fixture("chat_completion.json")
    data["choices"][0]["finish_reason"] = raw
    assert parse_response(data).stop_reason == expected


def test_tools_are_refused_until_the_spike() -> None:
    tool = ToolDef(name="f", description="d", input_schema={"type": "object"})
    server = Server()
    with pytest.raises(ProviderError, match="tool calling is not enabled"):
        server.adapter().complete(_request(tools=(tool,)))
    assert server.requests == []


@pytest.mark.parametrize(
    "message",
    [
        Message(role="assistant", parts=(ToolCall(id="c", name="f", arguments={}),)),
        Message(role="user", parts=(ToolResult(call_id="c", content="x"),)),
    ],
)
def test_tool_parts_are_refused(message: Message) -> None:
    with pytest.raises(ProviderError, match="chat only"):
        Server().adapter().build_body(_request(messages=(message,)))


def test_http_error_message_is_extracted() -> None:
    server = Server(status=404, body=_fixture("error_404.json"))
    with pytest.raises(ProviderError, match="not found") as exc:
        server.adapter().complete(_request())
    assert exc.value.status == 404
    assert exc.value.retryable is False


@pytest.mark.parametrize(("status", "retryable"), [(429, True), (503, True), (400, False)])
def test_http_status_retryable(status: int, retryable: bool) -> None:
    server = Server(status=status, body={"error": {"message": "nope"}})
    with pytest.raises(ProviderError) as exc:
        server.adapter().complete(_request())
    assert exc.value.status == status
    assert exc.value.retryable is retryable


def test_connection_error_is_retryable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    adapter = DeepSeekVertexAdapter(
        client=httpx.Client(transport=httpx.MockTransport(refuse)),
        token=lambda: "t",
        project=PROJECT,
    )
    with pytest.raises(ProviderError) as exc:
        adapter.complete(_request())
    assert exc.value.retryable is True


def test_missing_project_is_a_provider_error() -> None:
    server = Server()
    adapter = DeepSeekVertexAdapter(
        client=httpx.Client(transport=httpx.MockTransport(server)), token=lambda: "t"
    )
    with pytest.raises(ProviderError, match="GOOGLE_CLOUD_PROJECT"):
        adapter.complete(_request())
    assert server.requests == []


def test_default_token_uses_adc(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def fake_adc() -> str:
        calls.append(1)
        return "adc-token"

    monkeypatch.setattr(ds, "adc_token", fake_adc)
    server = Server()
    adapter = DeepSeekVertexAdapter(
        client=httpx.Client(transport=httpx.MockTransport(server)), project=PROJECT
    )
    assert calls == []  # no credentials at construction
    adapter.complete(_request())
    assert calls == [1]
    assert server.requests[0].headers["Authorization"] == "Bearer adc-token"


def test_adc_failure_is_a_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import google.auth
    import google.auth.exceptions

    def no_adc(*_: Any, **__: Any) -> Any:
        raise google.auth.exceptions.DefaultCredentialsError("no ADC")

    monkeypatch.setattr(google.auth, "default", no_adc)
    with pytest.raises(ProviderError, match="application-default login"):
        ds.adc_token()


@pytest.mark.parametrize(
    "url",
    [
        "https://api.deepseek.com",
        "https://api.deepseek.com/v1",
        "https://API.DEEPSEEK.COM/",
    ],
)
def test_hosted_deepseek_api_is_blocked(url: str) -> None:
    with pytest.raises(ProviderError, match="blocked by data policy"):
        DeepSeekVertexAdapter(token=lambda: "t", base_url=url)


def test_hosted_deepseek_api_is_blocked_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_VERTEX_BASE_URL", "https://api.deepseek.com/v1")
    with pytest.raises(ProviderError, match="blocked by data policy"):
        DeepSeekVertexAdapter(token=lambda: "t")


def test_custom_base_url_sets_host() -> None:
    server = Server()
    adapter = server.adapter(base_url="https://proxy.internal.example/openapi/")
    assert adapter.endpoint_host == "proxy.internal.example"
    adapter.complete(_request())
    assert str(server.requests[0].url) == "https://proxy.internal.example/openapi/chat/completions"


def test_endpoint_host_default() -> None:
    assert DeepSeekVertexAdapter(token=lambda: "t").endpoint_host == "aiplatform.googleapis.com"


def test_capabilities() -> None:
    caps = DeepSeekVertexAdapter(token=lambda: "t").capabilities
    assert not caps.tools
    assert not caps.caching
    assert caps.thinking
