"""Claude through Vertex AI (`AnthropicVertex`). No network, no ADC: transport is mocked."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest
from anthropic.lib import vertex as vertex_module
from anthropic.lib.vertex import AnthropicVertex

from agent_forge.adapters import build_adapter
from agent_forge.adapters.anthropic import AnthropicAdapter, vertex_host
from agent_forge.errors import ProviderError
from agent_forge.spec.models import ModelSpec
from agent_forge.types import CompletionRequest, Message
from tests.conftest import FIXTURES


@pytest.fixture(autouse=True)
def _no_gcp_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "ANTHROPIC_VERTEX_PROJECT_ID",
        "ANTHROPIC_VERTEX_BASE_URL",
        "CLOUD_ML_REGION",
        "GOOGLE_APPLICATION_CREDENTIALS",
    ):
        monkeypatch.delenv(var, raising=False)


def _request() -> CompletionRequest:
    return CompletionRequest(
        model="claude-haiku-5-5", system="Be brief.", messages=(Message.user("hola"),)
    )


def _mock_vertex_client(region: str, seen: list[httpx2.Request]) -> AnthropicVertex:
    body = json.loads((FIXTURES / "anthropic" / "text_with_thinking.json").read_text("utf-8"))

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=body)

    return AnthropicVertex(
        project_id="demo-project",
        region=region,
        access_token="test-token",  # skips ADC entirely
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )


def test_construction_needs_no_credentials() -> None:
    adapter = AnthropicAdapter(vertex=True)
    assert adapter.vertex
    assert adapter.provider == "anthropic"
    assert adapter.endpoint_host == "aiplatform.googleapis.com"


@pytest.mark.parametrize(
    ("region", "host"),
    [
        ("global", "aiplatform.googleapis.com"),
        ("us-east5", "us-east5-aiplatform.googleapis.com"),
        ("europe-west1", "europe-west1-aiplatform.googleapis.com"),
        ("us", "aiplatform.us.rep.googleapis.com"),
        ("eu", "aiplatform.eu.rep.googleapis.com"),
    ],
)
def test_endpoint_host_matches_sdk_url(
    monkeypatch: pytest.MonkeyPatch, region: str, host: str
) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", region)
    assert AnthropicAdapter(vertex=True).endpoint_host == host
    assert vertex_host(region) == host
    seen: list[httpx2.Request] = []
    client = _mock_vertex_client(region, seen)
    AnthropicAdapter(create=client.messages.create, vertex=True).complete(_request())
    (req,) = seen
    assert req.url.host == host
    assert req.url.path == (
        f"/v1/projects/demo-project/locations/{region}"
        "/publishers/anthropic/models/claude-haiku-5-5:rawPredict"
    )
    assert req.headers["Authorization"] == "Bearer test-token"


def test_request_body_and_response_through_vertex() -> None:
    seen: list[httpx2.Request] = []
    client = _mock_vertex_client("global", seen)
    resp = AnthropicAdapter(create=client.messages.create, vertex=True).complete(_request())
    sent = json.loads(seen[0].content)
    assert "model" not in sent  # moved into the URL by the SDK
    assert "anthropic_version" in sent  # added by the SDK for Vertex
    assert sent["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hola"}]}]
    assert resp.message.text == "Hola, ¿en qué te ayudo?"
    assert resp.provider == "anthropic"


def test_vertex_base_url_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_VERTEX_BASE_URL", "https://vertex-proxy.internal.example/v1")
    assert AnthropicAdapter(vertex=True).endpoint_host == "vertex-proxy.internal.example"
    # The first-party base URL does not apply to Vertex.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://other.example")
    assert AnthropicAdapter(vertex=True).endpoint_host == "vertex-proxy.internal.example"


def test_client_is_created_lazily_with_env(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, Any]] = []
    seen: list[httpx2.Request] = []
    real = _mock_vertex_client("us-east5", seen)

    def fake_vertex(**kwargs: Any) -> AnthropicVertex:
        created.append(kwargs)
        return real

    monkeypatch.setattr(vertex_module, "AnthropicVertex", fake_vertex)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-east5")
    adapter = AnthropicAdapter(vertex=True)
    assert created == []
    adapter.complete(_request())
    assert created == [{"project_id": "demo-project", "region": "us-east5"}]
    adapter.complete(_request())
    assert len(created) == 1  # reused


def test_default_region_is_global(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, Any]] = []

    def fake_vertex(**kwargs: Any) -> Any:
        created.append(kwargs)
        raise ValueError("stop here")

    monkeypatch.setattr(vertex_module, "AnthropicVertex", fake_vertex)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-project")
    with pytest.raises(ProviderError, match="cannot create client"):
        AnthropicAdapter(vertex=True).complete(_request())
    assert created == [{"project_id": "demo-project", "region": "global"}]


def test_missing_project_is_a_provider_error() -> None:
    with pytest.raises(ProviderError, match="GOOGLE_CLOUD_PROJECT"):
        AnthropicAdapter(vertex=True).complete(_request())


def test_google_auth_error_is_a_provider_error() -> None:
    import google.auth.exceptions

    def no_adc(**_: Any) -> Any:
        raise google.auth.exceptions.DefaultCredentialsError("no ADC")

    with pytest.raises(ProviderError, match="application-default login"):
        AnthropicAdapter(create=no_adc, vertex=True).complete(_request())


def test_non_auth_errors_are_not_swallowed() -> None:
    def broken(**_: Any) -> Any:
        raise KeyError("bug")

    with pytest.raises(KeyError):
        AnthropicAdapter(create=broken, vertex=True).complete(_request())


def test_build_adapter_passes_vertex_flag() -> None:
    adapter = build_adapter(ModelSpec(provider="anthropic", id="claude-haiku-5-5", vertex=True))
    assert isinstance(adapter, AnthropicAdapter)
    assert adapter.vertex
    assert adapter.endpoint_host == "aiplatform.googleapis.com"
    plain = build_adapter(ModelSpec(provider="anthropic", id="claude-haiku-5-5"))
    assert isinstance(plain, AnthropicAdapter)
    assert not plain.vertex
    assert plain.endpoint_host == "api.anthropic.com"


@pytest.mark.parametrize(
    ("provider", "host"),
    [
        ("gemini-vertex", "aiplatform.googleapis.com"),
        ("deepseek-vertex", "aiplatform.googleapis.com"),
        ("ollama", "localhost"),
        ("fake", None),
    ],
)
def test_build_adapter_creates_every_provider(
    monkeypatch: pytest.MonkeyPatch, provider: str, host: str | None
) -> None:
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("DEEPSEEK_VERTEX_BASE_URL", raising=False)
    monkeypatch.delenv("GOOGLE_VERTEX_BASE_URL", raising=False)
    adapter = build_adapter(provider)
    assert adapter.provider == provider
    assert adapter.endpoint_host == host


def test_build_adapter_missing_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_forge.adapters as adapters
    from agent_forge.errors import ForgeError

    def missing(_name: str) -> None:
        return None

    monkeypatch.setattr(adapters, "find_spec", missing)
    with pytest.raises(ForgeError, match="uv sync --extra gemini"):
        build_adapter("gemini-vertex")
    with pytest.raises(ForgeError, match="uv sync --extra vertex"):
        build_adapter("deepseek-vertex")
    with pytest.raises(ForgeError, match="uv sync --extra vertex"):
        build_adapter(ModelSpec(provider="anthropic", id="x", vertex=True))
