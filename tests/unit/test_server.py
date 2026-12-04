"""HTTP server tests. Every run goes through FakeAdapter: no network, no cost."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent_forge.adapters import FakeAdapter
from agent_forge.errors import ForgeError, ProviderError, SpecError
from agent_forge.guardrails import BudgetExceeded
from agent_forge.memory.store import _SCHEMA, SessionStore
from agent_forge.server import AdapterFactory, create_app, load_agents_dir
from agent_forge.spec import validate_data
from agent_forge.spec.loader import Agent
from agent_forge.spec.models import ModelSpec
from agent_forge.tools import ToolRegistry, function_tool
from agent_forge.types import (
    CompletionRequest,
    CompletionResponse,
    Message,
    StopReason,
    TextPart,
    ToolCall,
    Usage,
)

TOKEN = "test-token-0123456789abcdef"  # test-only value, not a real secret
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _agent(name: str = "demo", **overrides: Any) -> Agent:
    data: dict[str, Any] = {
        "version": 1,
        "name": name,
        "model": {"provider": "fake", "id": "fake-1", "max_tokens": 256},
        "prompt": {"system": "SYS"},
    }
    data.update(overrides)
    return validate_data(data)


TOOLS_SPEC = [{"mcp": {"command": "stock-server"}}]


def _response(stop: StopReason, parts: tuple[Any, ...]) -> CompletionResponse:
    return CompletionResponse(
        message=Message(role="assistant", parts=parts),
        usage=Usage(input_tokens=3, output_tokens=2),
        stop_reason=stop,
        provider="fake",
        model="fake-1",
    )


def _tool_call() -> CompletionResponse:
    return _response("tool_use", (ToolCall(id="t1", name="stock", arguments={"sku": "A1"}),))


@function_tool(
    "stock", "Stock by SKU", {"type": "object", "properties": {"sku": {"type": "string"}}}
)
def _stock(args: dict[str, Any]) -> str:
    return f"12 units of {args.get('sku', '?')}"


@contextmanager
def _tools(agent: Agent) -> Generator[ToolRegistry]:
    yield ToolRegistry([_stock])


class _ThreadSafeStore(SessionStore):
    """SessionStore usable from the server's worker threads.

    The stock SessionStore opens sqlite with check_same_thread=True, so a store created
    on one thread fails on another. The server serializes every store call with a lock.
    """

    def __init__(self) -> None:
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.executescript(_SCHEMA)


class _Raising(FakeAdapter):
    def __init__(self, err: Exception) -> None:
        super().__init__()
        self.err = err

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        raise self.err


class _Remote(FakeAdapter):
    endpoint_host: str | None = "evil.example"


def _scripted(*script: str | CompletionResponse) -> AdapterFactory:
    def factory(model: ModelSpec) -> FakeAdapter:
        return FakeAdapter(script)

    return factory


def _client(
    agents: dict[str, Agent] | None = None,
    adapter_factory: AdapterFactory | None = None,
    **kwargs: Any,
) -> TestClient:
    app = create_app(
        agents if agents is not None else {"demo": _agent()},
        token=kwargs.pop("token", TOKEN),
        adapter_factory=adapter_factory or _scripted(),
        **kwargs,
    )
    return TestClient(app)


def _events(text: str) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((fields["event"], json.loads(fields["data"])))
    return out


# --- auth ------------------------------------------------------------------------


def test_healthz_needs_no_auth() -> None:
    r = _client().get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_missing_token_is_401() -> None:
    r = _client().get("/v1/agents")
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert r.json()["error"] == "unauthorized"


@pytest.mark.parametrize("header", ["Bearer wrong-token-0123456789", "Basic abc", "Bearer "])
def test_bad_token_is_rejected(header: str) -> None:
    r = _client().get("/v1/agents", headers={"Authorization": header})
    assert r.status_code in (401, 403)
    assert r.status_code == (403 if header.startswith("Bearer w") else 401)


def test_token_is_required_unless_explicitly_disabled() -> None:
    with pytest.raises(ValueError, match="bearer token is required"):
        create_app({"demo": _agent()}, token=None)
    with pytest.raises(ValueError, match="at least 16"):
        create_app({"demo": _agent()}, token="short")
    client = _client(token=None, allow_no_auth=True)
    assert client.get("/v1/agents").status_code == 200


def test_list_agents() -> None:
    agents = {"demo": _agent(description="Demo"), "other": _agent("other")}
    r = _client(agents).get("/v1/agents", headers=AUTH)
    assert r.status_code == 200
    assert r.json()["agents"] == [
        {
            "id": "demo",
            "provider": "fake",
            "model": "fake-1",
            "description": "Demo",
            "tools": False,
        },
        {"id": "other", "provider": "fake", "model": "fake-1", "description": None, "tools": False},
    ]


# --- run ---------------------------------------------------------------------------


def test_run_returns_result_and_honest_trace() -> None:
    r = _client(adapter_factory=_scripted("Hola!")).post(
        "/v1/agents/demo/run", json={"input": "hola"}, headers=AUTH
    )
    assert r.status_code == 200
    body = r.json()
    assert body["output"] == "Hola!"
    assert body["stop_reason"] == "end_turn"
    assert body["steps"] == 1
    assert body["usage"] == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_write_tokens": 0,
        "cache_read_tokens": 0,
    }
    assert body["cost_usd"] == 0.0
    assert body["violations"] == []
    trace = body["trace"]
    assert trace["id"] == body["run_id"]
    assert trace["source"] == "synthetic"
    assert trace["input"] == "hola"
    assert [s["type"] for s in trace["steps"]] == ["llm"]


def test_run_reports_violations() -> None:
    agent = _agent(guardrails={"deny_patterns": ["secreto"]})
    r = _client({"demo": agent}, _scripted("el secreto es 42")).post(
        "/v1/agents/demo/run", json={"input": "x"}, headers=AUTH
    )
    assert r.status_code == 200
    assert len(r.json()["violations"]) == 1


def test_session_persists_history() -> None:
    store = _ThreadSafeStore()
    adapters: list[FakeAdapter] = []

    def factory(model: ModelSpec) -> FakeAdapter:
        adapters.append(FakeAdapter())
        return adapters[-1]

    client = _client(adapter_factory=factory, sessions=store)
    for text in ("uno", "dos"):
        r = client.post("/v1/agents/demo/run", json={"input": text, "session": "s1"}, headers=AUTH)
        assert r.status_code == 200
        assert r.json()["session"] == "s1"

    sent = adapters[1].requests[0].messages
    assert [m.text for m in sent] == ["uno", "[fake] uno", "dos"]
    saved = store.load("demo:s1")
    assert [m.text for m in saved] == ["uno", "[fake] uno", "dos", "[fake] dos"]

    # Without a session, nothing is loaded or saved.
    client.post("/v1/agents/demo/run", json={"input": "tres"}, headers=AUTH)
    assert [m.text for m in adapters[2].requests[0].messages] == ["tres"]
    assert len(store.load("demo:s1")) == 4


def test_session_without_store_is_400() -> None:
    r = _client().post("/v1/agents/demo/run", json={"input": "x", "session": "s"}, headers=AUTH)
    assert r.status_code == 400
    assert r.json()["error"] == "sessions_disabled"


def test_tools_run_and_approval_is_denied() -> None:
    agent = _agent(tools=TOOLS_SPEC)
    client = _client({"demo": agent}, _scripted(_tool_call(), "hay 12"), tools_factory=_tools)
    body = client.post("/v1/agents/demo/run", json={"input": "stock A1"}, headers=AUTH).json()
    steps = body["trace"]["steps"]
    assert [s["type"] for s in steps] == ["llm", "tool_call", "tool_result", "llm"]
    assert steps[2]["content"] == "12 units of A1"
    assert body["output"] == "hay 12"

    gated = _agent(tools=TOOLS_SPEC, guardrails={"require_approval": ["stock"]})
    client = _client({"demo": gated}, _scripted(_tool_call(), "no pude"), tools_factory=_tools)
    steps = client.post("/v1/agents/demo/run", json={"input": "x"}, headers=AUTH).json()["trace"][
        "steps"
    ]
    assert steps[1]["data"]["approved"] is False
    assert steps[2]["data"]["is_error"] is True


# --- errors ------------------------------------------------------------------------


def test_unknown_agent_is_404() -> None:
    r = _client().post("/v1/agents/nope/run", json={"input": "x"}, headers=AUTH)
    assert r.status_code == 404
    assert r.json()["error"] == "agent_not_found"


@pytest.mark.parametrize(
    "body",
    [{}, {"input": ""}, {"input": "x", "extra": 1}, {"input": "x", "session": "bad session!"}],
)
def test_bad_body_is_422(body: dict[str, Any]) -> None:
    r = _client().post("/v1/agents/demo/run", json=body, headers=AUTH)
    assert r.status_code == 422


def test_tools_without_factory_is_501() -> None:
    r = _client({"demo": _agent(tools=TOOLS_SPEC)}).post(
        "/v1/agents/demo/run", json={"input": "x"}, headers=AUTH
    )
    assert r.status_code == 501
    assert r.json()["error"] == "tools_unavailable"


def test_unavailable_provider_is_501() -> None:
    def factory(model: ModelSpec) -> FakeAdapter:
        # What build_adapter raises for an unknown provider or a missing extra.
        raise ForgeError("provider 'x' needs the 'y' extra")

    r = _client(adapter_factory=factory).post(
        "/v1/agents/demo/run", json={"input": "x"}, headers=AUTH
    )
    assert r.status_code == 501
    assert r.json()["error"] == "provider_unavailable"


@pytest.mark.parametrize(
    ("err", "status", "code"),
    [
        (ProviderError("fake", "overloaded", status=529), 502, "provider_error"),
        (BudgetExceeded("run cost $1 exceeds cap"), 402, "budget_exceeded"),
    ],
)
def test_run_errors_map_to_status(err: Exception, status: int, code: str) -> None:
    client = _client(adapter_factory=lambda m: _Raising(err))
    r = client.post("/v1/agents/demo/run", json={"input": "x"}, headers=AUTH)
    assert r.status_code == status
    assert r.json() == {"error": code, "status": status, "detail": str(err)}


def test_step_cap_is_409() -> None:
    pause = _response("pause", (TextPart("..."),))
    agent = _agent(guardrails={"max_steps": 2})
    r = _client({"demo": agent}, _scripted(pause, pause, pause)).post(
        "/v1/agents/demo/run", json={"input": "x"}, headers=AUTH
    )
    assert r.status_code == 409
    assert "max_steps=2" in r.json()["detail"]


def test_disallowed_host_is_400() -> None:
    agent = _agent(guardrails={"allow_hosts": ["api.anthropic.com"]})
    r = _client({"demo": agent}, lambda m: _Remote()).post(
        "/v1/agents/demo/run", json={"input": "x"}, headers=AUTH
    )
    assert r.status_code == 400
    assert r.json()["error"] == "policy_error"


# --- SSE ---------------------------------------------------------------------------


def test_chat_streams_steps_then_done() -> None:
    agent = _agent(tools=TOOLS_SPEC)
    client = _client({"demo": agent}, _scripted(_tool_call(), "hay 12"), tools_factory=_tools)
    with client.stream(
        "POST", "/v1/agents/demo/chat", json={"input": "stock A1"}, headers=AUTH
    ) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = _events(r.read().decode())

    assert [e for e, _ in events] == ["step", "step", "step", "step", "done"]
    steps = [d for e, d in events if e == "step"]
    assert [s["type"] for s in steps] == ["llm", "tool_call", "tool_result", "llm"]
    assert [s["index"] for s in steps] == [0, 1, 2, 3]
    done = events[-1][1]
    assert done["output"] == "hay 12"
    assert done["trace"]["source"] == "synthetic"
    assert len(done["trace"]["steps"]) == 4


def test_chat_failure_is_an_error_event() -> None:
    client = _client(adapter_factory=lambda m: _Raising(ProviderError("fake", "down")))
    r = client.post("/v1/agents/demo/chat", json={"input": "x"}, headers=AUTH)
    assert r.status_code == 200
    events = _events(r.text)
    assert [e for e, _ in events] == ["error"]
    assert events[0][1]["status"] == 502


def test_chat_checks_before_streaming() -> None:
    client = _client()
    assert client.post("/v1/agents/demo/chat", json={"input": "x"}).status_code == 401
    r = client.post("/v1/agents/nope/chat", json={"input": "x"}, headers=AUTH)
    assert r.status_code == 404


# --- load_agents_dir ---------------------------------------------------------------


def _write(path: Path, name: str) -> None:
    path.write_text(
        f"version: 1\nname: {name}\nmodel: {{provider: fake, id: fake-1}}\n"
        "prompt: {system: SYS}\n",
        encoding="utf-8",
    )


def test_load_agents_dir(tmp_path: Path) -> None:
    _write(tmp_path / "a.yaml", "alpha")
    _write(tmp_path / "b.yml", "beta")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    agents = load_agents_dir(tmp_path)
    assert sorted(agents) == ["alpha", "beta"]


def test_load_agents_dir_rejects_duplicates_and_empty(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="no agent files"):
        load_agents_dir(tmp_path)
    _write(tmp_path / "a.yaml", "alpha")
    _write(tmp_path / "b.yaml", "alpha")
    with pytest.raises(SpecError, match="duplicate agent name 'alpha'"):
        load_agents_dir(tmp_path)
