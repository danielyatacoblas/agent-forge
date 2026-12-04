"""FastAPI app behind `forge serve`. The CLI builds it with `create_app`; tests do too.

One request = one `runtime.run()` call in a worker thread. Nothing here talks to a
provider directly: the adapter comes from `adapter_factory`, so tests use `FakeAdapter`.
"""

from __future__ import annotations

import hmac
import json
import logging
import queue
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Protocol

from fastapi import APIRouter, Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from agent_forge.adapters import build_adapter
from agent_forge.adapters.base import ChatAdapter
from agent_forge.cost.prices import CostEstimate
from agent_forge.errors import ForgeError, ProviderError, RunError, SpecError
from agent_forge.guardrails import BudgetExceeded, PolicyError
from agent_forge.memory import split_history
from agent_forge.obs.trace import TraceRecorder, trace_source
from agent_forge.runtime import run
from agent_forge.spec.loader import Agent, load_agent
from agent_forge.spec.models import ModelSpec
from agent_forge.tools import ToolOutput, ToolRegistry
from agent_forge.types import CompletionRequest, CompletionResponse, Message, ToolCall

log = logging.getLogger("agent_forge.server")

AdapterFactory = Callable[[ModelSpec], ChatAdapter]
"""Builds the adapter for one run. Default: `agent_forge.adapters.build_adapter`."""

ToolsFactory = Callable[[Agent], AbstractContextManager[ToolRegistry]]
"""Opens an agent's tools for one run (e.g. `agent_forge.mcp.open_tools`)."""

MIN_TOKEN_CHARS = 16
SESSION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"
MAX_INPUT_CHARS = 100_000


class SessionLike(Protocol):
    """What the server needs from a session store (`SessionStore` fits)."""

    def load(self, session: str) -> list[Message]: ...

    def append(self, session: str, messages: list[Message]) -> None: ...


class RunBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: str = Field(min_length=1, max_length=MAX_INPUT_CHARS)
    session: str | None = Field(default=None, pattern=SESSION_PATTERN)


class ApiError(Exception):
    """An error with its HTTP status and a stable machine-readable code."""

    def __init__(
        self, status: int, code: str, detail: str, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail
        self.headers = headers

    def body(self) -> dict[str, Any]:
        return {"error": self.code, "status": self.status, "detail": self.detail}


def api_error(err: Exception) -> ApiError:
    """Map an exception from a run to its HTTP error (see docs/serve.md)."""
    if isinstance(err, ApiError):
        return err
    if isinstance(err, BudgetExceeded):  # before RunError: it is a subclass
        return ApiError(402, "budget_exceeded", str(err))
    if isinstance(err, RunError):
        return ApiError(409, "run_error", str(err))
    if isinstance(err, SpecError):
        return ApiError(400, "spec_error", str(err))
    if isinstance(err, PolicyError):
        return ApiError(400, "policy_error", str(err))
    if isinstance(err, ProviderError):
        return ApiError(502, "provider_error", str(err))
    if isinstance(err, ForgeError):
        return ApiError(500, "forge_error", str(err))
    log.error("unexpected error in run", exc_info=err)
    return ApiError(500, "internal_error", "internal server error")


def _deny(call: ToolCall) -> bool:
    """No human sits behind an HTTP request: tools in `require_approval` never run."""
    return False


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


Emit = Callable[[str, dict[str, Any]], None]


class _Recorder(TraceRecorder):
    """TraceRecorder that also emits each new step as soon as it is recorded."""

    def __init__(self, emit: Emit | None = None) -> None:
        super().__init__()
        self._emit = emit

    def _flush(self, before: int) -> None:
        if self._emit is None:
            return
        for index in range(before, len(self.steps)):
            self._emit("step", {"index": index, **self.steps[index].to_dict()})

    def on_llm(
        self,
        *,
        request: CompletionRequest,
        response: CompletionResponse,
        started_ms: int,
        duration_ms: int,
        cost: CostEstimate | None,
    ) -> None:
        before = len(self.steps)
        super().on_llm(
            request=request,
            response=response,
            started_ms=started_ms,
            duration_ms=duration_ms,
            cost=cost,
        )
        self._flush(before)

    def on_tool(
        self,
        *,
        call: ToolCall,
        output: ToolOutput,
        started_ms: int,
        duration_ms: int,
        approved: bool,
    ) -> None:
        before = len(self.steps)
        super().on_tool(
            call=call,
            output=output,
            started_ms=started_ms,
            duration_ms=duration_ms,
            approved=approved,
        )
        self._flush(before)


class _Service:
    def __init__(
        self,
        agents: Mapping[str, Agent],
        adapter_factory: AdapterFactory,
        sessions: SessionLike | None,
        tools_factory: ToolsFactory | None,
    ) -> None:
        self.agents = dict(agents)
        self.adapter_factory = adapter_factory
        self.sessions = sessions
        self.tools_factory = tools_factory
        self._store_lock = threading.Lock()
        self._locks_guard = threading.Lock()
        self._session_locks: dict[str, threading.Lock] = {}

    def agent(self, agent_id: str) -> Agent:
        agent = self.agents.get(agent_id)
        if agent is None:
            raise ApiError(404, "agent_not_found", f"no agent with id '{agent_id}'")
        return agent

    def precheck(self, agent: Agent, body: RunBody) -> None:
        """Errors known before the run starts (so /chat can still answer with a status)."""
        if agent.spec.tools and self.tools_factory is None:
            raise ApiError(
                501,
                "tools_unavailable",
                f"agent '{agent.spec.name}' declares tools but this server was started "
                "without a tools factory",
            )
        if body.session is not None and self.sessions is None:
            raise ApiError(400, "sessions_disabled", "this server does not keep sessions")

    def _adapter(self, agent: Agent) -> ChatAdapter:
        try:
            return self.adapter_factory(agent.spec.model)
        except ForgeError as err:
            if type(err) is ForgeError:  # unknown provider or its extra not installed
                raise ApiError(501, "provider_unavailable", str(err)) from err
            raise

    def _tools(self, agent: Agent) -> AbstractContextManager[ToolRegistry | None]:
        if not agent.spec.tools:
            return nullcontext(None)
        assert self.tools_factory is not None  # checked by precheck()
        return self.tools_factory(agent)

    def _session_lock(self, key: str) -> threading.Lock:
        with self._locks_guard:
            return self._session_locks.setdefault(key, threading.Lock())

    def execute(
        self, agent_id: str, agent: Agent, body: RunBody, emit: Emit | None = None
    ) -> dict[str, Any]:
        """Run one turn (blocking) and return the response payload."""
        adapter = self._adapter(agent)
        recorder = _Recorder(emit)
        key = f"{agent_id}:{body.session}" if body.session is not None else None
        lock: AbstractContextManager[Any] = (
            self._session_lock(key) if key is not None else nullcontext()
        )
        with lock:  # one run at a time per session, so turns never interleave
            history: list[Message] = []
            if key is not None and self.sessions is not None:
                with self._store_lock:
                    history = self.sessions.load(key)
            with self._tools(agent) as tools:
                result = run(
                    agent,
                    body.input,
                    adapter,
                    history,
                    tools=tools,
                    observers=(recorder,),
                    approve=_deny,
                )
            if key is not None and self.sessions is not None:
                # result.messages = the window of history that was sent + this turn.
                _, recent = split_history(history, agent.spec.memory)
                new = list(result.messages[len(recent) :])
                with self._store_lock:
                    self.sessions.append(key, new)
        return {
            "run_id": result.run_id,
            "agent": agent_id,
            "session": body.session,
            "output": result.output,
            "stop_reason": result.stop_reason,
            "steps": result.steps,
            "usage": asdict(result.usage),
            "cost_usd": result.cost_usd,
            "violations": list(result.violations),
            "trace": recorder.to_trace(
                id=result.run_id,
                title=agent.spec.name,
                source=trace_source(adapter.provider, agent.spec.model.id),
            ),
        }

    def stream(self, agent_id: str, agent: Agent, body: RunBody) -> Iterator[str]:
        """SSE frames: `step`* then exactly one `done` or `error`."""
        events: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def emit(event: str, data: dict[str, Any]) -> None:
            events.put((event, data))

        def work() -> None:
            try:
                emit("done", self.execute(agent_id, agent, body, emit))
            except Exception as err:
                emit("error", api_error(err).body())
            finally:
                events.put(None)

        threading.Thread(target=work, name=f"forge-run-{agent_id}", daemon=True).start()
        while (item := events.get()) is not None:
            yield _sse(*item)


def _auth(token: str | None) -> Callable[..., None]:
    expected = token.encode() if token is not None else None

    def check(authorization: Annotated[str | None, Header()] = None) -> None:
        if expected is None:
            return
        scheme, _, given = (authorization or "").partition(" ")
        given = given.strip()
        if scheme.lower() != "bearer" or not given:
            raise ApiError(
                401,
                "unauthorized",
                "missing bearer token (Authorization: Bearer <token>)",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not hmac.compare_digest(given.encode(), expected):
            raise ApiError(403, "forbidden", "invalid token")

    return check


def create_app(
    agents: Mapping[str, Agent],
    *,
    token: str | None,
    adapter_factory: AdapterFactory = build_adapter,
    sessions: SessionLike | None = None,
    tools_factory: ToolsFactory | None = None,
    allow_no_auth: bool = False,
) -> FastAPI:
    """Build the HTTP app. `agents` maps id -> agent (see `load_agents_dir`).

    `token` is the static bearer token every /v1 request must carry. `token=None` is
    refused unless `allow_no_auth=True`; only use that when binding to localhost.
    Tools in `require_approval` are always denied (no human in the loop over HTTP).
    """
    if token is None and not allow_no_auth:
        raise ValueError("a bearer token is required (pass allow_no_auth=True for localhost)")
    if token is not None and len(token) < MIN_TOKEN_CHARS:
        raise ValueError(f"the bearer token must have at least {MIN_TOKEN_CHARS} characters")

    svc = _Service(agents, adapter_factory, sessions, tools_factory)
    app = FastAPI(
        title="Agent Forge",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.exception_handler(ApiError)
    async def _on_api_error(request: Request, exc: Exception) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        err = exc if isinstance(exc, ApiError) else api_error(exc)
        return JSONResponse(err.body(), status_code=err.status, headers=err.headers)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"status": "ok"}

    v1 = APIRouter(prefix="/v1", dependencies=[Depends(_auth(token))])

    @v1.get("/agents")
    def list_agents() -> dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
        return {
            "agents": [
                {
                    "id": agent_id,
                    "provider": a.spec.model.provider,
                    "model": a.spec.model.id,
                    "description": a.spec.description,
                    "tools": bool(a.spec.tools),
                }
                for agent_id, a in svc.agents.items()
            ]
        }

    @v1.post("/agents/{agent_id}/run")
    def run_agent(agent_id: str, body: RunBody) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        agent = svc.agent(agent_id)
        svc.precheck(agent, body)
        try:
            payload = svc.execute(agent_id, agent, body)
        except ApiError:
            raise
        except Exception as err:
            raise api_error(err) from err
        return JSONResponse(payload)

    @v1.post("/agents/{agent_id}/chat")
    def chat_agent(agent_id: str, body: RunBody) -> StreamingResponse:  # pyright: ignore[reportUnusedFunction]
        agent = svc.agent(agent_id)
        svc.precheck(agent, body)
        return StreamingResponse(
            svc.stream(agent_id, agent, body),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    app.include_router(v1)
    return app


def load_agents_dir(path: str | Path) -> dict[str, Agent]:
    """Load every `*.yaml` / `*.yml` directly in `path` (not recursive), keyed by name.

    Each file must be a valid agent spec. Two files with the same `name` is an error.
    """
    root = Path(path)
    if not root.is_dir():
        raise SpecError(str(path), ["(dir): not a directory"])
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix in (".yaml", ".yml"))
    if not files:
        raise SpecError(str(path), ["(dir): no agent files (*.yaml, *.yml)"])
    agents: dict[str, Agent] = {}
    for file in files:
        agent = load_agent(file)
        name = agent.spec.name
        if name in agents:
            raise SpecError(
                str(file), [f"name: duplicate agent name '{name}' (also in {agents[name].source})"]
            )
        agents[name] = agent
    return agents
