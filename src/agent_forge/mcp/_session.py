"""Sync bridge over the async MCP SDK.

One event loop runs in a background thread. A single task there opens every server
session (so each is closed in the task that opened it, as anyio requires) and waits for
the stop signal. Tool calls are scheduled on that loop from the caller's thread and
waited on with a timeout.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import queue
import sys
import threading
from collections.abc import Coroutine, Generator, Sequence
from contextlib import AsyncExitStack, ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO, TypeVar, cast
from urllib.parse import urlsplit, urlunsplit

from mcp import Client, MCPError, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Tool as WireTool

from agent_forge.errors import ForgeError
from agent_forge.guardrails import check_hosts
from agent_forge.mcp._render import render_result
from agent_forge.spec.loader import Agent
from agent_forge.spec.models import McpServerSpec
from agent_forge.tools import ToolOutput, ToolRegistry
from agent_forge.types import ToolDef

DEFAULT_TIMEOUT = 30.0
"""Seconds to wait for one MCP step: connect + list tools, or one tool call."""

CLOSE_TIMEOUT = 10.0
"""Seconds to wait for sessions and server processes to shut down on exit."""

log = logging.getLogger(__name__)

_T = TypeVar("_T")


def _describe(err: BaseException) -> str:
    """A one-line reason, unwrapping the exception groups anyio task groups raise."""
    if isinstance(err, BaseExceptionGroup):
        group = cast("BaseExceptionGroup[BaseException]", err)
        return "; ".join(_describe(e) for e in group.exceptions)
    if isinstance(err, MCPError):
        return err.message
    text = str(err)
    return f"{type(err).__name__}: {text}" if text else type(err).__name__


def _label(index: int, spec: McpServerSpec) -> str:
    """How errors name a server. Never includes env values, URL credentials or queries."""
    if spec.url is not None:
        parts = urlsplit(spec.url)
        netloc = parts.netloc.rsplit("@", 1)[-1]
        where = urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    else:
        where = " ".join(" ".join([spec.command or "", *spec.args]).split())
    if len(where) > 160:
        where = f"{where[:78]}...{where[-79:]}"  # keep the script name at the end
    return f"tools[{index}] ({where})"


def _default_errlog() -> tuple[TextIO, bool]:
    """Where server stderr goes: our stderr if it is a real file, else devnull.

    Returns (stream, owned). Subprocess stderr needs a real file descriptor, which
    pytest's capture or an embedding app may not provide.
    """
    for stream in (sys.stderr, sys.__stderr__):
        if stream is None:
            continue
        try:
            stream.fileno()
        except (AttributeError, OSError, ValueError):
            continue
        return stream, False
    return open(os.devnull, "w", encoding="utf-8"), True  # closed by open_tools


@dataclass
class _Server:
    label: str
    spec: McpServerSpec
    cwd: Path | None
    client: Client | None = None
    tools: list[WireTool] = field(default_factory=list[WireTool])


class _LoopThread:
    """An asyncio event loop running forever in a daemon thread."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._main, name="agent-forge-mcp", daemon=True)
        self._thread.start()

    def _main(self) -> None:
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_forever()
        finally:
            try:
                self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            finally:
                self.loop.close()

    def submit(self, coro: Coroutine[Any, Any, _T]) -> concurrent.futures.Future[_T]:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def close(self, timeout: float) -> None:
        if not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout)


class _Sessions:
    def __init__(
        self, servers: list[_Server], *, timeout: float, connect_timeout: float, errlog: TextIO
    ) -> None:
        self.servers = servers
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.errlog = errlog
        self._runner = _LoopThread()
        self._events: queue.Queue[tuple[int, BaseException | None]] = queue.Queue()
        self._stop = asyncio.Event()
        self._task: concurrent.futures.Future[None] | None = None
        self._atask: asyncio.Task[Any] | None = None
        self._closed = False
        self._connected = False

    # -- event-loop side ------------------------------------------------------------

    def _client(self, server: _Server) -> Client:
        spec = server.spec
        if spec.url is not None:
            return Client(spec.url, read_timeout_seconds=self.timeout)
        params = StdioServerParameters(
            command=spec.command or "",
            args=list(spec.args),
            env=dict(spec.env),  # merged over the SDK's minimal inherited environment
            cwd=server.cwd,
        )
        return Client(stdio_client(params, errlog=self.errlog), read_timeout_seconds=self.timeout)

    async def _serve(self) -> None:
        self._atask = asyncio.current_task()
        async with AsyncExitStack() as stack:
            for i, server in enumerate(self.servers):
                try:
                    client = await stack.enter_async_context(self._client(server))
                    server.tools = await _list_tools(client)
                    server.client = client
                except Exception as err:
                    self._events.put((i, err))
                    return  # the exit stack closes the servers opened so far
                self._events.put((i, None))
            await self._stop.wait()

    # -- caller side ----------------------------------------------------------------

    def connect(self) -> None:
        task = self._runner.submit(self._serve())
        self._task = task
        task.add_done_callback(lambda _: self._events.put((-1, None)))
        for server in self.servers:
            try:
                index, err = self._events.get(timeout=self.connect_timeout)
            except queue.Empty:
                raise ForgeError(
                    f"MCP server {server.label}: no answer after {self.connect_timeout:g} s "
                    "(starting, handshake or listing tools)"
                ) from None
            if index == -1:
                exc = task.exception() if not task.cancelled() else None
                reason = _describe(exc) if exc else "session task ended"
                raise ForgeError(f"MCP server {server.label}: cannot connect: {reason}")
            if err is not None:
                raise ForgeError(
                    f"MCP server {self.servers[index].label}: cannot connect: {_describe(err)}"
                ) from err
        self._connected = True

    def call(self, server: _Server, name: str, arguments: dict[str, Any]) -> ToolOutput:
        client = server.client
        if self._closed or client is None:
            return ToolOutput(f"MCP server {server.label} is closed", is_error=True)
        fut = self._runner.submit(
            client.call_tool(name, arguments, read_timeout_seconds=self.timeout)
        )
        try:
            result = fut.result(timeout=self.timeout + 5)
        except TimeoutError:
            fut.cancel()
            return ToolOutput(
                f"MCP server {server.label}: tool '{name}' timed out after {self.timeout:g} s",
                is_error=True,
            )
        except Exception as err:  # protocol errors are reported to the model, not raised
            return ToolOutput(
                f"MCP server {server.label}: tool '{name}' failed: {_describe(err)}",
                is_error=True,
            )
        return ToolOutput(render_result(result), is_error=result.is_error)

    def _cancel_serve(self, task: concurrent.futures.Future[None]) -> None:
        """Cancel the asyncio task itself, so waiting on `task` waits for its cleanup.

        (Cancelling the concurrent future marks it done at once, before the sessions and
        server processes have closed.)
        """
        atask = self._atask
        if atask is None:
            task.cancel()
        else:
            self._runner.loop.call_soon_threadsafe(atask.cancel)

    def close(self) -> None:
        self._closed = True
        task = self._task
        try:
            if task is not None and not task.done():
                if self._connected:
                    self._runner.loop.call_soon_threadsafe(self._stop.set)
                else:  # stuck connecting: cancel; the exit stack still closes what opened
                    self._cancel_serve(task)
                try:
                    task.result(timeout=CLOSE_TIMEOUT)
                except TimeoutError:
                    self._cancel_serve(task)
                    concurrent.futures.wait([task], timeout=CLOSE_TIMEOUT)
                    log.warning("MCP sessions did not close within %g s; cancelled", CLOSE_TIMEOUT)
                except concurrent.futures.CancelledError:
                    pass
                except Exception as err:
                    log.warning("error while closing MCP sessions: %s", _describe(err))
        finally:
            self._runner.close(CLOSE_TIMEOUT)


async def _list_tools(client: Client) -> list[WireTool]:
    tools: list[WireTool] = []
    cursor: str | None = None
    while True:
        page = await client.list_tools(cursor=cursor)
        tools.extend(page.tools)
        cursor = page.next_cursor
        if not cursor:
            return tools


@dataclass(frozen=True)
class McpTool:
    """One tool of a connected MCP server. Its output is untrusted data."""

    definition: ToolDef
    server: str
    _sessions: _Sessions = field(repr=False, compare=False)
    _server: _Server = field(repr=False, compare=False)

    def call(self, arguments: dict[str, Any]) -> ToolOutput:
        return self._sessions.call(self._server, self.definition.name, arguments)


def _tool_def(tool: WireTool) -> ToolDef:
    return ToolDef(
        name=tool.name,
        description=tool.description or tool.title or "",
        input_schema=dict(tool.input_schema),
    )


def _servers(source: Agent | Sequence[McpServerSpec], base_dir: Path | None) -> list[_Server]:
    if isinstance(source, Agent):
        specs = [t.mcp for t in source.spec.tools]
        check_hosts(source.spec.guardrails, None, [s.url for s in specs if s.url is not None])
        if base_dir is None:
            yaml_path = Path(source.source)
            base_dir = yaml_path.resolve().parent if yaml_path.is_file() else None
    else:
        specs = list(source)
    cwd = base_dir.resolve() if base_dir is not None else None
    return [_Server(_label(i, s), s, cwd) for i, s in enumerate(specs)]


def _registry(sessions: _Sessions) -> ToolRegistry:
    owner: dict[str, str] = {}
    registry = ToolRegistry()
    for server in sessions.servers:
        for wire in server.tools:
            if wire.name in owner:
                raise ForgeError(
                    f"MCP tool name '{wire.name}' is offered by both {owner[wire.name]} and "
                    f"{server.label}; tool names must be unique across an agent's servers"
                )
            owner[wire.name] = server.label
            registry.add(McpTool(_tool_def(wire), server.label, sessions, server))
    return registry


@contextmanager
def open_tools(
    source: Agent | Sequence[McpServerSpec],
    base_dir: Path | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    connect_timeout: float | None = None,
    errlog: TextIO | None = None,
) -> Generator[ToolRegistry, None, None]:
    """Connect to MCP servers and yield their tools as one `ToolRegistry`.

    `source` is an `Agent` (its `tools[*].mcp` entries) or a list of `McpServerSpec`.
    stdio servers start with cwd = the agent.yaml folder (or `base_dir`, which wins) and
    a minimal inherited environment plus `spec.env`. `url` servers use streamable HTTP;
    for an `Agent`, URLs are checked against `guardrails.allow_hosts` before connecting.

    `timeout` bounds each tool call; `connect_timeout` (default: `timeout`) bounds
    starting each server, its handshake and listing its tools. Sessions and server
    processes are closed when the block exits. Server stderr goes to `errlog`
    (default: this process's stderr).

    Raises `ForgeError` naming the server when one cannot connect or two servers offer
    the same tool name, and `PolicyError` when a URL host is not allowed.
    """
    servers = _servers(source, base_dir)
    if not servers:
        yield ToolRegistry()
        return
    with ExitStack() as stack:
        if errlog is None:
            errlog, owned = _default_errlog()
            if owned:
                stack.callback(errlog.close)
        sessions = _Sessions(
            servers,
            timeout=timeout,
            connect_timeout=connect_timeout if connect_timeout is not None else timeout,
            errlog=errlog,
        )
        stack.callback(sessions.close)
        sessions.connect()
        yield _registry(sessions)
