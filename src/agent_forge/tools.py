"""Tools the agent loop can call: local functions or MCP tools behind one interface.

Tool output is untrusted data. The runtime never follows instructions found in it;
it only forwards it to the model inside a tool result.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from agent_forge.types import ToolDef

if TYPE_CHECKING:
    from agent_forge.spec.loader import Agent


@dataclass(frozen=True)
class ToolOutput:
    content: str
    is_error: bool = False


class Tool(Protocol):
    @property
    def definition(self) -> ToolDef: ...

    def call(self, arguments: dict[str, Any]) -> ToolOutput: ...


@dataclass(frozen=True)
class FunctionTool:
    """A local Python function exposed as a tool (tests, templates, small helpers)."""

    definition: ToolDef
    fn: Callable[[dict[str, Any]], str]

    def call(self, arguments: dict[str, Any]) -> ToolOutput:
        try:
            return ToolOutput(self.fn(arguments))
        except Exception as err:  # a failing tool is reported to the model, not raised
            return ToolOutput(f"{type(err).__name__}: {err}", is_error=True)


def function_tool(
    name: str, description: str, input_schema: dict[str, Any]
) -> Callable[[Callable[[dict[str, Any]], str]], FunctionTool]:
    """Decorator: `@function_tool("stock", "Stock by SKU", {...})`."""

    def wrap(fn: Callable[[dict[str, Any]], str]) -> FunctionTool:
        return FunctionTool(ToolDef(name, description, input_schema), fn)

    return wrap


class ToolRegistry:
    """Tools available to one run, by name. Duplicate names are an error."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.add(tool)

    def add(self, tool: Tool) -> None:
        name = tool.definition.name
        if name in self._tools:
            raise ValueError(f"duplicate tool name: {name}")
        self._tools[name] = tool

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def definitions(self) -> tuple[ToolDef, ...]:
        return tuple(t.definition for t in self._tools.values())

    def call(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        tool = self._tools.get(name)
        if tool is None:
            return ToolOutput(f"unknown tool: {name}", is_error=True)
        return tool.call(arguments)


@contextlib.contextmanager
def open_agent_tools(agent: Agent) -> Generator[ToolRegistry]:
    """Open the agent's MCP servers (if any) for the duration of the block."""
    if not agent.spec.tools:
        yield ToolRegistry()
        return
    from agent_forge.mcp import open_tools

    with open_tools(agent) as registry:
        yield registry
