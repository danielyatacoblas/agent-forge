"""MCP client: open an agent's MCP servers and expose their tools to the agent loop.

    with open_tools(agent) as tools:
        result = run(agent, "¿Hay martillos?", adapter, tools=tools)

Every use of the `mcp` SDK lives in this package. Tool output is untrusted data: it
reaches the model only inside a tool result, never as an instruction.
"""

from __future__ import annotations

from agent_forge.mcp._render import render_result
from agent_forge.mcp._session import CLOSE_TIMEOUT, DEFAULT_TIMEOUT, McpTool, open_tools

__all__ = ["CLOSE_TIMEOUT", "DEFAULT_TIMEOUT", "McpTool", "open_tools", "render_result"]
