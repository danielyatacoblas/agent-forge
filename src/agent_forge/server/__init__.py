"""HTTP server for `forge serve`: run agents over a small JSON + SSE API.

Needs the `serve` extra (fastapi, uvicorn). Contract: docs/serve.md.
"""

from __future__ import annotations

from agent_forge.server.app import (
    AdapterFactory,
    SessionLike,
    ToolsFactory,
    create_app,
    load_agents_dir,
)

__all__ = ["AdapterFactory", "SessionLike", "ToolsFactory", "create_app", "load_agents_dir"]
