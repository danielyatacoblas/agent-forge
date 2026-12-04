"""Tiny MCP server: keyword search over ./knowledge/*.md. No index, no cost.

Run by the agent through stdio (see agent.yaml). Replace it with a real retrieval MCP
server when you have one.
"""

from __future__ import annotations

import re
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

KNOWLEDGE = Path(__file__).resolve().parent.parent / "knowledge"
server = MCPServer("docs-search", log_level="WARNING")


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2}


@server.tool(structured_output=False)
def buscar_docs(query: str) -> str:
    """Search the knowledge base. Returns up to 3 file names with a matching line."""
    terms = _words(query)
    scored: list[tuple[int, str, str]] = []
    for path in sorted(KNOWLEDGE.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        score = len(terms & _words(text))
        if score:
            line = next((ln for ln in text.splitlines() if terms & _words(ln)), "")
            scored.append((score, path.name, line.strip()))
    if not scored:
        return "No documents match."
    scored.sort(key=lambda s: (-s[0], s[1]))
    return "\n".join(f"{name}: {line}" for _, name, line in scored[:3])


@server.tool(structured_output=False)
def leer_doc(nombre: str) -> str:
    """Full text of one document from the knowledge base, by file name."""
    path = (KNOWLEDGE / nombre).resolve()
    if path.parent != KNOWLEDGE or not path.is_file():
        raise ToolError(f"Document not found: {nombre}")
    return path.read_text(encoding="utf-8")


if __name__ == "__main__":
    server.run()
