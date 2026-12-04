"""Turn an MCP `CallToolResult` into the plain text the agent loop sends to the model.

Non-text content is described in brackets, never dropped silently, so the model (and
whoever reads the trace) knows something was there.
"""

from __future__ import annotations

import json

from mcp.types import (
    AudioContent,
    CallToolResult,
    ContentBlock,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
)


def _approx_bytes(b64: str) -> int:
    return len(b64) * 3 // 4


def render_block(block: ContentBlock) -> str:
    if isinstance(block, TextContent):
        return block.text
    if isinstance(block, ImageContent):
        return f"[image not shown: {block.mime_type}, ~{_approx_bytes(block.data)} bytes]"
    if isinstance(block, AudioContent):
        return f"[audio not shown: {block.mime_type}, ~{_approx_bytes(block.data)} bytes]"
    if isinstance(block, ResourceLink):
        about = f": {block.description}" if block.description else ""
        return f"[resource link: {block.name} <{block.uri}>{about}]"
    # EmbeddedResource
    res = block.resource
    if isinstance(res, TextResourceContents):
        return f"[resource {res.uri}]\n{res.text}"
    mime = res.mime_type or "application/octet-stream"
    return f"[binary resource not shown: {res.uri}, {mime}, ~{_approx_bytes(res.blob)} bytes]"


def render_result(result: CallToolResult) -> str:
    parts = [render_block(b) for b in result.content]
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content, ensure_ascii=False))
    if not parts:
        return "tool reported an error without details" if result.is_error else ""
    return "\n".join(parts)
