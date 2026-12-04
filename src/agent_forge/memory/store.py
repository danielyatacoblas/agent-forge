"""SQLite session store so `forge chat --session NAME` survives restarts.

Only neutral text parts are stored. Provider raw blocks (e.g. thinking) are dropped, so a
resumed session replays plain text, which every provider accepts.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from agent_forge.types import Message, Part, TextPart, ToolCall, ToolResult

DEFAULT_SESSIONS = Path(".forge") / "sessions.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session TEXT NOT NULL,
    role TEXT NOT NULL,
    parts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_session ON messages(session);
"""


def _encode(part: Part) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    if isinstance(part, ToolCall):
        return {"type": "tool_call", "id": part.id, "name": part.name, "arguments": part.arguments}
    return {
        "type": "tool_result",
        "call_id": part.call_id,
        "content": part.content,
        "is_error": part.is_error,
    }


def _decode(data: dict[str, Any]) -> Part:
    if data["type"] == "text":
        return TextPart(data["text"])
    if data["type"] == "tool_call":
        return ToolCall(data["id"], data["name"], data["arguments"])
    return ToolResult(data["call_id"], data["content"], data["is_error"])


class SessionStore:
    def __init__(self, path: str | Path = DEFAULT_SESSIONS) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Callers serialize access (the server holds a lock); allow use across threads.
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def load(self, session: str) -> list[Message]:
        rows = self._db.execute(
            "SELECT role, parts FROM messages WHERE session = ? ORDER BY id", (session,)
        ).fetchall()
        return [
            Message(role=role, parts=tuple(_decode(p) for p in json.loads(parts)))
            for role, parts in rows
        ]

    def append(self, session: str, messages: list[Message]) -> None:
        self._db.executemany(
            "INSERT INTO messages (session, role, parts) VALUES (?, ?, ?)",
            [
                (session, m.role, json.dumps([_encode(p) for p in m.parts], ensure_ascii=False))
                for m in messages
            ],
        )
        self._db.commit()

    def clear(self, session: str) -> None:
        self._db.execute("DELETE FROM messages WHERE session = ?", (session,))
        self._db.commit()
