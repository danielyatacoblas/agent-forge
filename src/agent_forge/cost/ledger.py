"""Cost ledger: one SQLite row per model call."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_forge.types import Usage

DEFAULT_LEDGER = Path(".forge") / "ledger.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    run_id TEXT NOT NULL,
    agent TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cache_write_tokens INTEGER NOT NULL,
    cache_read_tokens INTEGER NOT NULL,
    cost_usd REAL,
    price_source TEXT
);
CREATE INDEX IF NOT EXISTS calls_run ON calls(run_id);
"""


@dataclass(frozen=True)
class LedgerRow:
    ts: str
    run_id: str
    agent: str
    provider: str
    model: str
    usage: Usage
    cost_usd: float | None
    price_source: dict[str, Any] | None


class Ledger:
    """Append-only call log. `:memory:` works for tests."""

    def __init__(self, path: str | Path = DEFAULT_LEDGER) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Callers serialize access (the server holds a lock); allow use across threads.
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def record(
        self,
        *,
        run_id: str,
        agent: str,
        provider: str,
        model: str,
        usage: Usage,
        cost_usd: float | None,
        price_source: dict[str, Any] | None,
        ts: dt.datetime | None = None,
    ) -> None:
        when = (ts or dt.datetime.now(dt.UTC)).isoformat(timespec="seconds")
        self._db.execute(
            "INSERT INTO calls (ts, run_id, agent, provider, model, input_tokens, output_tokens,"
            " cache_write_tokens, cache_read_tokens, cost_usd, price_source)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                when,
                run_id,
                agent,
                provider,
                model,
                usage.input_tokens,
                usage.output_tokens,
                usage.cache_write_tokens,
                usage.cache_read_tokens,
                cost_usd,
                json.dumps(price_source) if price_source else None,
            ),
        )
        self._db.commit()

    def rows(self, run_id: str | None = None, limit: int = 1000) -> list[LedgerRow]:
        sql = (
            "SELECT ts, run_id, agent, provider, model, input_tokens, output_tokens,"
            " cache_write_tokens, cache_read_tokens, cost_usd, price_source FROM calls"
        )
        args: tuple[Any, ...] = ()
        if run_id is not None:
            sql += " WHERE run_id = ?"
            args = (run_id,)
        sql += " ORDER BY id DESC LIMIT ?"
        out: list[LedgerRow] = []
        for r in self._db.execute(sql, (*args, limit)).fetchall():
            out.append(
                LedgerRow(
                    ts=r[0],
                    run_id=r[1],
                    agent=r[2],
                    provider=r[3],
                    model=r[4],
                    usage=Usage(r[5], r[6], r[7], r[8]),
                    cost_usd=r[9],
                    price_source=json.loads(r[10]) if r[10] else None,
                )
            )
        return out

    def total_usd(self, run_id: str | None = None) -> float:
        sql = "SELECT COALESCE(SUM(cost_usd), 0) FROM calls"
        args: tuple[Any, ...] = ()
        if run_id is not None:
            sql += " WHERE run_id = ?"
            args = (run_id,)
        return float(self._db.execute(sql, args).fetchone()[0])
