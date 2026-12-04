"""Versioned price table: list price + source + date for every model."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml

from agent_forge.types import Usage

MAX_PRICE_AGE_DAYS = 90


@dataclass(frozen=True)
class Price:
    provider: str
    model: str
    input: float
    output: float
    source: str
    checked: dt.date
    verified: bool
    cache_read: float | None = None
    cache_write_5m: float | None = None
    cache_write_1h: float | None = None
    valid_until: dt.date | None = None
    note: str = ""

    @property
    def source_ref(self) -> dict[str, Any]:
        """The `price_source` object written to traces and the ledger."""
        return {
            "url": self.source,
            "checked": self.checked.isoformat(),
            "verified": self.verified,
        }

    def age_days(self, today: dt.date) -> int:
        return (today - self.checked).days


@dataclass(frozen=True)
class CostEstimate:
    usd: float
    price: Price

    @property
    def source_ref(self) -> dict[str, Any]:
        return self.price.source_ref


def cost_usd(usage: Usage, price: Price, cache_ttl: Literal["5m", "1h"] | None = None) -> float:
    """List-price estimate. Unknown cache prices fall back to the input price."""
    write_rate = price.cache_write_1h if cache_ttl == "1h" else price.cache_write_5m
    total = (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens
        * (price.cache_read if price.cache_read is not None else price.input)
        + usage.cache_write_tokens * (write_rate if write_rate is not None else price.input)
    )
    return round(total / 1_000_000, 8)


def _date(value: Any) -> dt.date:
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


class PriceTable:
    def __init__(self, prices: list[Price]) -> None:
        self.prices = prices
        self._index = {(p.provider, p.model): p for p in prices}

    @classmethod
    def load(cls, path: str | Path | None = None) -> PriceTable:
        """Load `path`, or the packaged prices.yaml."""
        if path is None:
            text = resources.files("agent_forge.cost").joinpath("prices.yaml").read_text("utf-8")
        else:
            text = Path(path).read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        prices: list[Price] = []
        for row in data["models"]:
            prices.append(
                Price(
                    provider=str(row["provider"]),
                    model=str(row["model"]),
                    input=float(row["input"]),
                    output=float(row["output"]),
                    source=str(row["source"]),
                    checked=_date(row["checked"]),
                    verified=bool(row.get("verified", False)),
                    cache_read=_opt_float(row.get("cache_read")),
                    cache_write_5m=_opt_float(row.get("cache_write_5m")),
                    cache_write_1h=_opt_float(row.get("cache_write_1h")),
                    valid_until=_date(row["valid_until"]) if row.get("valid_until") else None,
                    note=str(row.get("note", "")),
                )
            )
        return cls(prices)

    def get(self, provider: str, model: str) -> Price | None:
        """Exact (provider, model), else the provider's '*' entry, else None."""
        return self._index.get((provider, model)) or self._index.get((provider, "*"))

    def estimate(
        self,
        provider: str,
        model: str,
        usage: Usage,
        cache_ttl: Literal["5m", "1h"] | None = None,
    ) -> CostEstimate | None:
        price = self.get(provider, model)
        if price is None:
            return None
        return CostEstimate(cost_usd(usage, price, cache_ttl), price)

    def stale(self, today: dt.date, max_age_days: int = MAX_PRICE_AGE_DAYS) -> list[Price]:
        """Entries to re-check: older than `max_age_days` or past `valid_until`."""
        return [
            p
            for p in self.prices
            if p.age_days(today) > max_age_days or (p.valid_until and today > p.valid_until)
        ]


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)
