from __future__ import annotations

import datetime as dt
import warnings
from pathlib import Path

import pytest

from agent_forge.cost import MAX_PRICE_AGE_DAYS, Ledger, Price, PriceTable, cost_usd
from agent_forge.types import Usage

TODAY = dt.date(2026, 12, 3)


def _price(**kw: object) -> Price:
    base: dict[str, object] = {
        "provider": "anthropic",
        "model": "m",
        "input": 1.0,
        "output": 5.0,
        "source": "https://example.test/pricing",
        "checked": TODAY,
        "verified": True,
    }
    base.update(kw)
    return Price(**base)  # type: ignore[arg-type]


def test_packaged_table_loads_with_sources_and_dates() -> None:
    table = PriceTable.load()
    haiku = table.get("anthropic", "claude-haiku-5-5")
    assert haiku is not None
    assert (haiku.input, haiku.output, haiku.cache_read) == (0.10, 0.50, 0.01)
    assert haiku.source.startswith("https://")
    for p in table.prices:
        assert p.source
        assert isinstance(p.checked, dt.date)


def test_unverified_prices_are_flagged() -> None:
    table = PriceTable.load()
    gemini = table.get("gemini-vertex", "gemini-3.8-flash")
    deepseek = table.get("deepseek-vertex", "deepseek-v4.1-flash-maas")
    assert gemini is not None
    assert deepseek is not None
    assert not gemini.verified
    assert not deepseek.verified
    assert gemini.valid_until == dt.date(2026, 12, 31)


def test_wildcard_and_missing_models() -> None:
    table = PriceTable.load()
    ollama = table.get("ollama", "deepseek-r1:8b")
    assert ollama is not None
    assert ollama.input == 0
    assert table.get("anthropic", "claude-unknown") is None


def test_cost_arithmetic_with_fixed_prices() -> None:
    price = _price(cache_read=0.1, cache_write_5m=1.25, cache_write_1h=2.0)
    usage = Usage(
        input_tokens=1_000_000,
        output_tokens=200_000,
        cache_read_tokens=500_000,
        cache_write_tokens=100_000,
    )
    # 1.0 + 1.0 + 0.05 + 0.125 (5m) = 2.175
    assert cost_usd(usage, price) == pytest.approx(2.175)
    # 1h writes: 0.2 instead of 0.125
    assert cost_usd(usage, price, "1h") == pytest.approx(2.25)


def test_unknown_cache_prices_fall_back_to_input() -> None:
    usage = Usage(cache_read_tokens=1_000_000, cache_write_tokens=1_000_000)
    assert cost_usd(usage, _price()) == pytest.approx(2.0)


def test_stale_detection() -> None:
    old = _price(model="old", checked=TODAY - dt.timedelta(days=MAX_PRICE_AGE_DAYS + 1))
    expired = _price(model="expired", valid_until=TODAY - dt.timedelta(days=1))
    fresh = _price(model="fresh")
    stale = PriceTable([old, expired, fresh]).stale(TODAY)
    assert [p.model for p in stale] == ["old", "expired"]


def test_packaged_prices_age_warning() -> None:
    """Warns (does not fail) when a packaged price needs re-checking. Re-check before spending."""
    stale = PriceTable.load().stale(dt.date.today())
    if stale:
        names = ", ".join(f"{p.provider}/{p.model} (checked {p.checked})" for p in stale)
        warnings.warn(f"prices.yaml entries to re-check: {names}", stacklevel=1)


def test_load_custom_file(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text(
        "models:\n"
        "  - {provider: x, model: y, input: 1, output: 2, source: s, checked: 2026-01-01}\n",
        encoding="utf-8",
    )
    price = PriceTable.load(f).get("x", "y")
    assert price is not None
    assert not price.verified


def test_ledger_roundtrip(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "sub" / "ledger.sqlite")
    ledger.record(
        run_id="a",
        agent="demo",
        provider="ollama",
        model="m",
        usage=Usage(10, 5),
        cost_usd=0.0,
        price_source=None,
    )
    ledger.record(
        run_id="b",
        agent="demo",
        provider="anthropic",
        model="claude-haiku-5-5",
        usage=Usage(1000, 100),
        cost_usd=0.00015,
        price_source={"url": "u", "checked": "2026-11-05", "verified": True},
    )
    assert [r.run_id for r in ledger.rows()] == ["b", "a"]
    assert ledger.rows("a")[0].usage == Usage(10, 5)
    assert ledger.total_usd() == pytest.approx(0.00015)
    assert ledger.total_usd("a") == 0
    ledger.close()
