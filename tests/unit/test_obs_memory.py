from __future__ import annotations

from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_forge.adapters import FakeAdapter
from agent_forge.cost import PriceTable
from agent_forge.memory import SessionStore, split_history
from agent_forge.obs import OtelObserver, TraceRecorder, make_tracer, trace_source
from agent_forge.runtime import run
from agent_forge.spec import validate_data
from agent_forge.spec.models import MemorySpec
from agent_forge.tools import ToolRegistry, function_tool
from agent_forge.types import CompletionResponse, Message, TextPart, ToolCall, ToolResult, Usage

CONTRACT_STEP_KEYS = {
    "type",
    "provider",
    "model",
    "started_ms",
    "duration_ms",
    "tokens_in",
    "tokens_out",
    "cost_usd_estimated",
    "price_source",
    "content",
    "data",
}


def _agent() -> Any:
    return validate_data(
        {
            "version": 1,
            "name": "demo",
            "model": {"provider": "fake", "id": "fake-1"},
            "prompt": {"system": "SYS"},
        }
    )


@function_tool("stock", "Stock", {"type": "object"})
def _stock(args: dict[str, Any]) -> str:
    return "12"


def _tool_then_answer() -> FakeAdapter:
    call = CompletionResponse(
        message=Message(role="assistant", parts=(ToolCall("t1", "stock", {"sku": "A"}),)),
        usage=Usage(100, 20),
        stop_reason="tool_use",
        provider="fake",
        model="fake-1",
    )
    return FakeAdapter([call, "Hay 12."], usage=Usage(150, 10))


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("fake", "x", "synthetic"),
        ("ollama", "deepseek-r1:8b", "ollama:deepseek-r1:8b"),
        ("anthropic", "claude-haiku-5-5", "live:anthropic:claude-haiku-5-5"),
    ],
)
def test_trace_source_is_honest(provider: str, model: str, expected: str) -> None:
    assert trace_source(provider, model) == expected


def test_trace_matches_the_demo_contract() -> None:
    recorder = TraceRecorder()
    run(
        _agent(), "¿stock?", _tool_then_answer(), tools=ToolRegistry([_stock]), observers=[recorder]
    )
    haiku = PriceTable.load().get("anthropic", "claude-haiku-5-5")
    trace = recorder.to_trace(id="t", title="T", source="synthetic", equivalent=haiku)

    assert set(trace) == {"id", "title", "source", "input", "steps", "output", "metrics"}
    assert trace["input"] == "¿stock?"
    assert trace["output"] == "Hay 12."
    assert [s["type"] for s in trace["steps"]] == ["llm", "tool_call", "tool_result", "llm"]
    for step in trace["steps"]:
        assert set(step) == CONTRACT_STEP_KEYS
    assert trace["steps"][0]["tokens_in"] == 100
    assert trace["steps"][1]["data"]["arguments"] == {"sku": "A"}
    assert trace["steps"][2]["content"] == "12"

    m = trace["metrics"]
    assert m["tokens_total"] == 100 + 20 + 150 + 10
    assert m["cost_usd_estimated"] == 0
    assert m["ttft_ms"] is None  # fake adapter does not stream
    eq = m["equivalent_cost"]
    assert eq["label"] == "estimate"
    assert eq["model"] == "claude-haiku-5-5"
    # (250 * 0.10 + 30 * 0.50) / 1M
    assert eq["cost_usd_estimated"] == pytest.approx(0.00004)
    assert eq["price_source"]["url"].startswith("https://")


def test_ttft_comes_from_streaming_adapters() -> None:
    resp = CompletionResponse(
        message=Message(role="assistant", parts=(TextPart("hi"),)),
        usage=Usage(1, 1),
        stop_reason="end_turn",
        provider="fake",
        model="fake-1",
        metadata={"ttft_ms": 42},
    )
    recorder = TraceRecorder()
    run(_agent(), "x", FakeAdapter([resp]), observers=[recorder])
    assert recorder.to_trace(id="a", title="a", source="synthetic")["metrics"]["ttft_ms"] >= 42


def test_otel_spans_have_tokens_and_cost() -> None:
    exporter = InMemorySpanExporter()
    observer = OtelObserver(make_tracer(span_exporter=exporter))
    run(_agent(), "x", _tool_then_answer(), tools=ToolRegistry([_stock]), observers=[observer])

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"forge.run", "chat fake-1", "execute_tool stock"}
    run_span = spans["forge.run"]
    assert run_span.attributes is not None
    assert run_span.attributes["gen_ai.usage.input_tokens"] == 250
    assert run_span.attributes["forge.cost_usd"] == 0
    tool = spans["execute_tool stock"]
    assert tool.parent is not None
    assert run_span.context is not None
    assert tool.parent.span_id == run_span.context.span_id


def test_split_history_keeps_user_first() -> None:
    msgs = [
        Message.user("u1"),
        Message(role="assistant", parts=(TextPart("a1"),)),
        Message.user("u2"),
        Message(role="assistant", parts=(TextPart("a2"),)),
    ]
    older, recent = split_history(msgs, MemorySpec(type="window", max_turns=1))
    assert [m.text for m in older] == ["u1", "a1"]
    assert [m.text for m in recent] == ["u2", "a2"]
    assert split_history(msgs, MemorySpec(type="none")) == ([], [])


def test_session_store_roundtrip() -> None:
    store = SessionStore(":memory:")
    msgs = [
        Message.user("hola"),
        Message(
            role="assistant",
            parts=(TextPart("busco"), ToolCall("t1", "stock", {"sku": "A"})),
            raw=({"type": "thinking"},),
            raw_provider="anthropic",
        ),
        Message(role="user", parts=(ToolResult("t1", "12", False),)),
    ]
    store.append("s1", msgs)
    loaded = store.load("s1")
    assert [m.parts for m in loaded] == [m.parts for m in msgs]
    assert loaded[1].raw is None  # provider blocks are not persisted
    assert store.load("other") == []
    store.clear("s1")
    assert store.load("s1") == []
