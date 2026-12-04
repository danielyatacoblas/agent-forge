from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import Any

import pytest

from agent_forge.adapters import FakeAdapter, build_adapter
from agent_forge.cost import Ledger, Price, PriceTable
from agent_forge.errors import ForgeError, RunError
from agent_forge.guardrails import BudgetExceeded, PolicyError
from agent_forge.obs import TraceRecorder
from agent_forge.runtime import run, window
from agent_forge.spec import CAPABILITIES, PROVIDERS, load_agent, validate_data
from agent_forge.spec.models import MemorySpec
from agent_forge.tools import ToolRegistry, function_tool
from agent_forge.types import CompletionResponse, Message, TextPart, ToolCall, ToolResult, Usage
from tests.conftest import EXAMPLES


def _agent(**overrides: Any):
    data: dict[str, Any] = {
        "version": 1,
        "name": "demo",
        "model": {"provider": "fake", "id": "fake-1", "max_tokens": 256},
        "prompt": {"system": "SYS"},
    }
    data.update(overrides)
    return validate_data(data)


def _response(
    stop: Any, text: str = "", parts: tuple[Any, ...] | None = None
) -> CompletionResponse:
    return CompletionResponse(
        message=Message(role="assistant", parts=parts if parts is not None else (TextPart(text),)),
        usage=Usage(input_tokens=3, output_tokens=2),
        stop_reason=stop,
        provider="fake",
        model="fake-1",
    )


def test_single_turn_with_fake_adapter() -> None:
    adapter = FakeAdapter(["Hola!"])
    result = run(_agent(), "hola", adapter)

    assert result.output == "Hola!"
    assert result.steps == 1
    assert result.stop_reason == "end_turn"
    assert [m.role for m in result.messages] == ["user", "assistant"]
    req = adapter.requests[0]
    assert req.system == "SYS"
    assert req.model == "fake-1"
    assert req.max_tokens == 256
    assert req.cache_system is None


def test_basic_example_runs_on_fake() -> None:
    agent = load_agent(EXAMPLES / "basic.yaml")
    result = run(agent, "¿abren el domingo?", FakeAdapter())
    assert result.output == "[fake] ¿abren el domingo?"


def test_cache_setting_reaches_the_request() -> None:
    adapter = FakeAdapter()
    run(_agent(model={"provider": "fake", "id": "f", "cache": {"system": "1h"}}), "x", adapter)
    assert adapter.requests[0].cache_system == "1h"


def test_history_is_sent_and_windowed() -> None:
    history: list[Message] = []
    adapter = FakeAdapter()
    agent = _agent(memory={"type": "window", "max_turns": 2})
    for i in range(4):
        history = list(run(agent, f"q{i}", adapter, history).messages)
    sent = adapter.requests[-1].messages
    assert [m.text for m in sent if m.role == "user"] == ["q1", "q2", "q3"]
    assert sent[0].role == "user"


def test_memory_none_sends_only_the_new_turn() -> None:
    adapter = FakeAdapter()
    history = (Message.user("old"), Message(role="assistant", parts=(TextPart("a"),)))
    run(_agent(memory={"type": "none"}), "new", adapter, history)
    assert [m.text for m in adapter.requests[0].messages] == ["new"]


def test_window_never_starts_with_assistant() -> None:
    msgs = [
        Message.user("u1"),
        Message(role="assistant", parts=(TextPart("a1"),)),
        Message.user("u2"),
    ]
    assert window(msgs, MemorySpec(type="window", max_turns=1))[0].text == "u2"


def test_pause_is_resumed_and_usage_is_summed() -> None:
    adapter = FakeAdapter([_response("pause", "part 1 "), _response("end_turn", "part 2")])
    result = run(_agent(), "go", adapter)
    assert result.steps == 2
    assert result.output == "part 2"
    assert result.usage == Usage(input_tokens=6, output_tokens=4)
    assert len(adapter.requests[1].messages) == 2  # user + paused assistant turn


def test_step_cap_aborts() -> None:
    adapter = FakeAdapter([_response("pause")] * 5)
    with pytest.raises(RunError, match="max_steps=3"):
        run(_agent(guardrails={"max_steps": 3}), "go", adapter)
    assert len(adapter.requests) == 3


def _tool_call(name: str = "stock", args: dict[str, Any] | None = None, id: str = "t1"):
    return _response("tool_use", parts=(ToolCall(id=id, name=name, arguments=args or {}),))


@function_tool(
    "stock", "Stock by SKU", {"type": "object", "properties": {"sku": {"type": "string"}}}
)
def _stock(args: dict[str, Any]) -> str:
    return f"12 units of {args.get('sku', '?')}"


@function_tool("explode", "Always fails", {"type": "object"})
def _explode(args: dict[str, Any]) -> str:
    raise ValueError("boom")


def test_tool_loop_runs_the_tool_and_sends_the_result() -> None:
    adapter = FakeAdapter([_tool_call(args={"sku": "M16"}), _response("end_turn", "Hay 12.")])
    recorder = TraceRecorder()
    result = run(_agent(), "¿stock?", adapter, tools=ToolRegistry([_stock]), observers=[recorder])

    assert result.output == "Hay 12."
    assert result.steps == 2
    assert adapter.requests[0].tools[0].name == "stock"
    last_user = adapter.requests[1].messages[-1]
    assert last_user.role == "user"
    assert last_user.parts == (ToolResult(call_id="t1", content="12 units of M16"),)
    assert [s.type for s in recorder.steps] == ["llm", "tool_call", "tool_result", "llm"]


def test_tool_errors_and_unknown_tools_go_back_to_the_model() -> None:
    adapter = FakeAdapter([_tool_call("explode"), _tool_call("nope", id="t2"), "ok"])
    run(_agent(), "go", adapter, tools=ToolRegistry([_explode]))
    first = adapter.requests[1].messages[-1].parts[0]
    second = adapter.requests[2].messages[-1].parts[0]
    assert isinstance(first, ToolResult)
    assert first.is_error
    assert "ValueError: boom" in first.content
    assert isinstance(second, ToolResult)
    assert second.content == "unknown tool: nope"


def test_tool_output_is_truncated() -> None:
    @function_tool("big", "big", {"type": "object"})
    def big(args: dict[str, Any]) -> str:
        return "x" * 500

    adapter = FakeAdapter([_tool_call("big"), "ok"])
    run(_agent(guardrails={"tool_output_max_chars": 100}), "go", adapter, tools=ToolRegistry([big]))
    part = adapter.requests[1].messages[-1].parts[0]
    assert isinstance(part, ToolResult)
    assert part.content.startswith("x" * 100)
    assert "truncated by Agent Forge: 400 chars" in part.content


@pytest.mark.parametrize(("answer", "ran"), [(True, True), (False, False), (None, False)])
def test_require_approval(answer: bool | None, ran: bool) -> None:
    seen: list[str] = []

    def ask(call: ToolCall) -> bool:
        seen.append(call.name)
        return bool(answer)

    approve = None if answer is None else ask
    adapter = FakeAdapter([_tool_call(), "ok"])
    run(
        _agent(guardrails={"require_approval": ["stock"]}),
        "go",
        adapter,
        tools=ToolRegistry([_stock]),
        approve=approve,
    )
    part = adapter.requests[1].messages[-1].parts[0]
    assert isinstance(part, ToolResult)
    assert (not part.is_error) is ran
    if not ran:
        assert "not approve" in part.content
    assert seen == ([] if answer is None else ["stock"])


def test_declared_tools_need_a_registry() -> None:
    agent = _agent(tools=[{"mcp": {"url": "http://localhost:8808/mcp"}}])
    with pytest.raises(RunError, match="declares tools but none were provided"):
        run(agent, "go", FakeAdapter())


def _priced_table(input_price: float, output_price: float) -> PriceTable:
    return PriceTable(
        [
            Price(
                provider="fake",
                model="*",
                input=input_price,
                output=output_price,
                source="test",
                checked=dt.date(2026, 12, 3),
                verified=True,
            )
        ]
    )


def test_budget_cap_aborts_the_run() -> None:
    # 1M input tokens at $1/M = $1 per call; cap $1.5 trips on the second call.
    usage = Usage(input_tokens=1_000_000)
    script = [
        replace(_tool_call(), usage=usage),
        replace(_tool_call(id="t2"), usage=usage),
        "never",
    ]
    adapter = FakeAdapter(script, usage=usage)
    with pytest.raises(BudgetExceeded, match=r"exceeds guardrails.max_usd_per_run=\$1.5"):
        run(
            _agent(guardrails={"max_usd_per_run": 1.5}),
            "go",
            adapter,
            tools=ToolRegistry([_stock]),
            prices=_priced_table(1.0, 0.0),
        )
    assert len(adapter.requests) == 2


def test_budget_needs_a_price() -> None:
    with pytest.raises(RunError, match="no price for fake/fake-1"):
        run(
            _agent(guardrails={"max_usd_per_run": 1}),
            "go",
            FakeAdapter(),
            prices=PriceTable([]),
        )


def test_cost_is_estimated_and_recorded_in_the_ledger() -> None:
    ledger = Ledger(":memory:")
    adapter = FakeAdapter(usage=Usage(input_tokens=1000, output_tokens=500))
    result = run(
        _agent(), "go", adapter, prices=_priced_table(2.0, 10.0), ledger=ledger, run_id="r1"
    )
    assert result.cost_usd == pytest.approx(0.007)
    rows = ledger.rows("r1")
    assert len(rows) == 1
    assert rows[0].cost_usd == pytest.approx(0.007)
    assert rows[0].price_source == {"url": "test", "checked": "2026-12-03", "verified": True}
    assert ledger.total_usd() == pytest.approx(0.007)


def test_blocked_and_unlisted_hosts_are_refused() -> None:
    class Remote(FakeAdapter):
        endpoint_host = "api.example.com"

    agent = _agent(guardrails={"allow_hosts": ["api.anthropic.com"]})
    with pytest.raises(PolicyError, match=r"not in guardrails\.allow_hosts"):
        run(agent, "go", Remote())

    class Local(FakeAdapter):
        endpoint_host = "localhost"

    assert run(agent, "go", Local()).output == "[fake] go"  # loopback is always allowed

    class DeepSeek(FakeAdapter):
        endpoint_host = "api.deepseek.com"

    with pytest.raises(PolicyError, match="blocked by data policy"):
        run(_agent(), "go", DeepSeek())


def test_output_violations_are_reported() -> None:
    agent = _agent(guardrails={"max_output_chars": 5, "deny_patterns": [r"\bsecret\b"]})
    result = run(agent, "go", FakeAdapter(["a secret answer"]))
    assert len(result.violations) == 2


def test_summary_memory_summarizes_older_turns() -> None:
    history: list[Message] = []
    for i in range(3):
        history += [Message.user(f"q{i}"), Message(role="assistant", parts=(TextPart(f"a{i}"),))]
    adapter = FakeAdapter(["- user asked q0", "final"])
    agent = _agent(memory={"type": "summary", "max_turns": 1})
    result = run(agent, "q3", adapter, history)

    summary_req, main_req = adapter.requests
    assert "user: q0" in summary_req.messages[0].text
    assert "<conversation_summary>" in main_req.system
    assert "- user asked q0" in main_req.system
    assert [m.text for m in main_req.messages] == ["q2", "a2", "q3"]
    assert result.steps == 2


def test_observer_sees_errors() -> None:
    recorder = TraceRecorder()
    with pytest.raises(RunError):
        run(
            _agent(guardrails={"max_steps": 1}),
            "go",
            FakeAdapter([_response("pause")]),
            observers=[recorder],
        )
    assert recorder.error is not None
    assert "max_steps=1" in recorder.error


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_terminal_stops_are_returned_not_raised(stop: Any) -> None:
    result = run(_agent(), "go", FakeAdapter([_response(stop, "partial")]))
    assert result.stop_reason == stop
    assert result.output == "partial"


def test_build_adapter() -> None:
    assert build_adapter("fake").provider == "fake"
    assert build_adapter("anthropic").provider == "anthropic"  # no network until complete()
    with pytest.raises(ForgeError, match="unknown provider"):
        build_adapter("openai")


def test_capability_table_covers_every_provider() -> None:
    assert set(CAPABILITIES) == set(PROVIDERS)
    for name in ("fake", "anthropic"):
        assert build_adapter(name).capabilities == CAPABILITIES[name]
