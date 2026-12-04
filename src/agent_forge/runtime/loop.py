"""The agent loop. Deliberately small: no graph engine, one function, explicit caps.

One run = one user turn: call the model, run the tools it asks for, repeat until it
answers, a cap trips, or it stops for another reason.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache

from agent_forge.adapters.base import ChatAdapter
from agent_forge.cost.ledger import Ledger
from agent_forge.cost.prices import CostEstimate, PriceTable
from agent_forge.errors import RunError
from agent_forge.guardrails import (
    BudgetExceeded,
    check_hosts,
    limit_tool_output,
    output_violations,
)
from agent_forge.memory import SUMMARY_SYSTEM, split_history, transcript, with_summary
from agent_forge.obs.trace import Observer
from agent_forge.spec.loader import Agent
from agent_forge.tools import ToolOutput, ToolRegistry
from agent_forge.types import (
    CompletionRequest,
    CompletionResponse,
    Message,
    Part,
    StopReason,
    ToolCall,
    ToolResult,
    Usage,
)

Approver = Callable[[ToolCall], bool]


@dataclass(frozen=True)
class RunResult:
    output: str
    messages: tuple[Message, ...]
    responses: tuple[CompletionResponse, ...]
    usage: Usage
    steps: int
    stop_reason: StopReason
    cost_usd: float = 0.0
    run_id: str = ""
    violations: tuple[str, ...] = field(default=())
    new_messages: tuple[Message, ...] = field(default=())
    """Messages this run added (the user turn onward): append these to stored history."""


@cache
def default_prices() -> PriceTable:
    return PriceTable.load()


class _Run:
    """State of one run. Kept private; `run()` is the public entry point."""

    def __init__(
        self,
        agent: Agent,
        adapter: ChatAdapter,
        tools: ToolRegistry,
        prices: PriceTable,
        ledger: Ledger | None,
        observers: Sequence[Observer],
        approve: Approver | None,
        run_id: str,
    ) -> None:
        self.agent = agent
        self.spec = agent.spec
        self.adapter = adapter
        self.tools = tools
        self.prices = prices
        self.ledger = ledger
        self.observers = observers
        self.approve = approve
        self.run_id = run_id
        self.t0 = time.perf_counter()
        self.usage = Usage()
        self.cost = 0.0
        self.responses: list[CompletionResponse] = []
        self.calls = 0

    def now_ms(self) -> int:
        return int((time.perf_counter() - self.t0) * 1000)

    def call_model(self, request: CompletionRequest) -> CompletionResponse:
        """One model call: timed, priced, recorded, budget-checked."""
        caps = self.spec.guardrails
        if self.calls >= caps.max_steps:
            raise RunError(f"stopped after max_steps={caps.max_steps} without a final answer")
        self.calls += 1
        started = self.now_ms()
        response = self.adapter.complete(request)
        duration = self.now_ms() - started

        estimate: CostEstimate | None = self.prices.estimate(
            response.provider, request.model, response.usage, request.cache_system
        )
        self.usage += response.usage
        self.cost += estimate.usd if estimate else 0.0
        self.responses.append(response)
        for obs in self.observers:
            obs.on_llm(
                request=request,
                response=response,
                started_ms=started,
                duration_ms=duration,
                cost=estimate,
            )
        if self.ledger is not None:
            self.ledger.record(
                run_id=self.run_id,
                agent=self.spec.name,
                provider=response.provider,
                model=request.model,
                usage=response.usage,
                cost_usd=estimate.usd if estimate else None,
                price_source=estimate.source_ref if estimate else None,
            )
        if caps.max_usd_per_run is not None and self.cost > caps.max_usd_per_run:
            raise BudgetExceeded(
                f"run cost ${self.cost:.6f} exceeds guardrails.max_usd_per_run="
                f"${caps.max_usd_per_run}"
            )
        return response

    def run_tool(self, call: ToolCall) -> ToolResult:
        started = self.now_ms()
        approved = True
        if call.name in self.spec.guardrails.require_approval:
            approved = bool(self.approve and self.approve(call))
        if not approved:
            output = ToolOutput(
                f"tool '{call.name}' was not run: a human did not approve it", is_error=True
            )
        else:
            output = self.tools.call(call.name, call.arguments)
            output = ToolOutput(
                limit_tool_output(output.content, self.spec.guardrails.tool_output_max_chars),
                output.is_error,
            )
        duration = self.now_ms() - started
        for obs in self.observers:
            obs.on_tool(
                call=call,
                output=output,
                started_ms=started,
                duration_ms=duration,
                approved=approved,
            )
        return ToolResult(call_id=call.id, content=output.content, is_error=output.is_error)

    def request(self, system: str, messages: Sequence[Message]) -> CompletionRequest:
        m = self.spec.model
        return CompletionRequest(
            model=m.id,
            system=system,
            messages=tuple(messages),
            max_tokens=m.max_tokens,
            tools=self.tools.definitions(),
            cache_system=m.cache.system if m.cache else None,
        )

    def summarize(self, older: Sequence[Message]) -> str:
        text = transcript(older)
        if not text:
            return ""
        req = CompletionRequest(
            model=self.spec.model.id,
            system=SUMMARY_SYSTEM,
            messages=(Message.user(text),),
            max_tokens=min(1024, self.spec.model.max_tokens),
        )
        return self.call_model(req).message.text


def run(
    agent: Agent,
    user_input: str,
    adapter: ChatAdapter,
    history: Sequence[Message] = (),
    *,
    tools: ToolRegistry | None = None,
    prices: PriceTable | None = None,
    ledger: Ledger | None = None,
    observers: Sequence[Observer] = (),
    approve: Approver | None = None,
    run_id: str | None = None,
) -> RunResult:
    """Run one user turn to completion and return the new conversation state.

    `tools` must hold the agent's tools when its spec declares any (the CLI opens MCP
    servers with `agent_forge.mcp.open_tools`). Tools in `require_approval` run only if
    `approve(call)` returns True. Raises `RunError` (incl. `BudgetExceeded`) when a cap
    trips and `PolicyError` when a destination is not allowed.
    """
    spec = agent.spec
    registry = tools if tools is not None else ToolRegistry()
    if spec.tools and len(registry) == 0:
        raise RunError(
            "this agent declares tools but none were provided; open its MCP servers with "
            "agent_forge.mcp.open_tools(agent) or use the forge CLI"
        )
    check_hosts(
        spec.guardrails,
        adapter.endpoint_host,
        [t.mcp.url for t in spec.tools if t.mcp.url is not None],
    )
    table = prices if prices is not None else default_prices()
    if (
        spec.guardrails.max_usd_per_run is not None
        and table.get(adapter.provider, spec.model.id) is None
    ):
        raise RunError(
            f"no price for {adapter.provider}/{spec.model.id} in prices.yaml; cannot enforce "
            "guardrails.max_usd_per_run"
        )

    state = _Run(
        agent, adapter, registry, table, ledger, observers, approve, run_id or uuid.uuid4().hex
    )
    for obs in observers:
        obs.on_run_start(agent=spec.name, user_input=user_input)

    error: str | None = None
    output = ""
    try:
        older, recent = split_history(history, spec.memory)
        system = agent.system_prompt
        if spec.memory.type == "summary" and older:
            summary = state.summarize(older)
            if summary:
                system = with_summary(system, summary)
        messages: list[Message] = [*recent, Message.user(user_input)]
        start = len(recent)

        while True:
            response = state.call_model(state.request(system, messages))
            messages.append(response.message)
            if response.stop_reason == "pause":
                continue  # the provider paused a long turn; send it back to resume
            if response.stop_reason == "tool_use":
                calls = response.message.tool_calls
                if not calls:
                    raise RunError("model stopped for tool use but sent no tool call")
                results: tuple[Part, ...] = tuple(state.run_tool(c) for c in calls)
                messages.append(Message(role="user", parts=results))
                continue
            output = response.message.text
            return RunResult(
                output=output,
                messages=tuple(messages),
                responses=tuple(state.responses),
                usage=state.usage,
                steps=state.calls,
                stop_reason=response.stop_reason,
                cost_usd=round(state.cost, 8),
                run_id=state.run_id,
                violations=tuple(output_violations(output, spec.guardrails)),
                new_messages=tuple(messages[start:]),
            )
    except Exception as err:
        error = f"{type(err).__name__}: {err}"
        raise
    finally:
        for obs in observers:
            obs.on_run_end(output=output, usage=state.usage, cost_usd=state.cost, error=error)
