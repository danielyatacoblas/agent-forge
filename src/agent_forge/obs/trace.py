"""Run observers. `TraceRecorder` builds the demo-contract trace; others stream elsewhere.

Trace format (snake_case JSON): see `entregables/.../CONTRATO-DEMO.md` and
`docs/demo-export.md`. Every trace carries an honest `source`:
`ollama:<model>` (real local output), `synthetic` (hand-made or fake adapter) or
`live:<provider>:<model>` (a real paid call).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent_forge.cost.prices import CostEstimate, Price, cost_usd
from agent_forge.tools import ToolOutput
from agent_forge.types import CompletionRequest, CompletionResponse, ToolCall, Usage

STEP_TYPES = ("llm", "tool_call", "tool_result", "retrieval", "message", "judge")


def trace_source(provider: str, model: str) -> str:
    """Honest label for output produced by `provider`/`model`."""
    if provider == "fake":
        return "synthetic"
    if provider == "ollama":
        return f"ollama:{model}"
    return f"live:{provider}:{model}"


@dataclass
class TraceStep:
    type: str
    provider: str | None = None
    model: str | None = None
    started_ms: int = 0
    duration_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd_estimated: float = 0.0
    price_source: dict[str, Any] | None = None
    content: str = ""
    data: dict[str, Any] = field(default_factory=dict[str, Any])

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "provider": self.provider,
            "model": self.model,
            "started_ms": self.started_ms,
            "duration_ms": self.duration_ms,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd_estimated": self.cost_usd_estimated,
            "price_source": self.price_source,
            "content": self.content,
            "data": self.data,
        }


class Observer:
    """No-op base. Subclass and override what you need."""

    def on_run_start(self, *, agent: str, user_input: str) -> None:
        return None

    def on_llm(
        self,
        *,
        request: CompletionRequest,
        response: CompletionResponse,
        started_ms: int,
        duration_ms: int,
        cost: CostEstimate | None,
    ) -> None:
        return None

    def on_tool(
        self,
        *,
        call: ToolCall,
        output: ToolOutput,
        started_ms: int,
        duration_ms: int,
        approved: bool,
    ) -> None:
        return None

    def on_run_end(self, *, output: str, usage: Usage, cost_usd: float, error: str | None) -> None:
        return None


class TraceRecorder(Observer):
    """Collects steps in the demo-contract shape."""

    def __init__(self) -> None:
        self.steps: list[TraceStep] = []
        self.user_input = ""
        self.output = ""
        self.usage = Usage()
        self.cost_usd = 0.0
        self.error: str | None = None
        self.ttft_ms: int | None = None

    def on_run_start(self, *, agent: str, user_input: str) -> None:
        self.user_input = user_input

    def on_llm(
        self,
        *,
        request: CompletionRequest,
        response: CompletionResponse,
        started_ms: int,
        duration_ms: int,
        cost: CostEstimate | None,
    ) -> None:
        if self.ttft_ms is None and "ttft_ms" in response.metadata:
            self.ttft_ms = started_ms + int(response.metadata["ttft_ms"])
        u = response.usage
        data: dict[str, Any] = {"stop_reason": response.stop_reason}
        if u.cache_read_tokens or u.cache_write_tokens:
            data["cache_read_tokens"] = u.cache_read_tokens
            data["cache_write_tokens"] = u.cache_write_tokens
        thinking = response.metadata.get("thinking")
        if isinstance(thinking, str) and thinking.strip():
            data["thinking"] = thinking.strip()
        if response.message.tool_calls:
            data["tool_calls"] = [c.name for c in response.message.tool_calls]
        self.steps.append(
            TraceStep(
                type="llm",
                provider=response.provider,
                model=response.model,
                started_ms=started_ms,
                duration_ms=duration_ms,
                tokens_in=u.input_tokens + u.cache_read_tokens + u.cache_write_tokens,
                tokens_out=u.output_tokens,
                cost_usd_estimated=cost.usd if cost else 0.0,
                price_source=cost.source_ref if cost and cost.price.source != "local" else None,
                content=response.message.text,
                data=data,
            )
        )

    def on_tool(
        self,
        *,
        call: ToolCall,
        output: ToolOutput,
        started_ms: int,
        duration_ms: int,
        approved: bool,
    ) -> None:
        self.steps.append(
            TraceStep(
                type="tool_call",
                started_ms=started_ms,
                content=call.name,
                data={"id": call.id, "arguments": call.arguments, "approved": approved},
            )
        )
        self.steps.append(
            TraceStep(
                type="tool_result",
                started_ms=started_ms,
                duration_ms=duration_ms,
                content=output.content,
                data={"id": call.id, "is_error": output.is_error},
            )
        )

    def on_run_end(self, *, output: str, usage: Usage, cost_usd: float, error: str | None) -> None:
        self.output = output
        self.usage = usage
        self.cost_usd = cost_usd
        self.error = error

    def to_trace(
        self,
        *,
        id: str,
        title: str,
        source: str,
        equivalent: Price | None = None,
    ) -> dict[str, Any]:
        """Serialize as a demo-contract trace.

        `equivalent` adds a clearly labelled estimate of what the same tokens would
        cost at that model's list price (used for free local runs).
        """
        latency = max((s.started_ms + s.duration_ms for s in self.steps), default=0)
        tokens_total = sum(s.tokens_in + s.tokens_out for s in self.steps)
        metrics: dict[str, Any] = {
            "latency_ms": latency,
            "ttft_ms": self.ttft_ms,
            "tokens_total": tokens_total,
            "cost_usd_estimated": round(self.cost_usd, 8),
        }
        if equivalent is not None:
            metrics["equivalent_cost"] = {
                "label": "estimate",
                "description": (
                    f"Same token counts priced at {equivalent.provider}/{equivalent.model} "
                    "list price. Not a real call."
                ),
                "provider": equivalent.provider,
                "model": equivalent.model,
                "cost_usd_estimated": cost_usd(self.usage, equivalent),
                "price_source": equivalent.source_ref,
            }
        trace: dict[str, Any] = {
            "id": id,
            "title": title,
            "source": source,
            "input": self.user_input,
            "steps": [s.to_dict() for s in self.steps],
            "output": self.output,
            "metrics": metrics,
        }
        if self.error:
            trace["error"] = self.error
        return trace
