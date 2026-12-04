"""OpenTelemetry spans: one per run, model call and tool call, with tokens and USD.

Attribute names follow the GenAI semantic conventions where they exist (`gen_ai.*`);
Forge-specific values use the `forge.*` prefix.
"""

from __future__ import annotations

import time
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Span, Tracer

from agent_forge.cost.prices import CostEstimate
from agent_forge.obs.trace import Observer
from agent_forge.tools import ToolOutput
from agent_forge.types import CompletionRequest, CompletionResponse, ToolCall, Usage


def make_tracer(exporter: str = "console", span_exporter: SpanExporter | None = None) -> Tracer:
    """Build a tracer. `exporter`: 'console', 'otlp' (needs the `otlp` extra) or 'none'."""
    provider = TracerProvider()
    if span_exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    elif exporter == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    elif exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    return provider.get_tracer("agent_forge")


class OtelObserver(Observer):
    """Emits spans after each event, back-dated to the measured start time."""

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer
        self._run: Span | None = None
        self._t0_ns = 0

    def _ns(self, ms: int) -> int:
        return self._t0_ns + ms * 1_000_000

    def on_run_start(self, *, agent: str, user_input: str) -> None:
        self._t0_ns = time.time_ns()
        self._run = self._tracer.start_span(
            "forge.run", start_time=self._t0_ns, attributes={"forge.agent": agent}
        )

    def _child(self, name: str, start_ms: int, duration_ms: int, attrs: dict[str, Any]) -> None:
        ctx = trace.set_span_in_context(self._run) if self._run else None
        span = self._tracer.start_span(
            name, context=ctx, start_time=self._ns(start_ms), attributes=attrs
        )
        span.end(end_time=self._ns(start_ms + duration_ms))

    def on_llm(
        self,
        *,
        request: CompletionRequest,
        response: CompletionResponse,
        started_ms: int,
        duration_ms: int,
        cost: CostEstimate | None,
    ) -> None:
        attrs: dict[str, Any] = {
            "gen_ai.system": response.provider,
            "gen_ai.request.model": request.model,
            "gen_ai.response.model": response.model,
            "gen_ai.usage.input_tokens": response.usage.input_tokens,
            "gen_ai.usage.output_tokens": response.usage.output_tokens,
            "forge.usage.cache_read_tokens": response.usage.cache_read_tokens,
            "forge.usage.cache_write_tokens": response.usage.cache_write_tokens,
            "forge.stop_reason": response.stop_reason,
        }
        if cost is not None:
            attrs["forge.cost_usd"] = cost.usd
        self._child(f"chat {request.model}", started_ms, duration_ms, attrs)

    def on_tool(
        self,
        *,
        call: ToolCall,
        output: ToolOutput,
        started_ms: int,
        duration_ms: int,
        approved: bool,
    ) -> None:
        self._child(
            f"execute_tool {call.name}",
            started_ms,
            duration_ms,
            {
                "gen_ai.tool.name": call.name,
                "gen_ai.tool.call.id": call.id,
                "forge.tool.approved": approved,
                "forge.tool.is_error": output.is_error,
            },
        )

    def on_run_end(self, *, output: str, usage: Usage, cost_usd: float, error: str | None) -> None:
        if self._run is None:
            return
        self._run.set_attribute("gen_ai.usage.input_tokens", usage.input_tokens)
        self._run.set_attribute("gen_ai.usage.output_tokens", usage.output_tokens)
        self._run.set_attribute("forge.cost_usd", cost_usd)
        if error:
            self._run.set_attribute("forge.error", error)
        self._run.end()
        self._run = None
