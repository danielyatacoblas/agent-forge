"""Local models through an Ollama server (`POST /api/chat`, streamed NDJSON).

The host comes from OLLAMA_HOST (default http://localhost:11434). No credentials.
Reasoning models (deepseek-r1 and similar) return their reasoning either in the
`thinking` field or between <think>...</think> tags; the adapter moves it to
`metadata["thinking"]` so it never reaches the visible answer.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, cast
from urllib.parse import urlparse

import httpx

from agent_forge.errors import ProviderError
from agent_forge.spec.capabilities import CAPABILITIES, Capabilities
from agent_forge.types import (
    CompletionRequest,
    CompletionResponse,
    Message,
    Part,
    StopReason,
    TextPart,
    ToolCall,
    ToolResult,
    Usage,
)

PROVIDER = "ollama"
DEFAULT_HOST = "http://localhost:11434"
SYNTHETIC_ID_PREFIX = "ollama-call-"

_STOP_REASONS: dict[str, StopReason] = {"stop": "end_turn", "length": "max_tokens"}
_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.DOTALL)


DEFAULT_TIMEOUT = 300.0


def _base_url() -> str:
    host = os.environ.get("OLLAMA_HOST") or DEFAULT_HOST
    if "://" not in host:  # `ollama serve` accepts OLLAMA_HOST=0.0.0.0:11434
        host = f"http://{host}"
    return host.rstrip("/")


def _env_timeout() -> float:
    """Seconds to wait for Ollama (OLLAMA_TIMEOUT, default 300)."""
    raw = os.environ.get("OLLAMA_TIMEOUT", "")
    try:
        return float(raw) if raw else DEFAULT_TIMEOUT
    except ValueError:
        return DEFAULT_TIMEOUT


class OllamaAdapter:
    """Ollama chat API. `client` (an `httpx.Client`) is injectable for tests."""

    provider = PROVIDER

    def __init__(self, client: httpx.Client | None = None, *, timeout: float | None = None) -> None:
        self._client = client
        # Local CPU inference can be slow, more so when several clients share one Ollama.
        self._timeout = timeout if timeout is not None else _env_timeout()

    @property
    def endpoint_host(self) -> str | None:
        return urlparse(_base_url()).hostname or None

    @property
    def capabilities(self) -> Capabilities:
        return CAPABILITIES[PROVIDER]

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout)
        return self._client

    def build_body(self, request: CompletionRequest) -> dict[str, Any]:
        """Translate a neutral request into the `/api/chat` JSON body."""
        names = {c.id: c.name for m in request.messages for c in m.tool_calls}
        messages: list[dict[str, Any]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        for m in request.messages:
            messages.extend(_messages(m, names))
        body: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "stream": True,
            "options": {"num_predict": request.max_tokens},
        }
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in request.tools
            ]
        return body

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        body = self.build_body(request)
        url = f"{_base_url()}/api/chat"
        start = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[dict[str, Any]] = []
        try:
            with self._http().stream("POST", url, json=body) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    raise ProviderError(
                        PROVIDER,
                        _error_text(resp),
                        status=resp.status_code,
                        retryable=resp.status_code >= 500,
                    )
                for line in resp.iter_lines():
                    if not line.strip():
                        continue
                    chunk: dict[str, Any] = json.loads(line)
                    if "error" in chunk:
                        raise ProviderError(PROVIDER, str(chunk["error"]))
                    msg = _obj(chunk.get("message"))
                    if ttft_ms is None and (
                        msg.get("content") or msg.get("thinking") or msg.get("tool_calls")
                    ):
                        ttft_ms = (time.perf_counter() - start) * 1000
                    chunks.append(chunk)
        except httpx.TransportError as err:
            raise ProviderError(
                PROVIDER,
                f"cannot reach {url}: {err} (is Ollama running? (ollama serve))",
                retryable=True,
            ) from err
        except json.JSONDecodeError as err:
            raise ProviderError(PROVIDER, f"invalid NDJSON from server: {err}") from err
        response = parse_chunks(chunks, model=request.model)
        if ttft_ms is not None:
            response.metadata["ttft_ms"] = round(ttft_ms, 1)
        response.metadata["total_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return response


def _obj(value: Any) -> dict[str, Any]:
    """A JSON object as a typed dict; anything else becomes empty."""
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _error_text(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except ValueError:
        return resp.text or f"HTTP {resp.status_code}"
    if isinstance(data, dict) and "error" in data:
        return str(_obj(data)["error"])
    return resp.text


def _messages(message: Message, names: dict[str, str]) -> list[dict[str, Any]]:
    """One neutral turn can become several Ollama messages (one per tool result)."""
    out: list[dict[str, Any]] = []
    if message.role == "assistant":
        msg: dict[str, Any] = {"role": "assistant", "content": message.text}
        if message.tool_calls:
            msg["tool_calls"] = [
                {"function": {"name": c.name, "arguments": c.arguments}} for c in message.tool_calls
            ]
        return [msg]
    for p in message.parts:
        if isinstance(p, ToolResult):
            out.append(
                {
                    "role": "tool",
                    "content": p.content,
                    "tool_name": names.get(p.call_id, ""),
                }
            )
    text = message.text
    if text or not out:
        out.append({"role": "user", "content": text})
    return out


def split_thinking(content: str) -> tuple[str, str]:
    """Return (answer, reasoning) from text that may hold <think>...</think> blocks."""
    reasoning = "".join(m.group(1) for m in _THINK_RE.finditer(content))
    answer = _THINK_RE.sub("", content)
    return answer.strip() if reasoning else answer, reasoning.strip()


def parse_chunks(chunks: list[dict[str, Any]], *, model: str = "") -> CompletionResponse:
    """Join streamed `/api/chat` chunks into one neutral response."""
    content: list[str] = []
    thinking: list[str] = []
    calls: list[ToolCall] = []
    final: dict[str, Any] = {}
    for chunk in chunks:
        msg = _obj(chunk.get("message"))
        content.append(str(msg.get("content") or ""))
        thinking.append(str(msg.get("thinking") or ""))
        tool_calls: Any = msg.get("tool_calls") or []
        for item in cast(list[Any], tool_calls):
            tc = _obj(item)
            fn = _obj(tc.get("function"))
            args: Any = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            name = str(fn.get("name", ""))
            call_id = str(tc.get("id") or f"{SYNTHETIC_ID_PREFIX}{len(calls)}-{name}")
            calls.append(ToolCall(id=call_id, name=name, arguments=_obj(args)))
        if chunk.get("done"):
            final = chunk

    answer, tagged = split_thinking("".join(content))
    reasoning = "".join(thinking) + tagged
    parts: list[Part] = []
    if answer:
        parts.append(TextPart(answer))
    parts.extend(calls)

    raw_stop: str | None = final.get("done_reason")
    stop: StopReason = "tool_use" if calls else _STOP_REASONS.get(raw_stop or "", "other")
    metadata: dict[str, Any] = {}
    if reasoning:
        metadata["thinking"] = reasoning
    for key in ("total_duration", "load_duration", "eval_duration"):
        if key in final:
            metadata[key] = final[key]
    return CompletionResponse(
        message=Message(role="assistant", parts=tuple(parts)),
        usage=Usage(
            input_tokens=int(final.get("prompt_eval_count") or 0),
            output_tokens=int(final.get("eval_count") or 0),
        ),
        stop_reason=stop,
        provider=PROVIDER,
        model=str(final.get("model") or model),
        raw_stop_reason=raw_stop,
        metadata=metadata,
    )
