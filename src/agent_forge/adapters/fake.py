"""Deterministic adapter for tests, offline demos and the eval engine's own tests."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from agent_forge.spec.capabilities import CAPABILITIES, Capabilities
from agent_forge.types import (
    CompletionRequest,
    CompletionResponse,
    Message,
    TextPart,
    Usage,
)

PROVIDER = "fake"


class FakeAdapter:
    """Replays a script of responses; with no script left, echoes the last user text.

    Every request is kept in `requests` so tests can assert on what the runtime sent.
    """

    provider = PROVIDER
    endpoint_host: str | None = None

    def __init__(
        self,
        script: Iterable[str | CompletionResponse] = (),
        usage: Usage | None = None,
    ) -> None:
        self._script: deque[str | CompletionResponse] = deque(script)
        self._usage = usage if usage is not None else Usage(input_tokens=10, output_tokens=5)
        self.requests: list[CompletionRequest] = []

    @property
    def capabilities(self) -> Capabilities:
        return CAPABILITIES[PROVIDER]

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.requests.append(request)
        item = self._script.popleft() if self._script else None
        if isinstance(item, CompletionResponse):
            return item
        if item is None:
            last_user = next((m for m in reversed(request.messages) if m.role == "user"), None)
            item = f"[fake] {last_user.text if last_user else ''}"
        return CompletionResponse(
            message=Message(role="assistant", parts=(TextPart(item),)),
            usage=self._usage,
            stop_reason="end_turn",
            provider=PROVIDER,
            model=request.model,
            raw_stop_reason="end_turn",
        )


FAKE_JUDGE_VERDICT = (
    '{"pass": true, "score": 1.0, "reason": "fake judge: offline run, verdict not evaluated"}'
)


class FakeJudgeAdapter(FakeAdapter):
    """Offline judge: always answers a passing JSON verdict.

    Lets `forge eval --judge-provider fake` exercise the eval engine and deterministic
    checks without a paid judge. Its verdicts say nothing about answer quality.
    """

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        if not self._script:
            self._script.append(FAKE_JUDGE_VERDICT)
        return super().complete(request)
