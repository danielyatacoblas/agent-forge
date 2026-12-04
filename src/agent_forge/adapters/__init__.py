"""Provider adapters. Changing provider means changing the adapter, nothing else."""

from __future__ import annotations

from importlib.util import find_spec

from agent_forge.adapters.base import ChatAdapter
from agent_forge.adapters.fake import FakeAdapter
from agent_forge.errors import ForgeError
from agent_forge.spec.models import ModelSpec


def _require(module: str, provider: str, extra: str) -> None:
    try:
        found = find_spec(module) is not None
    except ModuleNotFoundError:  # parent package missing
        found = False
    if not found:
        raise ForgeError(
            f"provider '{provider}' needs the '{extra}' extra: run `uv sync --extra {extra}`"
        )


def build_adapter(model: ModelSpec | str) -> ChatAdapter:
    """Return the adapter for a model spec (or bare provider name).

    SDK imports happen only for the chosen provider. Credentials and endpoints come from
    the environment, never from the spec.
    """
    provider = model if isinstance(model, str) else model.provider
    if provider == "fake":
        return FakeAdapter()
    if provider == "anthropic":
        vertex = not isinstance(model, str) and model.vertex
        if vertex:
            _require("google.auth", provider, "vertex")
        from agent_forge.adapters.anthropic import AnthropicAdapter

        return AnthropicAdapter(vertex=vertex)
    if provider == "gemini-vertex":
        _require("google.genai", provider, "gemini")
        from agent_forge.adapters.gemini import GeminiVertexAdapter

        return GeminiVertexAdapter()
    if provider == "deepseek-vertex":
        _require("google.auth", provider, "vertex")
        from agent_forge.adapters.deepseek_vertex import DeepSeekVertexAdapter

        return DeepSeekVertexAdapter()
    if provider == "ollama":
        from agent_forge.adapters.ollama import OllamaAdapter

        return OllamaAdapter()
    raise ForgeError(f"unknown provider '{provider}'")


__all__ = ["ChatAdapter", "FakeAdapter", "build_adapter"]
