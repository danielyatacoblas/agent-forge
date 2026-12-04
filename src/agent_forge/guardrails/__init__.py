"""Guardrails: host policy, budget and step caps, tool-output limits, output checks."""

from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import urlparse

from agent_forge.errors import ForgeError, RunError
from agent_forge.spec.capabilities import BLOCKED_HOSTS
from agent_forge.spec.models import GuardrailsSpec

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class PolicyError(ForgeError):
    """A network destination is not allowed by the spec or the data policy."""


class BudgetExceeded(RunError):
    """The run spent more than `guardrails.max_usd_per_run`."""


def url_host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def check_host(host: str | None, guardrails: GuardrailsSpec, what: str) -> None:
    """Raise `PolicyError` unless `host` may receive data.

    Blocked hosts are always refused. Loopback hosts are always allowed (data stays on
    the machine). Otherwise, a non-empty `allow_hosts` must list the host.
    """
    if host is None:
        return
    h = host.lower()
    if h in BLOCKED_HOSTS:
        raise PolicyError(f"{what}: host '{h}' is blocked by data policy")
    if h in LOOPBACK_HOSTS or h.endswith(".localhost"):
        return
    allowed = {a.lower() for a in guardrails.allow_hosts}
    if allowed and h not in allowed:
        raise PolicyError(
            f"{what}: host '{h}' is not in guardrails.allow_hosts ({', '.join(sorted(allowed))})"
        )


def check_hosts(
    guardrails: GuardrailsSpec, adapter_host: str | None, mcp_urls: Iterable[str] = ()
) -> None:
    check_host(adapter_host, guardrails, "model endpoint")
    for url in mcp_urls:
        check_host(url_host(url), guardrails, f"MCP server {url}")


def limit_tool_output(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n[truncated by Agent Forge: {len(text) - max_chars} chars]"


def output_violations(text: str, guardrails: GuardrailsSpec) -> list[str]:
    """Checks on the final answer. Returns human-readable violations (empty = ok)."""
    found: list[str] = []
    if guardrails.max_output_chars is not None and len(text) > guardrails.max_output_chars:
        found.append(f"output has {len(text)} chars (max {guardrails.max_output_chars})")
    for pattern in guardrails.deny_patterns:
        if re.search(pattern, text):
            found.append(f"output matches denied pattern {pattern!r}")
    return found


__all__ = [
    "LOOPBACK_HOSTS",
    "BudgetExceeded",
    "PolicyError",
    "check_host",
    "check_hosts",
    "limit_tool_output",
    "output_violations",
    "url_host",
]
