"""Deterministic checks: cheap, exact, run before any judge."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agent_forge.evals.cases import Checks, as_list


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


def run_checks(
    checks: Checks,
    output: str,
    tools_called: Sequence[str] = (),
    violations: Sequence[str] = (),
) -> list[CheckResult]:
    """Evaluate every set check. One `CheckResult` per check (and per list item)."""
    results: list[CheckResult] = []
    folded = output.casefold()

    for needle in as_list(checks.contains):
        ok = needle.casefold() in folded
        results.append(CheckResult(f"contains:{needle}", ok, "" if ok else "not found"))
    for needle in as_list(checks.not_contains):
        ok = needle.casefold() not in folded
        results.append(CheckResult(f"not_contains:{needle}", ok, "" if ok else "found"))
    for pattern in as_list(checks.regex):
        ok = re.search(pattern, output) is not None
        results.append(CheckResult(f"regex:{pattern}", ok, "" if ok else "no match"))
    if checks.max_chars is not None:
        ok = len(output) <= checks.max_chars
        results.append(CheckResult(f"max_chars:{checks.max_chars}", ok, f"{len(output)} chars"))

    called = set(tools_called)
    for name in as_list(checks.tool_called):
        ok = name in called
        detail = "" if ok else f"called: {sorted(called) or 'none'}"
        results.append(CheckResult(f"tool_called:{name}", ok, detail))
    if checks.no_tool_called is True:
        ok = not called
        results.append(CheckResult("no_tool_called", ok, "" if ok else f"called: {sorted(called)}"))
    elif isinstance(checks.no_tool_called, str | list):
        for name in as_list(checks.no_tool_called):
            ok = name not in called
            results.append(CheckResult(f"no_tool_called:{name}", ok, "" if ok else "called"))

    if checks.no_violations:
        ok = not violations
        results.append(CheckResult("no_violations", ok, "; ".join(violations)))
    return results
