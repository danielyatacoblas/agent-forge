"""Eval results: per case, judge calibration and the gate, as JSON or Markdown."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agent_forge.evals.checks import CheckResult
from agent_forge.evals.judge import JudgeVerdict


@dataclass(frozen=True)
class CaseResult:
    id: str
    input: str
    output: str = ""
    passed: bool = False
    checks: tuple[CheckResult, ...] = ()
    judge: JudgeVerdict | None = None
    error: str | None = None
    skipped: bool = False
    cost_usd: float = 0.0
    trace: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "input": self.input,
            "output": self.output,
            "passed": self.passed,
            "skipped": self.skipped,
            "error": self.error,
            "checks": [c.to_dict() for c in self.checks],
            "judge": self.judge.to_dict() if self.judge else None,
            "cost_usd": self.cost_usd,
            "trace": self.trace,
        }


@dataclass(frozen=True)
class CalibrationItem:
    input: str
    human: str
    judge: JudgeVerdict

    def to_dict(self) -> dict[str, Any]:
        return {"input": self.input, "human": self.human, "judge": self.judge.to_dict()}


@dataclass(frozen=True)
class CalibrationReport:
    """Judge vs human on labelled examples. Judge errors are excluded from the metrics."""

    items: tuple[CalibrationItem, ...] = ()
    error: str | None = None

    @property
    def scored(self) -> list[tuple[bool, bool]]:
        """(judge_pass, human_pass) for every example the judge answered."""
        return [
            (i.judge.status == "pass", i.human == "pass")
            for i in self.items
            if i.judge.status != "error"
        ]

    @property
    def judge_errors(self) -> int:
        return sum(1 for i in self.items if i.judge.status == "error")

    @property
    def accuracy(self) -> float | None:
        pairs = self.scored
        if not pairs:
            return None
        return sum(1 for j, h in pairs if j == h) / len(pairs)

    @property
    def kappa(self) -> float | None:
        return cohen_kappa(self.scored)

    @property
    def cost_usd(self) -> float:
        return round(sum(i.judge.cost_usd for i in self.items), 8)

    def to_dict(self) -> dict[str, Any]:
        return {
            "examples": len(self.items),
            "scored": len(self.scored),
            "judge_errors": self.judge_errors,
            "accuracy": self.accuracy,
            "kappa": self.kappa,
            "cost_usd": self.cost_usd,
            "error": self.error,
            "items": [i.to_dict() for i in self.items],
        }


def cohen_kappa(pairs: Sequence[tuple[bool, bool]]) -> float | None:
    """Cohen's kappa for two binary raters. None when undefined (no pairs, or both
    raters gave one constant label so chance agreement is 1)."""
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(1 for a, b in pairs if a == b) / n
    a_yes = sum(1 for a, _ in pairs if a) / n
    b_yes = sum(1 for _, b in pairs if b) / n
    expected = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    if expected >= 1:
        return None
    return (observed - expected) / (1 - expected)


@dataclass(frozen=True)
class EvalReport:
    agent: str
    passed: bool
    pass_rate: float
    cost_usd: float
    gate_pass_rate: float
    gate_max_usd: float | None
    cases: tuple[CaseResult, ...]
    gate_failures: tuple[str, ...] = ()
    stopped: str | None = None
    calibration: CalibrationReport | None = None
    cases_path: str = ""

    def to_json(self) -> dict[str, Any]:
        """Plain dict (snake_case keys), ready for `json.dumps`."""
        return {
            "agent": self.agent,
            "cases_path": self.cases_path,
            "passed": self.passed,
            "pass_rate": self.pass_rate,
            "cost_usd": self.cost_usd,
            "gate": {
                "pass_rate": self.gate_pass_rate,
                "max_usd": self.gate_max_usd,
                "failures": list(self.gate_failures),
            },
            "stopped": self.stopped,
            "counts": {
                "total": len(self.cases),
                "passed": sum(1 for c in self.cases if c.passed),
                "failed": sum(1 for c in self.cases if not c.passed and not c.skipped),
                "skipped": sum(1 for c in self.cases if c.skipped),
            },
            "cases": [c.to_dict() for c in self.cases],
            "calibration": self.calibration.to_dict() if self.calibration else None,
        }

    def to_markdown(self) -> str:
        verdict = "PASSED" if self.passed else "FAILED"
        max_usd = f"${self.gate_max_usd}" if self.gate_max_usd is not None else "none"
        lines = [
            f"# Evals: {self.agent} - {verdict}",
            "",
            f"- Pass rate: {self.pass_rate:.0%} (gate >= {self.gate_pass_rate:.0%})",
            f"- Cost: ${self.cost_usd:.6f} (gate max: {max_usd})",
        ]
        if self.stopped:
            lines.append(f"- Stopped early: {self.stopped}")
        lines.extend(f"- Gate failure: {g}" for g in self.gate_failures)
        lines += ["", "| Case | Result | Checks | Judge | Cost (USD) |", "|---|---|---|---|---|"]
        for c in self.cases:
            result = "skipped" if c.skipped else ("pass" if c.passed else "fail")
            ok = sum(1 for k in c.checks if k.passed)
            checks = f"{ok}/{len(c.checks)}" if c.checks else "-"
            judge = c.judge.status if c.judge else "-"
            lines.append(f"| {_cell(c.id)} | {result} | {checks} | {judge} | {c.cost_usd:.6f} |")

        failed = [c for c in self.cases if not c.passed and not c.skipped]
        if failed:
            lines += ["", "## Failures", ""]
            for c in failed:
                lines.append(f"### {c.id}")
                if c.error:
                    lines.append(f"- Error: {c.error}")
                lines.extend(
                    f"- Check `{k.name}` failed" + (f": {k.detail}" if k.detail else "")
                    for k in c.checks
                    if not k.passed
                )
                if c.judge and not c.judge.passed:
                    lines.append(f"- Judge {c.judge.status}: {c.judge.reason}")
                lines.append("")

        cal = self.calibration
        if cal is not None:
            lines += ["", "## Judge calibration", ""]
            if cal.error:
                lines.append(f"- Not run: {cal.error}")
            else:
                acc = f"{cal.accuracy:.0%}" if cal.accuracy is not None else "n/a"
                kappa = f"{cal.kappa:.2f}" if cal.kappa is not None else "n/a"
                lines += [
                    f"- Examples: {len(cal.items)} (judge errors: {cal.judge_errors})",
                    f"- Accuracy: {acc}",
                    f"- Cohen's kappa: {kappa}",
                ]
        return "\n".join(lines).rstrip() + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")
