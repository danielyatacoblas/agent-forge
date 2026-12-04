"""Evals as a first-class command: deterministic checks, an LLM judge, a gate."""

from __future__ import annotations

from agent_forge.evals.cases import CalibrationExample, CasesFile, Checks, EvalCase, load_cases
from agent_forge.evals.checks import CheckResult, run_checks
from agent_forge.evals.judge import JudgeVerdict, judge, parse_verdict
from agent_forge.evals.report import (
    CalibrationItem,
    CalibrationReport,
    CaseResult,
    EvalReport,
    cohen_kappa,
)
from agent_forge.evals.runner import run_evals

__all__ = [
    "CalibrationExample",
    "CalibrationItem",
    "CalibrationReport",
    "CaseResult",
    "CasesFile",
    "CheckResult",
    "Checks",
    "EvalCase",
    "EvalReport",
    "JudgeVerdict",
    "cohen_kappa",
    "judge",
    "load_cases",
    "parse_verdict",
    "run_checks",
    "run_evals",
]
