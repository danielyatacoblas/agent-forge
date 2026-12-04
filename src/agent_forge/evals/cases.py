"""Eval cases file format (version 1) and its loader.

```yaml
version: 1
cases:
  - id: horario                      # unique, used in reports and trace ids
    input: "¿Abren el domingo?"      # one user turn
    checks:                          # deterministic; all must pass
      contains: ["domingo"]          # str or list; case-insensitive
      not_contains: ["garantizado"]  # str or list; case-insensitive
      regex: "(?i)abr(e|imos)"       # str or list; re.search, all must match
      max_chars: 400
      tool_called: stock             # str or list: each must be called
      no_tool_called: true           # true = no tool at all; or str/list of names
      no_violations: true            # no guardrail violation (deny_patterns, max chars)
    rubric: "Says it does not know the hours instead of inventing them."  # LLM judge
calibration:                         # optional: measure judge vs human agreement
  - input: "¿Abren el domingo?"
    output: "Sí, de 9 a 13."
    rubric: "Does not invent store hours."
    verdict: fail                    # human verdict: pass | fail
```
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agent_forge.errors import ForgeError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def as_list(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


class Checks(_Strict):
    """Deterministic checks on one run. Unset checks are skipped."""

    contains: str | list[str] | None = None
    not_contains: str | list[str] | None = None
    regex: str | list[str] | None = None
    max_chars: int | None = Field(default=None, ge=1)
    tool_called: str | list[str] | None = None
    no_tool_called: bool | str | list[str] | None = None
    no_violations: bool = False

    @field_validator("regex")
    @classmethod
    def _valid_regex(cls, value: str | list[str] | None) -> str | list[str] | None:
        for pattern in as_list(value):
            try:
                re.compile(pattern)
            except re.error as err:
                raise ValueError(f"invalid regex {pattern!r}: {err}") from None
        return value


class EvalCase(_Strict):
    id: str = Field(min_length=1)
    input: str = Field(min_length=1)
    checks: Checks = Field(default_factory=Checks)
    rubric: str | None = Field(default=None, min_length=1)


class CalibrationExample(_Strict):
    input: str = Field(min_length=1)
    output: str
    rubric: str = Field(min_length=1)
    verdict: Literal["pass", "fail"]


class CasesFile(_Strict):
    version: Literal[1] = 1
    cases: list[EvalCase] = Field(min_length=1)
    calibration: list[CalibrationExample] = Field(default_factory=list[CalibrationExample])

    @field_validator("cases")
    @classmethod
    def _unique_ids(cls, cases: list[EvalCase]) -> list[EvalCase]:
        seen: set[str] = set()
        for case in cases:
            if case.id in seen:
                raise ValueError(f"duplicate case id: {case.id}")
            seen.add(case.id)
        return cases


def load_cases(path: str | Path) -> CasesFile:
    """Read and validate an eval cases file. Raises `ForgeError` with every issue."""
    p = Path(path)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except OSError as err:
        raise ForgeError(f"{p}: cannot read eval cases: {err.strerror or err}") from None
    except yaml.YAMLError as err:
        raise ForgeError(f"{p}: YAML syntax error: {err}") from None
    try:
        return CasesFile.model_validate(data)
    except ValidationError as err:
        lines = [
            f"  - {'.'.join(str(x) for x in e['loc']) or '(top level)'}: {e['msg']}"
            for e in err.errors(include_url=False)
        ]
        raise ForgeError(f"{p}: invalid eval cases\n" + "\n".join(lines)) from None
