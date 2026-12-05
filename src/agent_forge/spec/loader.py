"""Load and validate agent.yaml files into a ready-to-run `Agent`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from agent_forge.errors import SpecError
from agent_forge.spec.models import AgentSpec, semantic_issues

FILE_PREFIXES = ("./", "../", ".\\", "..\\")


@dataclass(frozen=True)
class Agent:
    """A validated spec plus everything resolved from disk."""

    spec: AgentSpec
    system_prompt: str
    source: str


def _location(loc: tuple[int | str, ...]) -> str:
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else part
    return out or "(top level)"


def _format_errors(err: ValidationError) -> list[str]:
    issues: list[str] = []
    for e in err.errors(include_url=False):
        msg = str(e["msg"]).removeprefix("Value error, ")
        if e["type"] == "extra_forbidden":
            msg = "unknown field (check spelling; spec version 1 does not define it)"
        elif e["type"] != "missing" and isinstance(e.get("input"), str | int | float | bool):
            msg = f"{msg} (got {e['input']!r})"
        issues.append(f"{_location(tuple(e['loc']))}: {msg}")
    return issues


def _resolve_system_prompt(text: str, base_dir: Path | None) -> tuple[str | None, str | None]:
    """Return (prompt, issue). Values starting with ./ or ../ are file paths."""
    if not text.startswith(FILE_PREFIXES):
        return text, None
    if base_dir is None:
        return None, f"prompt.system: file reference '{text}' needs a base directory"
    path = (base_dir / text).resolve()
    if not path.is_file():
        return None, f"prompt.system: file not found: {text} (looked in {path.as_posix()})"
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return None, f"prompt.system: file is empty: {text}"
    return content, None


def validate_data(data: Any, *, source: str = "<data>", base_dir: Path | None = None) -> Agent:
    """Validate already-parsed YAML/JSON data. Raises `SpecError` listing every issue."""
    if not isinstance(data, dict):
        raise SpecError(source, ["(top level): expected a mapping of fields"])
    try:
        spec = AgentSpec.model_validate(data)
    except ValidationError as err:
        raise SpecError(source, _format_errors(err)) from None

    issues = semantic_issues(spec)
    prompt, prompt_issue = _resolve_system_prompt(spec.prompt.system, base_dir)
    if prompt_issue:
        issues.append(prompt_issue)
    if issues or prompt is None:
        raise SpecError(source, issues)
    return Agent(spec=spec, system_prompt=prompt, source=source)


def load_agent(path: str | Path) -> Agent:
    """Read, parse and validate an agent.yaml file."""
    p = Path(path)
    source = Path(path).as_posix()
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as err:
        raise SpecError(source, [f"(file): cannot read: {err.strerror or err}"]) from None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as err:
        mark = getattr(err, "problem_mark", None)
        where = f"line {mark.line + 1}, column {mark.column + 1}" if mark else "(yaml)"
        problem = getattr(err, "problem", None) or str(err)
        raise SpecError(source, [f"{where}: YAML syntax error: {problem}"]) from None
    return validate_data(data, source=source, base_dir=p.parent)


def with_model(agent: Agent, *, provider: str | None = None, model_id: str | None = None) -> Agent:
    """Return a copy of `agent` running on another provider/model, re-checked."""
    if provider is None and model_id is None:
        return agent
    data = agent.spec.model_dump(mode="json", exclude_none=True)
    if provider is not None:
        data["model"]["provider"] = provider
        # A cache setting is provider-specific; drop it when switching providers.
        if provider != agent.spec.model.provider:
            data["model"].pop("cache", None)
    if model_id is not None:
        data["model"]["id"] = model_id
    data["prompt"]["system"] = agent.system_prompt
    return validate_data(data, source=agent.source)
