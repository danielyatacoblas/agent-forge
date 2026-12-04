"""Project templates for `forge new`."""

from __future__ import annotations

import re
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

from agent_forge.errors import ForgeError
from agent_forge.spec.models import NAME_PATTERN
from agent_forge.spec.schema import schema_json

TEMPLATES = ("basic", "rag-assistant", "support-bot")
_SKIP = {"__pycache__"}


def _copy(src: Traversable, dst: Path, name: str) -> None:
    for item in src.iterdir():
        if item.name in _SKIP or item.name.endswith(".pyc"):
            continue
        target = dst / item.name
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            _copy(item, target, name)
        else:
            text = item.read_text(encoding="utf-8")
            if item.name == "agent.yaml":
                text = text.replace("{{name}}", name)
            target.write_text(text, encoding="utf-8", newline="\n")


def create_project(name: str, template: str, target: Path) -> Path:
    """Copy `template` into `target` (must not exist or be empty) and name the agent."""
    if not re.match(NAME_PATTERN, name):
        raise ForgeError(f"invalid agent name '{name}': use lowercase letters, digits and '-'")
    if template not in TEMPLATES:
        raise ForgeError(f"unknown template '{template}'; choose one of: {', '.join(TEMPLATES)}")
    if target.exists() and any(target.iterdir()):
        raise ForgeError(f"{target} already exists and is not empty")
    target.mkdir(parents=True, exist_ok=True)
    _copy(resources.files("agent_forge.templates").joinpath(template), target, name)
    (target / "agent.schema.json").write_text(schema_json(), encoding="utf-8", newline="\n")
    return target


__all__ = ["TEMPLATES", "create_project"]
