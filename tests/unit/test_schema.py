from __future__ import annotations

import json
from typing import Any

import jsonschema
import pytest
import yaml

from agent_forge.spec import generate_schema, schema_json
from tests.conftest import EXAMPLES, ROOT

SCHEMA_FILE = ROOT / "schemas" / "agent.schema.json"


def _load_yaml(name: str) -> Any:
    return yaml.safe_load((EXAMPLES / name).read_text(encoding="utf-8"))


def test_committed_schema_matches_models() -> None:
    """Fails when the models change and the schema is not regenerated.

    Fix: `uv run forge schema --out schemas/agent.schema.json`.
    """
    committed = SCHEMA_FILE.read_text(encoding="utf-8")
    assert committed == schema_json()


def test_schema_is_valid_draft_2020_12() -> None:
    jsonschema.Draft202012Validator.check_schema(generate_schema())


def test_schema_is_closed() -> None:
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"version", "name", "model", "prompt"}


@pytest.mark.parametrize("name", ["basic.yaml", "support.yaml"])
def test_valid_examples_pass_the_schema(name: str) -> None:
    jsonschema.validate(_load_yaml(name), generate_schema())


@pytest.mark.parametrize(
    "name",
    [
        "invalid/unknown-provider.yaml",
        "invalid/missing-and-unknown-fields.yaml",
        "invalid/mcp-two-transports.yaml",
    ],
)
def test_structural_errors_fail_the_schema(name: str) -> None:
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(_load_yaml(name), generate_schema())


@pytest.mark.parametrize("name", ["invalid/capability-mismatch.yaml", "invalid/blocked-host.yaml"])
def test_semantic_rules_are_left_to_forge_validate(name: str) -> None:
    """Capabilities and data policy are not in the schema; `forge validate` enforces them."""
    jsonschema.validate(_load_yaml(name), generate_schema())
