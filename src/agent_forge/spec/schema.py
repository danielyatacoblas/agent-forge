"""JSON Schema generation for agent.yaml."""

from __future__ import annotations

import json
from typing import Any

from agent_forge.spec.models import AgentSpec

JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"


def generate_schema() -> dict[str, Any]:
    """JSON Schema (2020-12) for spec version 1, generated from the pydantic models.

    It covers structure. `forge validate` also checks provider capabilities and the
    data policy, which a schema cannot express cleanly.
    """
    schema = AgentSpec.model_json_schema(mode="validation")
    return {"$schema": JSON_SCHEMA_DIALECT, **schema}


def schema_json() -> str:
    return json.dumps(generate_schema(), indent=2, ensure_ascii=False) + "\n"
