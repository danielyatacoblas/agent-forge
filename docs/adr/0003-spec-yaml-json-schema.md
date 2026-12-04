# ADR 0003: Declarative agent.yaml with a generated JSON Schema

- Status: accepted
- Date: 2026-12-03

## Context
Agents defined in code are hard to compare across providers and to validate before running.

## Decision
Pydantic models are the single source of truth. `schemas/agent.schema.json` is generated
from them (`forge schema`), and a test fails when it drifts. Structure lives in the schema;
cross-field rules (capabilities, data policy) live in `forge validate`.

## Consequences
- Editors and the portfolio site validate `agent.yaml` in the browser with the same schema.
- Two validation layers must be documented (docs/spec.md).
