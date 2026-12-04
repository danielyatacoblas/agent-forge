# ADR 0002: Isolated provider adapters over neutral types

- Status: accepted
- Date: 2026-12-03

## Context
Claude, Gemini, DeepSeek (Vertex MaaS) and Ollama have different request shapes, tool-call
formats, usage fields and stop reasons. Provider SDK types leaking into the runtime would
make switching providers a rewrite.

## Decision
`src/agent_forge/types.py` defines neutral messages, tool calls, usage and stop reasons.
Each adapter (`src/agent_forge/adapters/`) translates to and from its SDK and keeps the
provider's raw blocks only for replay to the same provider. Adapters declare capabilities;
`forge validate` rejects a spec that asks for something the provider lacks.

## Consequences
- Switching provider is `--provider X --model Y`; the spec is re-validated.
- Paid adapters are testable with mocks and SDK-typed fixtures, at zero cost.
