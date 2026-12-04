# ADR 0001: Own small agent loop, no graph engine

- Status: accepted
- Date: 2026-12-03

## Context
Agent Forge runs one agent per spec. Graph or multi-agent frameworks add state machines,
callbacks and abstractions that are hard to read and debug for a single agent.

## Decision
Write one loop (`src/agent_forge/runtime/loop.py`): call the model, run requested tools,
repeat until an answer or a cap. Caps (`max_steps`, `max_usd_per_run`) and human approval
are checked in the loop itself.

## Consequences
- The loop is readable in one sitting and fully covered by tests with the `fake` adapter.
- Multi-agent and graphs are out of scope for v0.1; they need an eval that fails first.
