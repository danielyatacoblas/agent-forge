# ADR 0004: Data policy enforced in code

- Status: accepted
- Date: 2026-12-03

## Context
Prompts and tool output can contain customer data. The hosted DeepSeek API is not an
accepted destination; DeepSeek may run only on Vertex AI MaaS or a local Ollama.

## Decision
`api.deepseek.com` is blocked in validation and at runtime (model endpoint and MCP URLs).
`guardrails.allow_hosts`, when set, must list every remote destination; loopback is always
allowed. Tool output is truncated and passed only as tool results.

## Consequences
- A misconfigured spec fails before any data leaves the machine.
- Adding a provider means declaring its endpoint host so the policy can check it.
