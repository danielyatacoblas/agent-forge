# Security policy

## Reporting

Report vulnerabilities privately through GitHub security advisories on this repository
(once it is public). Do not open public issues for security problems.

## Scope

- Spec loading and validation, adapters, the agent loop, MCP client, `forge serve`.
- Out of scope: third-party MCP servers you connect, model behaviour itself.

## Data policy (enforced in code)

- The hosted DeepSeek API (`api.deepseek.com`) is blocked. DeepSeek runs only on Vertex AI
  MaaS or a local Ollama. A spec that allows that host fails `forge validate`, and the
  runtime refuses it as a model endpoint or MCP URL.
- `guardrails.allow_hosts`: when set, the model endpoint and MCP URLs must be listed.
  Loopback hosts are always allowed (data stays on the machine).
- Tool output is untrusted data: it is truncated (`tool_output_max_chars`), sent to the
  model only as a tool result and never changes the system prompt.
- Tools in `guardrails.require_approval` run only after a human yes (`forge run`/`chat`
  ask on the terminal; `forge serve` denies them).
- No secrets in the repository. Credentials come from the environment or provider sign-in
  (`ant auth login`, Google ADC). `forge serve` requires `FORGE_API_TOKEN`.
- `max_steps` and `max_usd_per_run` cap every run; the cost ledger records each call.
