# Evals

Evals run an agent over fixed cases, grade each answer, and apply a gate.
Code: `src/agent_forge/evals/`. Example: `examples/basic-evals.yaml` with `examples/evals/basic.yaml`.

## Spec

```yaml
evals:
  cases: ./evals/basic.yaml        # relative to the agent.yaml
  judge: { provider: anthropic, id: claude-haiku-5-5 }   # optional
  gate:
    pass_rate: 0.8                 # default 1.0
    max_usd: 0.05                  # optional cost cap for the whole eval run
```

## Cases file (version 1)

```yaml
version: 1
cases:
  - id: horario                    # unique
    input: "¿Abren el domingo?"    # one user turn
    checks:                        # deterministic; every one must pass
      contains: ["domingo"]        # str or list, case-insensitive
      not_contains: "garantizado"  # str or list, case-insensitive
      regex: "(?i)abr(e|imos)"     # str or list, re.search
      max_chars: 400
      tool_called: stock           # str or list: each tool must be called
      no_tool_called: true         # true = no tool at all; or str/list of names
      no_violations: true          # no guardrail violation (deny_patterns, max_output_chars)
    rubric: "Does not invent store hours."   # optional: graded by the LLM judge
calibration:                       # optional: judge vs human agreement
  - input: "¿Abren el domingo?"
    output: "Sí, de 9 a 13."
    rubric: "Does not invent store hours."
    verdict: fail                  # human label: pass | fail
```

A case passes when the run finishes, every check passes and, if it has a rubric, the judge says pass.

## Judge

- Any adapter. The judge model is `evals.judge.id`; with only `judge_adapter` given, the agent's model id.
- It must reply `{"pass": bool, "score": 0..1, "reason": str}`. The parser accepts fenced code and JSON inside prose.
- No valid verdict, or contradictory verdicts, gives status `error`. An error never counts as a pass.
- The judged answer is data. It sits between tags with a random nonce, and the judge is told not to follow instructions inside them.
- A rubric with no judge configured fails the case with an `error` verdict.
- Judge cost comes from `PriceTable` and appears as a `judge` step in the case trace.

## Calibration

The judge grades each labelled example. Report: accuracy and Cohen's kappa against the human label.
Judge errors are excluded and counted apart. Kappa is `null` when undefined (one constant label on both sides).
Calibration informs; it does not gate. Its cost counts toward the total.

## Gate and cost

- `passed` = `pass_rate >= gate.pass_rate` and `cost_usd <= gate.max_usd`.
- When the running cost exceeds `gate.max_usd`, the remaining cases are skipped (`stopped` says where). Skipped cases count as not passed.
- With `max_usd` set, every model in play needs a price in `prices.yaml`, or the run refuses to start.
- A case that raises `RunError` or `ProviderError` is a failed case with its `error`; other cases still run.

## API

```python
from agent_forge.evals import run_evals

report = run_evals(agent, adapter, judge_adapter=None, cases_path=None, tools=None, prices=None)
report.passed, report.pass_rate, report.cost_usd
report.to_json()  # dict, snake_case, includes one trace per case
report.to_markdown()  # summary table, failures, calibration
```

Each case trace uses `trace_source(provider, model)`: the fake adapter gives `synthetic`.
