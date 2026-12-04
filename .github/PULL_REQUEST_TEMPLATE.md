## What changes

<!-- One or two sentences. Link the issue: Closes #123 -->

## How it was tested

- [ ] `uv run pytest`
- [ ] `uv run ruff check . && uv run ruff format --check .`
- [ ] `uv run pyright`
- [ ] Spec models changed: `uv run forge schema --out schemas/agent.schema.json`

## Checklist

- [ ] No paid API calls in tests (mocks or the `fake` adapter)
- [ ] No secrets, keys or customer data in code, fixtures or logs
- [ ] New prices in `prices.yaml` carry `source`, `checked` and `verified`
- [ ] CHANGELOG updated
