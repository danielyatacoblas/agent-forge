"""Run an agent's eval cases, judge them and apply the gate."""

from __future__ import annotations

from pathlib import Path

from agent_forge.adapters import build_adapter
from agent_forge.adapters.base import ChatAdapter
from agent_forge.cost.prices import PriceTable
from agent_forge.errors import ForgeError, ProviderError, RunError
from agent_forge.evals.cases import CasesFile, EvalCase, load_cases
from agent_forge.evals.checks import CheckResult, run_checks
from agent_forge.evals.judge import JudgeVerdict, judge
from agent_forge.evals.report import CalibrationItem, CalibrationReport, CaseResult, EvalReport
from agent_forge.obs.trace import TraceRecorder, TraceStep, trace_source
from agent_forge.runtime.loop import default_prices, run
from agent_forge.spec.loader import Agent
from agent_forge.spec.models import GateSpec
from agent_forge.tools import ToolRegistry

NO_JUDGE = "case has a rubric but no judge is configured (evals.judge or judge_adapter)"


class _Judge:
    def __init__(self, adapter: ChatAdapter, model: str, prices: PriceTable) -> None:
        self.adapter = adapter
        self.model = model
        self.prices = prices

    def __call__(self, rubric: str, user_input: str, output: str) -> JudgeVerdict:
        return judge(
            self.adapter,
            self.model,
            rubric=rubric,
            user_input=user_input,
            output=output,
            prices=self.prices,
        )


def _resolve_judge(
    agent: Agent, judge_adapter: ChatAdapter | None, prices: PriceTable
) -> _Judge | None:
    spec = agent.spec.evals.judge if agent.spec.evals else None
    if spec is None:
        if judge_adapter is None:
            return None
        return _Judge(judge_adapter, agent.spec.model.id, prices)
    adapter = judge_adapter if judge_adapter is not None else build_adapter(spec.provider)
    return _Judge(adapter, spec.id, prices)


def _cases_path(agent: Agent, cases_path: str | Path | None) -> Path:
    if cases_path is not None:
        return Path(cases_path)
    if agent.spec.evals is None:
        raise ForgeError(
            f"{agent.source}: no eval cases: add 'evals.cases' to the spec or pass cases_path"
        )
    return Path(agent.source).parent / agent.spec.evals.cases


def _judge_step(verdict: JudgeVerdict, started_ms: int) -> TraceStep:
    return TraceStep(
        type="judge",
        provider=verdict.provider,
        model=verdict.model,
        started_ms=started_ms,
        duration_ms=verdict.duration_ms,
        tokens_in=verdict.usage.input_tokens
        + verdict.usage.cache_read_tokens
        + verdict.usage.cache_write_tokens,
        tokens_out=verdict.usage.output_tokens,
        cost_usd_estimated=verdict.cost_usd,
        price_source=verdict.price_source,
        content=verdict.reason,
        data={"status": verdict.status, "score": verdict.score},
    )


def _run_case(
    agent: Agent,
    adapter: ChatAdapter,
    case: EvalCase,
    judge_fn: _Judge | None,
    tools: ToolRegistry | None,
    prices: PriceTable,
) -> CaseResult:
    recorder = TraceRecorder()
    error: str | None = None
    output = ""
    checks: list[CheckResult] = []
    verdict: JudgeVerdict | None = None
    try:
        result = run(
            agent,
            case.input,
            adapter,
            tools=tools,
            prices=prices,
            observers=(recorder,),
            run_id=f"eval-{case.id}",
        )
    except (RunError, ProviderError) as err:
        error = f"{type(err).__name__}: {err}"
    else:
        output = result.output
        called = [c.name for r in result.responses for c in r.message.tool_calls]
        checks = run_checks(case.checks, output, called, result.violations)
        if case.rubric is not None:
            if judge_fn is None:
                verdict = JudgeVerdict(status="error", reason=NO_JUDGE)
            else:
                verdict = judge_fn(case.rubric, case.input, output)
                end = max((s.started_ms + s.duration_ms for s in recorder.steps), default=0)
                recorder.steps.append(_judge_step(verdict, end))

    cost = recorder.cost_usd + (verdict.cost_usd if verdict else 0.0)
    recorder.cost_usd = cost  # trace metrics cover the agent run and its judge
    trace = recorder.to_trace(
        id=f"{agent.spec.name}-{case.id}",
        title=f"eval {case.id}",
        source=trace_source(adapter.provider, agent.spec.model.id),
    )
    passed = error is None and all(c.passed for c in checks) and (verdict is None or verdict.passed)
    return CaseResult(
        id=case.id,
        input=case.input,
        output=output,
        passed=passed,
        checks=tuple(checks),
        judge=verdict,
        error=error,
        cost_usd=round(cost, 8),
        trace=trace,
    )


def _calibrate(cases: CasesFile, judge_fn: _Judge | None) -> CalibrationReport | None:
    if not cases.calibration:
        return None
    if judge_fn is None:
        return CalibrationReport(error="no judge configured")
    items = tuple(
        CalibrationItem(ex.input, ex.verdict, judge_fn(ex.rubric, ex.input, ex.output))
        for ex in cases.calibration
    )
    return CalibrationReport(items=items)


def _check_prices(
    gate: GateSpec, agent: Agent, adapter: ChatAdapter, judge_fn: _Judge | None, prices: PriceTable
) -> None:
    """With a cost gate every call must be priceable, or the gate would undercount."""
    if gate.max_usd is None:
        return
    pairs = [(adapter.provider, agent.spec.model.id)]
    if judge_fn is not None:
        pairs.append((judge_fn.adapter.provider, judge_fn.model))
    for provider, model in pairs:
        if prices.get(provider, model) is None:
            raise ForgeError(
                f"no price for {provider}/{model} in prices.yaml; cannot enforce evals.gate.max_usd"
            )


def run_evals(
    agent: Agent,
    adapter: ChatAdapter,
    *,
    judge_adapter: ChatAdapter | None = None,
    cases_path: str | Path | None = None,
    tools: ToolRegistry | None = None,
    prices: PriceTable | None = None,
) -> EvalReport:
    """Run every eval case, judge rubrics, measure judge calibration, apply the gate.

    `cases_path` defaults to `agent.spec.evals.cases`, relative to the agent.yaml. The
    judge is `judge_adapter` when given, else an adapter built from `evals.judge`; its
    model is `evals.judge.id` (or the agent's model id when there is no judge spec).
    A case that fails with `RunError` or `ProviderError` is a failed case, not an
    exception. When the cost so far exceeds `gate.max_usd`, the remaining cases are
    skipped and the report says so.
    """
    path = _cases_path(agent, cases_path)
    cases = load_cases(path)
    gate = agent.spec.evals.gate if agent.spec.evals else GateSpec()
    table = prices if prices is not None else default_prices()
    judge_fn = _resolve_judge(agent, judge_adapter, table)
    _check_prices(gate, agent, adapter, judge_fn, table)

    results: list[CaseResult] = []
    total = 0.0
    stopped: str | None = None
    for case in cases.cases:
        if stopped is not None:
            results.append(CaseResult(id=case.id, input=case.input, skipped=True))
            continue
        result = _run_case(agent, adapter, case, judge_fn, tools, table)
        results.append(result)
        total += result.cost_usd
        if gate.max_usd is not None and total > gate.max_usd:
            stopped = (
                f"cost ${total:.6f} exceeded gate.max_usd ${gate.max_usd} after case '{case.id}'"
            )

    calibration: CalibrationReport | None = None
    if cases.calibration:
        if stopped is not None:
            calibration = CalibrationReport(error="skipped: cost cap reached")
        else:
            calibration = _calibrate(cases, judge_fn)
            if calibration is not None:
                total += calibration.cost_usd

    passed_n = sum(1 for r in results if r.passed)
    pass_rate = passed_n / len(results)
    total = round(total, 8)
    failures: list[str] = []
    if pass_rate < gate.pass_rate:
        failures.append(f"pass rate {pass_rate:.2%} < gate.pass_rate {gate.pass_rate:.2%}")
    if gate.max_usd is not None and total > gate.max_usd:
        failures.append(f"cost ${total:.6f} > gate.max_usd ${gate.max_usd}")

    return EvalReport(
        agent=agent.spec.name,
        passed=not failures,
        pass_rate=pass_rate,
        cost_usd=total,
        gate_pass_rate=gate.pass_rate,
        gate_max_usd=gate.max_usd,
        cases=tuple(results),
        gate_failures=tuple(failures),
        stopped=stopped,
        calibration=calibration,
        cases_path=str(path),
    )
