"""`forge` command line."""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer

from agent_forge import __version__
from agent_forge.adapters import build_adapter
from agent_forge.adapters.fake import FakeJudgeAdapter
from agent_forge.cost import DEFAULT_LEDGER, Ledger, PriceTable
from agent_forge.errors import ForgeError, SpecError
from agent_forge.obs import Observer, OtelObserver, TraceRecorder, make_tracer, trace_source
from agent_forge.runtime import run as run_agent
from agent_forge.spec import Agent, load_agent, schema_json, with_model
from agent_forge.spec.models import JudgeSpec
from agent_forge.textfmt import print_answer
from agent_forge.tools import open_agent_tools
from agent_forge.types import Message, ToolCall

app = typer.Typer(
    name="forge",
    help="Declare an agent once in agent.yaml; run it on any provider.",
    no_args_is_help=True,
    add_completion=False,
)
demo_app = typer.Typer(help="Build the demo export consumed by the portfolio site.")
app.add_typer(demo_app, name="demo")

ProviderOpt = Annotated[str | None, typer.Option(help="Override model.provider (e.g. fake).")]
ModelOpt = Annotated[str | None, typer.Option(help="Override model.id.")]
OtelOpt = Annotated[
    str, typer.Option(help="OpenTelemetry spans: none, console or otlp (needs the otlp extra).")
]


def _err(message: str) -> None:
    typer.echo(message, err=True)


def _fail(err: Exception) -> typer.Exit:
    _err(f"error: {err}")
    return typer.Exit(code=1)


def _ask_approval(call: ToolCall) -> bool:
    """Interactive yes/no for tools in guardrails.require_approval. Non-interactive = no."""
    if not sys.stdin.isatty():
        _err(f"denied tool '{call.name}': approval needed and no interactive terminal")
        return False
    args = json.dumps(call.arguments, ensure_ascii=False)
    return typer.confirm(f"Run tool '{call.name}' with {args}?", default=False, err=True)


def _observers(otel: str, recorder: TraceRecorder | None) -> list[Observer]:
    observers: list[Observer] = []
    if recorder is not None:
        observers.append(recorder)
    if otel != "none":
        observers.append(OtelObserver(make_tracer(otel)))
    return observers


def _load(path: Path, provider: str | None, model: str | None) -> Agent:
    return with_model(load_agent(path), provider=provider, model_id=model)


@app.command()
def validate(
    paths: Annotated[list[Path], typer.Argument(help="agent.yaml files to check.")],
) -> None:
    """Check agent.yaml files against the spec, provider capabilities and data policy."""
    failed = 0
    for path in paths:
        try:
            agent = load_agent(path)
        except SpecError as err:
            failed += 1
            _err(f"FAIL {err}")
            continue
        m = agent.spec.model
        typer.echo(f"OK   {path.as_posix()}: agent '{agent.spec.name}' ({m.provider}/{m.id})")
    if failed:
        raise typer.Exit(code=1)


@app.command()
def run(
    path: Annotated[Path, typer.Argument(help="agent.yaml to run.")],
    input_text: Annotated[str, typer.Option("--input", "-i", help="User message.")],
    provider: ProviderOpt = None,
    model: ModelOpt = None,
    trace_out: Annotated[
        Path | None, typer.Option(help="Write the run trace (demo-contract JSON) here.")
    ] = None,
    otel: OtelOpt = "none",
    ledger: Annotated[Path, typer.Option(help="Cost ledger (SQLite).")] = DEFAULT_LEDGER,
    no_ledger: Annotated[bool, typer.Option(help="Do not record cost.")] = False,
    raw: Annotated[
        bool, typer.Option(help="Print the answer exactly as the model wrote it.")
    ] = False,
) -> None:
    """Run one turn of an agent and print its answer. Usage and cost go to stderr."""
    recorder = TraceRecorder()
    book = None if no_ledger else Ledger(ledger)
    source = ""
    try:
        agent = _load(path, provider, model)
        source = trace_source(agent.spec.model.provider, agent.spec.model.id)
        adapter = build_adapter(agent.spec.model)
        with open_agent_tools(agent) as tools:
            result = run_agent(
                agent,
                input_text,
                adapter,
                tools=tools,
                ledger=book,
                observers=_observers(otel, recorder),
                approve=_ask_approval,
            )
    except ForgeError as err:
        raise _fail(err) from None
    finally:
        if trace_out is not None and recorder.steps:
            trace = recorder.to_trace(id=path.stem, title=path.stem, source=source)
            trace_out.write_text(json.dumps(trace, indent=2, ensure_ascii=False), "utf-8")
        if book is not None:
            book.close()

    print_answer(result.output, raw=raw)
    u = result.usage
    m = agent.spec.model
    _err(
        f"[{m.provider}/{m.id}] steps={result.steps} stop={result.stop_reason} "
        f"in={u.input_tokens} out={u.output_tokens} cache_write={u.cache_write_tokens} "
        f"cache_read={u.cache_read_tokens} cost_usd~{result.cost_usd:.6f} run={result.run_id}"
    )
    for v in result.violations:
        _err(f"guardrail: {v}")
    if result.stop_reason == "refusal":
        _err("warning: the model declined this request (stop_reason=refusal)")
        raise typer.Exit(code=3)
    if result.stop_reason == "max_tokens":
        _err("warning: answer cut at model.max_tokens; raise it in agent.yaml")
    if result.violations:
        raise typer.Exit(code=4)


@app.command()
def chat(
    path: Annotated[Path, typer.Argument(help="agent.yaml to chat with.")],
    provider: ProviderOpt = None,
    model: ModelOpt = None,
    session: Annotated[
        str | None, typer.Option(help="Persist history under this name (.forge/sessions).")
    ] = None,
    otel: OtelOpt = "none",
    ledger: Annotated[Path, typer.Option(help="Cost ledger (SQLite).")] = DEFAULT_LEDGER,
) -> None:
    """Interactive chat. Empty line or /exit quits."""
    from agent_forge.memory import SessionStore

    store = SessionStore() if session else None
    book = Ledger(ledger)
    try:
        agent = _load(path, provider, model)
        adapter = build_adapter(agent.spec.model)
        history: list[Message] = store.load(session) if store and session else []
        total = 0.0
        with open_agent_tools(agent) as tools:
            typer.echo(f"{agent.spec.name} ({agent.spec.model.provider}/{agent.spec.model.id})")
            while True:
                try:
                    line = input("> ").strip()
                except EOFError:
                    break
                if not line or line == "/exit":
                    break
                result = run_agent(
                    agent,
                    line,
                    adapter,
                    history,
                    tools=tools,
                    ledger=book,
                    observers=_observers(otel, None),
                    approve=_ask_approval,
                )
                new = list(result.new_messages)
                history = [*history, *new]
                if store and session:
                    store.append(session, new)
                total += result.cost_usd
                print_answer(result.output)
                _err(f"  steps={result.steps} cost_usd~{result.cost_usd:.6f} total~{total:.6f}")
    except ForgeError as err:
        raise _fail(err) from None
    finally:
        book.close()
        if store:
            store.close()


def _with_judge(agent: Agent, provider: str | None, model: str | None) -> Agent:
    """Override evals.judge from the command line (both fields default to the spec's)."""
    if provider is None and model is None:
        return agent
    evals = agent.spec.evals
    if evals is None:
        raise ForgeError("this agent has no 'evals' section")
    current = evals.judge
    judge = JudgeSpec.model_validate(
        {
            "provider": provider or (current.provider if current else agent.spec.model.provider),
            "id": model or (current.id if current else agent.spec.model.id),
        }
    )
    spec = agent.spec.model_copy(update={"evals": evals.model_copy(update={"judge": judge})})
    return replace(agent, spec=spec)


@app.command(name="eval")
def eval_cmd(
    path: Annotated[Path, typer.Argument(help="agent.yaml with an evals section.")],
    provider: ProviderOpt = None,
    model: ModelOpt = None,
    judge_provider: Annotated[str | None, typer.Option(help="Override the judge provider.")] = None,
    judge_model: Annotated[str | None, typer.Option(help="Override the judge model id.")] = None,
    cases: Annotated[Path | None, typer.Option(help="Cases file (default: evals.cases).")] = None,
    out: Annotated[Path | None, typer.Option(help="Write the JSON report here.")] = None,
    md: Annotated[Path | None, typer.Option(help="Write the Markdown report here.")] = None,
) -> None:
    """Run eval cases; exit code 1 when the gate fails."""
    from agent_forge.evals import run_evals

    try:
        agent = _with_judge(_load(path, provider, model), judge_provider, judge_model)
        adapter = build_adapter(agent.spec.model)
        judge = agent.spec.evals.judge if agent.spec.evals else None
        judge_adapter = None
        if judge is not None:
            judge_adapter = (
                FakeJudgeAdapter() if judge.provider == "fake" else build_adapter(judge.provider)
            )
        with open_agent_tools(agent) as tools:
            report = run_evals(
                agent, adapter, judge_adapter=judge_adapter, cases_path=cases, tools=tools
            )
    except ForgeError as err:
        raise _fail(err) from None

    if out is not None:
        out.write_text(json.dumps(report.to_json(), indent=2, ensure_ascii=False), "utf-8")
    if md is not None:
        md.write_text(report.to_markdown(), "utf-8")
    typer.echo(report.to_markdown())
    if not report.passed:
        raise typer.Exit(code=1)


@app.command()
def serve(
    agents_dir: Annotated[Path, typer.Argument(help="Folder with agent.yaml files.")],
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
    no_auth: Annotated[
        bool, typer.Option(help="Allow requests without a token (loopback host only).")
    ] = False,
) -> None:
    """Serve agents over HTTP (FastAPI). Needs FORGE_API_TOKEN unless --no-auth on loopback."""
    try:
        import uvicorn

        from agent_forge.server import create_app, load_agents_dir
    except ImportError as err:
        raise _fail(ForgeError(f"{err}; install the extra: uv sync --extra serve")) from None

    token = os.environ.get("FORGE_API_TOKEN") or None
    if token is None and not (no_auth and host in ("127.0.0.1", "localhost", "::1")):
        raise _fail(ForgeError("set FORGE_API_TOKEN (or --no-auth with a loopback --host)"))
    try:
        agents = load_agents_dir(agents_dir)
    except ForgeError as err:
        raise _fail(err) from None
    application = create_app(
        agents, token=token, allow_no_auth=token is None, tools_factory=open_agent_tools
    )
    uvicorn.run(application, host=host, port=port)


@app.command()
def cost(
    run_id: Annotated[str | None, typer.Option("--run", help="Only this run id.")] = None,
    limit: Annotated[int, typer.Option(help="Rows to show.")] = 20,
    ledger: Annotated[Path, typer.Option(help="Cost ledger (SQLite).")] = DEFAULT_LEDGER,
    prices: Annotated[bool, typer.Option(help="Show the price table instead.")] = False,
) -> None:
    """Show USD per call from the ledger, or the dated price table."""
    if prices:
        table = PriceTable.load()
        stale = {(p.provider, p.model) for p in table.stale(dt.date.today())}
        typer.echo("provider/model  input  output  per 1M tokens  checked  verified  source")
        for p in table.prices:
            flag = "  RE-CHECK" if (p.provider, p.model) in stale else ""
            typer.echo(
                f"{p.provider}/{p.model}  {p.input}  {p.output}  {p.checked}  "
                f"{'yes' if p.verified else 'NO'}  {p.source}{flag}"
            )
        return
    if not ledger.exists():
        typer.echo("no ledger yet: run an agent first")
        return
    book = Ledger(ledger)
    rows = book.rows(run_id, limit)
    typer.echo("ts  run  agent  provider/model  in  out  cache_r  cache_w  usd")
    for r in rows:
        usd = "n/a" if r.cost_usd is None else f"{r.cost_usd:.6f}"
        typer.echo(
            f"{r.ts}  {r.run_id[:8]}  {r.agent}  {r.provider}/{r.model}  "
            f"{r.usage.input_tokens}  {r.usage.output_tokens}  {r.usage.cache_read_tokens}  "
            f"{r.usage.cache_write_tokens}  {usd}"
        )
    typer.echo(f"total_usd~{book.total_usd(run_id):.6f}")
    book.close()


@app.command()
def new(
    name: Annotated[str, typer.Argument(help="Agent name (lowercase, digits, '-').")],
    template: Annotated[str, typer.Option(help="basic, rag-assistant or support-bot.")] = "basic",
    directory: Annotated[
        Path | None, typer.Option("--dir", help="Target folder (default: ./NAME).")
    ] = None,
) -> None:
    """Create a new agent project from a template."""
    from agent_forge.templates import create_project

    try:
        target = create_project(name, template, directory or Path(name))
    except ForgeError as err:
        raise _fail(err) from None
    typer.echo(f"created {target.as_posix()}")
    typer.echo(f"next: forge validate {(target / 'agent.yaml').as_posix()}")


@app.command()
def schema(
    out: Annotated[Path | None, typer.Option(help="Write to this file instead of stdout.")] = None,
) -> None:
    """Print the JSON Schema for agent.yaml (generated from the spec models)."""
    text = schema_json()
    if out is None:
        typer.echo(text, nl=False)
    else:
        out.write_text(text, encoding="utf-8", newline="\n")
        typer.echo(f"wrote {out.as_posix()}")


@app.command()
def version() -> None:
    """Print the Agent Forge version."""
    typer.echo(__version__)


@demo_app.command("export")
def demo_export(
    root: Annotated[Path, typer.Option(help="Repository root.")] = Path(),
    out: Annotated[Path | None, typer.Option(help="Default: ROOT/demo/export.")] = None,
) -> None:
    """Write manifest.json, traces/, agents/ and schema.json for the portfolio site."""
    from agent_forge.demo import export_demo

    try:
        manifest = export_demo(root, out or root / "demo" / "export")
    except ForgeError as err:
        raise _fail(err) from None
    for item in manifest["items"]:
        typer.echo(f"{item['kind']:<6} {item['path']}  source={item.get('source', '-')}")


@demo_app.command("record")
def demo_record(
    model: Annotated[str, typer.Option(help="Ollama model, e.g. deepseek-r1:8b.")],
    root: Annotated[Path, typer.Option(help="Repository root.")] = Path(),
    scenario: Annotated[
        list[str] | None, typer.Option(help="Only these scenario ids (repeatable).")
    ] = None,
) -> None:
    """Record real traces with a local Ollama model (free) into ROOT/demo/recorded/."""
    from agent_forge.demo import record_demo

    try:
        written = record_demo(root, model, set(scenario) if scenario else None)
    except ForgeError as err:
        raise _fail(err) from None
    for path in written:
        typer.echo(f"wrote {path.as_posix()}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
