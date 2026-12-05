"""Demo export for the portfolio site (see docs/demo-export.md).

Honesty rules:
- A trace's `source` says where its model output came from: `synthetic` (scripted fake
  adapter), `ollama:<model>` (real local run) or `live:<provider>:<model>` (paid run).
- Claude and Gemini runs are listed under `pending_live_runs` until a real paid run exists.
- Free local runs carry a separate, labelled "equivalent cost" estimate.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from agent_forge import __version__
from agent_forge.adapters import FakeAdapter, build_adapter
from agent_forge.adapters.base import ChatAdapter
from agent_forge.cost import PriceTable
from agent_forge.errors import ForgeError, SpecError
from agent_forge.obs import TraceRecorder, trace_source
from agent_forge.runtime import run
from agent_forge.spec import Agent, load_agent, schema_json, with_model
from agent_forge.spec.loader import FILE_PREFIXES
from agent_forge.tools import open_agent_tools
from agent_forge.types import CompletionResponse, Message, Part, TextPart, ToolCall, Usage

PROJECT = "agent-forge"
REPO_URL = "https://github.com/danielyatacoblas/agent-forge"
SCENARIOS_FILE = Path("demo") / "scenarios.yaml"
RECORDED_DIR = Path("demo") / "recorded"
EQUIVALENT = ("anthropic", "claude-haiku-5-5")
PENDING_LIVE = [
    ("anthropic", "claude-haiku-5-5"),
    ("anthropic", "claude-sonnet-5-5"),
    ("gemini-vertex", "gemini-3.8-flash"),
    ("deepseek-vertex", "deepseek-v4.1-flash-maas"),
]


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    agent: Path
    input: str
    script: tuple[CompletionResponse, ...]
    expects_tools: bool = False


def _response(step: dict[str, Any], model: str, index: int) -> CompletionResponse:
    usage = step.get("usage", {})
    parts: list[Part] = []
    if step.get("text"):
        parts.append(TextPart(str(step["text"])))
    calls = step.get("tool_calls", [])
    for j, call in enumerate(calls):
        parts.append(ToolCall(f"call_{index}_{j}", str(call["name"]), dict(call["arguments"])))
    return CompletionResponse(
        message=Message(role="assistant", parts=tuple(parts)),
        usage=Usage(int(usage.get("input", 0)), int(usage.get("output", 0))),
        stop_reason="tool_use" if calls else "end_turn",
        provider="fake",
        model=model,
    )


def load_scenarios(root: Path) -> list[Scenario]:
    path = root / SCENARIOS_FILE
    if not path.is_file():
        raise ForgeError(f"scenarios file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out: list[Scenario] = []
    for row in data["scenarios"]:
        script = tuple(
            _response(step, "scripted", i) for i, step in enumerate(row.get("synthetic", []))
        )
        out.append(
            Scenario(
                id=str(row["id"]),
                title=str(row["title"]),
                agent=root / str(row["agent"]),
                input=str(row["input"]),
                script=script,
                expects_tools=any(step.get("tool_calls") for step in row.get("synthetic", [])),
            )
        )
    return out


def run_scenario(
    scenario: Scenario,
    agent: Agent,
    adapter: ChatAdapter,
    *,
    source: str,
    equivalent: bool,
) -> dict[str, Any]:
    """Run one scenario and return its contract trace (errors are kept in the trace)."""
    recorder = TraceRecorder()
    # On ForgeError the recorder already holds the error; the trace shows it.
    with open_agent_tools(agent) as tools, contextlib.suppress(ForgeError):
        run(agent, scenario.input, adapter, tools=tools, observers=[recorder])
    price = PriceTable.load().get(*EQUIVALENT) if equivalent else None
    return recorder.to_trace(id=scenario.id, title=scenario.title, source=source, equivalent=price)


def synthetic_trace(scenario: Scenario) -> dict[str, Any]:
    agent = with_model(load_agent(scenario.agent), provider="fake", model_id="scripted")
    return run_scenario(
        scenario, agent, FakeAdapter(scenario.script), source="synthetic", equivalent=False
    )


def record_demo(root: Path, model: str, only: set[str] | None = None) -> list[Path]:
    """Run every scenario on a local Ollama model and save real traces. Free; no network
    beyond localhost."""
    out_dir = root / RECORDED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    scenarios = load_scenarios(root)
    unknown = (only or set()) - {s.id for s in scenarios}
    if unknown:
        raise ForgeError(f"unknown scenario id(s): {', '.join(sorted(unknown))}")
    for scenario in scenarios:
        if only and scenario.id not in only:
            continue
        agent = with_model(load_agent(scenario.agent), provider="ollama", model_id=model)
        adapter = build_adapter(agent.spec.model)
        trace = run_scenario(
            scenario, agent, adapter, source=trace_source("ollama", model), equivalent=True
        )
        path = out_dir / f"{scenario.id}.json"
        path.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", "utf-8")
        written.append(path)
    return written


class _BlockDumper(yaml.SafeDumper):
    """Writes multi-line strings as `|` blocks so inlined prompts stay readable."""


def _str_representer(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    style = "|" if "\n" in value else None
    return dumper.represent_scalar(  # pyright: ignore[reportUnknownMemberType]
        "tag:yaml.org,2002:str", value, style=style
    )


_BlockDumper.add_representer(str, _str_representer)


def _self_contained_yaml(path: Path) -> tuple[str, bool]:
    """Agent yaml with file-referenced prompts inlined, plus whether it validates."""
    raw = path.read_text(encoding="utf-8")
    try:
        agent = load_agent(path)
    except SpecError:
        return raw, False
    data = yaml.safe_load(raw)
    system = data.get("prompt", {}).get("system", "")
    if isinstance(system, str) and system.startswith(FILE_PREFIXES):
        data["prompt"]["system"] = agent.system_prompt
    body: str = yaml.dump(  # pyright: ignore[reportUnknownMemberType]
        data, Dumper=_BlockDumper, sort_keys=False, allow_unicode=True, width=100
    )
    return "# yaml-language-server: $schema=../schema.json\n" + body, True


def _clear(folder: Path) -> None:
    """Delete every file under `folder`, then empty subfolders when the OS allows it.

    Files, not the folder itself: sync clients (Google Drive, OneDrive) often hold a lock
    on directories, which makes removing the tree fail on Windows.
    """
    for path in sorted(folder.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_file() or path.is_symlink():
            path.unlink()
        else:
            with contextlib.suppress(OSError):
                path.rmdir()


def export_demo(root: Path, out: Path) -> dict[str, Any]:
    """Write the demo export. Only writes inside `out`, which is recreated."""
    root = root.resolve()
    out = out.resolve()
    if out.exists():
        if not out.is_relative_to(root):
            raise ForgeError(f"refusing to replace {out}: not inside {root}")
        _clear(out)
    (out / "agents").mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)
    items: list[dict[str, Any]] = []

    (out / "schema.json").write_text(schema_json(), encoding="utf-8", newline="\n")
    items.append(
        {"id": "schema", "title": "agent.yaml JSON Schema", "kind": "schema", "path": "schema.json"}
    )

    examples = sorted((root / "examples").glob("*.yaml"))
    invalid = sorted((root / "examples" / "invalid").glob("*.yaml"))
    for path in [*examples, *invalid]:
        is_invalid_dir = path.parent.name == "invalid"
        agent_id = f"invalid-{path.stem}" if is_invalid_dir else path.stem
        text, valid = _self_contained_yaml(path)
        (out / "agents" / f"{agent_id}.yaml").write_text(text, encoding="utf-8", newline="\n")
        first = text.splitlines()[0] if text else ""
        title = first.lstrip("# ").strip() if first.startswith("#") and is_invalid_dir else agent_id
        items.append(
            {
                "id": agent_id,
                "title": title,
                "kind": "agent",
                "path": f"agents/{agent_id}.yaml",
                "valid": valid,
            }
        )

    recorded_dir = root / RECORDED_DIR
    for scenario in load_scenarios(root):
        recorded = recorded_dir / f"{scenario.id}.json"
        traces: list[tuple[str, str, dict[str, Any]]] = []
        if recorded.is_file():
            real = json.loads(recorded.read_text(encoding="utf-8"))
            warnings = recorded_warnings(scenario, real)
            if not warnings:
                traces.append((scenario.id, scenario.title, real))
            else:
                # Keep the honest real run, but next to (not instead of) the synthetic one.
                real["warnings"] = warnings
                real["id"] = f"{scenario.id}-ollama"
                traces.append((scenario.id, scenario.title, synthetic_trace(scenario)))
                traces.append((real["id"], f"{scenario.title} (Ollama, con avisos)", real))
        else:
            traces.append((scenario.id, scenario.title, synthetic_trace(scenario)))
        for trace_id, title, trace in traces:
            _check_source(trace)
            path = out / "traces" / f"{trace_id}.json"
            path.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", "utf-8")
            item: dict[str, Any] = {
                "id": trace_id,
                "title": title,
                "kind": "trace",
                "path": f"traces/{trace_id}.json",
                "source": trace["source"],
            }
            if trace.get("warnings"):
                item["warnings"] = trace["warnings"]
            items.append(item)

    live_sources = {i["source"] for i in items if str(i.get("source", "")).startswith("live:")}
    manifest: dict[str, Any] = {
        "project": PROJECT,
        "version": __version__,
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_url": REPO_URL,
        "items": items,
        "pending_live_runs": [
            {
                "provider": p,
                "model": m,
                "status": "pendiente: requiere gasto",
                "note": "Adapter implemented and tested with mocks; no paid run yet.",
            }
            for p, m in PENDING_LIVE
            if f"live:{p}:{m}" not in live_sources
        ],
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def recorded_warnings(scenario: Scenario, trace: dict[str, Any]) -> list[str]:
    """Reasons a real run cannot stand in for its scenario. Empty list = usable as is."""
    found: list[str] = []
    steps: list[dict[str, Any]] = trace.get("steps", [])
    if trace.get("error"):
        found.append(f"run failed: {trace['error']}")
    elif not str(trace.get("output", "")).strip():
        llm = [s for s in steps if s.get("type") == "llm"]
        stop = llm[-1].get("data", {}).get("stop_reason") if llm else None
        found.append(f"empty answer (stop_reason={stop})")
    no_tools = not any(s.get("type") == "tool_call" for s in steps)
    if scenario.expects_tools and no_tools and not trace.get("error"):
        found.append(
            "tool calling not triggered: the model answered without calling any tool, so "
            "facts in the answer (stock, prices, hours) are not grounded and may be invented"
        )
    return found


def _check_source(trace: dict[str, Any]) -> None:
    """Refuse traces whose source label does not match their steps."""
    source = str(trace.get("source", ""))
    providers = {s.get("provider") for s in trace.get("steps", []) if s.get("type") == "llm"}
    if source == "synthetic":
        ok = providers <= {"fake", None}
    elif source.startswith("ollama:"):
        ok = providers <= {"ollama"}
    elif source.startswith("live:"):
        ok = providers <= {source.split(":")[1]}
    else:
        ok = False
    if not ok:
        raise ForgeError(
            f"trace {trace.get('id')}: source '{source}' does not match step providers "
            f"{sorted(p for p in providers if p)}"
        )


__all__ = [
    "Scenario",
    "export_demo",
    "load_scenarios",
    "record_demo",
    "recorded_warnings",
    "run_scenario",
    "synthetic_trace",
]
