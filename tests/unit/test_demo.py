from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

from agent_forge.demo import _check_source as check_source  # pyright: ignore[reportPrivateUsage]
from agent_forge.demo import export_demo, load_scenarios, record_demo, recorded_warnings
from agent_forge.errors import ForgeError
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    out = tmp_path_factory.mktemp("export") / "out"
    return out, export_demo(ROOT, out)


def test_manifest_follows_the_contract(exported: tuple[Path, dict[str, Any]]) -> None:
    out, manifest = exported
    on_disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert manifest["project"] == "agent-forge"
    assert manifest["generated_at"].endswith("Z")
    assert manifest["repo_url"].startswith("https://github.com/")
    for item in manifest["items"]:
        assert {"id", "title", "kind", "path"} <= set(item)
        assert (out / item["path"]).is_file()
    kinds = {i["kind"] for i in manifest["items"]}
    assert kinds == {"schema", "agent", "trace"}


def test_traces_are_honest(exported: tuple[Path, dict[str, Any]]) -> None:
    out, manifest = exported
    traces = [i for i in manifest["items"] if i["kind"] == "trace"]
    ids = {i["id"] for i in traces}
    assert {s.id for s in load_scenarios(ROOT)} <= ids  # every scenario has a main trace
    for item in traces:
        trace = json.loads((out / item["path"]).read_text(encoding="utf-8"))
        assert trace["source"] == item["source"]
        assert trace["source"] == "synthetic" or trace["source"].startswith("ollama:")
        assert {"id", "title", "source", "input", "steps", "output", "metrics"} <= set(trace)
        assert {"latency_ms", "ttft_ms", "tokens_total", "cost_usd_estimated"} <= set(
            trace["metrics"]
        )
        assert trace["metrics"]["cost_usd_estimated"] == 0


def test_claude_and_gemini_are_pending(exported: tuple[Path, dict[str, Any]]) -> None:
    pending = {(p["provider"], p["model"]) for p in exported[1]["pending_live_runs"]}
    assert ("anthropic", "claude-haiku-5-5") in pending
    assert ("gemini-vertex", "gemini-3.8-flash") in pending
    for p in exported[1]["pending_live_runs"]:
        assert p["status"] == "pendiente: requiere gasto"


def test_tool_scenario_runs_real_mcp_tools(exported: tuple[Path, dict[str, Any]]) -> None:
    trace = json.loads((exported[0] / "traces" / "support-bot-es.json").read_text("utf-8"))
    results = [s["content"] for s in trace["steps"] if s["type"] == "tool_result"]
    assert any("14 unidades" in r for r in results)  # stock from the demo MCP server


def test_exported_agents_match_the_schema(exported: tuple[Path, dict[str, Any]]) -> None:
    out, manifest = exported
    schema = json.loads((out / "schema.json").read_text(encoding="utf-8"))
    for item in manifest["items"]:
        if item["kind"] != "agent":
            continue
        data = yaml.safe_load((out / item["path"]).read_text(encoding="utf-8"))
        if item["id"].startswith("invalid-"):
            assert item["valid"] is False
            continue
        assert item["valid"] is True
        jsonschema.validate(data, schema)
        assert not str(data["prompt"]["system"]).startswith("./")  # prompts are inlined


def test_recorded_traces_take_precedence(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "demo" / "recorded").mkdir(parents=True)
    (root / "examples").mkdir()
    (root / "examples" / "a.yaml").write_text(
        "version: 1\nname: a\nmodel: {provider: fake, id: x}\nprompt: {system: hi}\n", "utf-8"
    )
    (root / "demo" / "scenarios.yaml").write_text(
        "scenarios:\n  - {id: s1, title: S1, agent: examples/a.yaml, input: hola}\n", "utf-8"
    )
    recorded = {
        "id": "s1",
        "title": "S1",
        "source": "ollama:llama3.2",
        "input": "hola",
        "steps": [{"type": "llm", "provider": "ollama", "model": "llama3.2"}],
        "output": "hola!",
        "metrics": {},
    }
    (root / "demo" / "recorded" / "s1.json").write_text(json.dumps(recorded), "utf-8")
    manifest = export_demo(root, root / "demo" / "export")
    trace_item = next(i for i in manifest["items"] if i["kind"] == "trace")
    assert trace_item["source"] == "ollama:llama3.2"


@pytest.mark.parametrize(
    ("source", "provider", "ok"),
    [
        ("synthetic", "fake", True),
        ("synthetic", "anthropic", False),
        ("ollama:m", "ollama", True),
        ("ollama:m", "gemini-vertex", False),
        ("live:anthropic:claude-haiku-5-5", "anthropic", True),
        ("live:anthropic:claude-haiku-5-5", "fake", False),
        ("claude", "anthropic", False),
    ],
)
def test_source_must_match_steps(source: str, provider: str, ok: bool) -> None:
    trace = {"id": "t", "source": source, "steps": [{"type": "llm", "provider": provider}]}
    if ok:
        check_source(trace)
    else:
        with pytest.raises(ForgeError, match="does not match"):
            check_source(trace)


def test_export_refuses_outside_root(tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    with pytest.raises(ForgeError, match="refusing to replace"):
        export_demo(ROOT, outside)


def test_ungrounded_real_run_is_exported_next_to_synthetic(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "demo" / "recorded").mkdir(parents=True)
    (root / "examples").mkdir()
    (root / "examples" / "a.yaml").write_text(
        "version: 1\nname: a\nmodel: {provider: fake, id: x}\nprompt: {system: hi}\n", "utf-8"
    )
    (root / "demo" / "scenarios.yaml").write_text(
        "scenarios:\n"
        "  - id: s1\n    title: S1\n    agent: examples/a.yaml\n    input: stock?\n"
        "    synthetic:\n"
        "      - tool_calls: [{name: stock, arguments: {sku: A}}]\n"
        "      - text: hay 3\n",
        "utf-8",
    )
    real = {
        "id": "s1",
        "title": "S1",
        "source": "ollama:deepseek-r1:8b",
        "input": "stock?",
        "steps": [{"type": "llm", "provider": "ollama", "model": "deepseek-r1:8b"}],
        "output": "hay 5",
        "metrics": {},
    }
    (root / "demo" / "recorded" / "s1.json").write_text(json.dumps(real), "utf-8")
    manifest = export_demo(root, root / "demo" / "export")
    traces = {i["id"]: i for i in manifest["items"] if i["kind"] == "trace"}
    assert traces["s1"]["source"] == "synthetic"
    assert traces["s1-ollama"]["source"] == "ollama:deepseek-r1:8b"
    assert "tool calling not triggered" in traces["s1-ollama"]["warnings"][0]
    exported = json.loads((root / "demo" / "export" / "traces" / "s1-ollama.json").read_text())
    assert exported["id"] == "s1-ollama"
    assert exported["warnings"] == traces["s1-ollama"]["warnings"]


@pytest.mark.parametrize(
    ("trace", "expected"),
    [
        ({"steps": [{"type": "tool_call"}], "output": "ok"}, []),
        ({"steps": [], "output": "ok", "error": "ProviderError: timed out"}, ["run failed"]),
        (
            {
                "steps": [
                    {"type": "tool_call"},
                    {"type": "llm", "data": {"stop_reason": "max_tokens"}},
                ],
                "output": "",
            },
            ["empty answer (stop_reason=max_tokens)"],
        ),
        ({"steps": [{"type": "llm"}], "output": "15 unidades"}, ["tool calling not triggered"]),
    ],
)
def test_recorded_warnings(trace: dict[str, Any], expected: list[str]) -> None:
    scenario = next(s for s in load_scenarios(ROOT) if s.id == "support-bot-es")
    found = recorded_warnings(scenario, trace)
    assert len(found) == len(expected)
    for got, want in zip(found, expected, strict=True):
        assert got.startswith(want)


def test_record_rejects_unknown_scenarios() -> None:
    with pytest.raises(ForgeError, match="unknown scenario id"):
        record_demo(ROOT, "qwen3:4b", {"nope"})


def test_ollama_timeout_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_forge.adapters.ollama import DEFAULT_TIMEOUT, OllamaAdapter

    monkeypatch.setenv("OLLAMA_TIMEOUT", "900")
    assert OllamaAdapter()._timeout == 900
    monkeypatch.setenv("OLLAMA_TIMEOUT", "bad")
    assert OllamaAdapter()._timeout == DEFAULT_TIMEOUT
    assert OllamaAdapter(timeout=5)._timeout == 5
