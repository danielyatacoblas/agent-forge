from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_forge.cli import app
from tests.conftest import EXAMPLES, ROOT

runner = CliRunner()


def test_validate_ok() -> None:
    result = runner.invoke(app, ["validate", str(EXAMPLES / "basic.yaml")])
    assert result.exit_code == 0
    assert "OK" in result.output
    assert "anthropic/claude-haiku-5-5" in result.output


def test_validate_rejects_each_invalid_example() -> None:
    files = sorted((EXAMPLES / "invalid").glob("*.yaml"))
    result = runner.invoke(app, ["validate", *map(str, files)])
    assert result.exit_code == 1
    assert result.output.count("FAIL") == len(files)


def test_run_with_fake_provider() -> None:
    result = runner.invoke(
        app, ["run", str(EXAMPLES / "basic.yaml"), "--provider", "fake", "-i", "hola"]
    )
    assert result.exit_code == 0, result.output
    assert "[fake] hola" in result.output
    assert "steps=1" in result.output


def test_run_writes_trace_and_ledger(tmp_path: Path) -> None:
    trace_file = tmp_path / "trace.json"
    ledger = tmp_path / "ledger.sqlite"
    args = ["run", str(EXAMPLES / "basic.yaml"), "--provider", "fake", "-i", "hola"]
    result = runner.invoke(app, [*args, "--trace-out", str(trace_file), "--ledger", str(ledger)])
    assert result.exit_code == 0, result.output
    trace = json.loads(trace_file.read_text(encoding="utf-8"))
    assert trace["source"] == "synthetic"
    assert trace["steps"][0]["type"] == "llm"

    shown = runner.invoke(app, ["cost", "--ledger", str(ledger)])
    assert shown.exit_code == 0
    assert "fake/claude-haiku-5-5" in shown.output
    assert "total_usd~0.000000" in shown.output


def test_cost_prices_lists_sources() -> None:
    result = runner.invoke(app, ["cost", "--prices"])
    assert result.exit_code == 0
    assert "anthropic/claude-haiku-5-5" in result.output
    assert "https://platform.claude.com" in result.output


def test_cost_without_ledger(tmp_path: Path) -> None:
    result = runner.invoke(app, ["cost", "--ledger", str(tmp_path / "none.sqlite")])
    assert "no ledger yet" in result.output


def test_eval_offline_gate_passes() -> None:
    result = runner.invoke(
        app,
        [
            "eval",
            str(EXAMPLES / "basic-evals.yaml"),
            "--provider",
            "fake",
            "--judge-provider",
            "fake",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "PASSED" in result.output


def test_eval_gate_failure_exits_1(tmp_path: Path) -> None:
    cases = tmp_path / "cases.yaml"
    cases.write_text(
        "version: 1\ncases:\n  - id: c\n    input: hola\n    checks: {contains: adios}\n",
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        [
            "eval",
            str(EXAMPLES / "basic-evals.yaml"),
            "--provider",
            "fake",
            "--judge-provider",
            "fake",
            "--cases",
            str(cases),
        ],
    )
    assert result.exit_code == 1
    assert "FAILED" in result.output


@pytest.mark.parametrize("template", ["basic", "rag-assistant", "support-bot"])
def test_new_creates_a_valid_project(tmp_path: Path, template: str) -> None:
    target = tmp_path / template
    result = runner.invoke(app, ["new", "mi-agente", "--template", template, "--dir", str(target)])
    assert result.exit_code == 0, result.output
    assert (target / "agent.schema.json").is_file()
    checked = runner.invoke(app, ["validate", str(target / "agent.yaml")])
    assert checked.exit_code == 0, checked.output
    assert "agent 'mi-agente'" in checked.output


def test_new_refuses_bad_input(tmp_path: Path) -> None:
    assert runner.invoke(app, ["new", "Bad Name", "--dir", str(tmp_path / "a")]).exit_code == 1
    result = runner.invoke(app, ["new", "ok", "--template", "nope", "--dir", str(tmp_path / "b")])
    assert result.exit_code == 1
    assert "unknown template" in result.output
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "x.txt").write_text("x", encoding="utf-8")
    result = runner.invoke(app, ["new", "ok", "--dir", str(tmp_path / "c")])
    assert "not empty" in result.output


def test_serve_requires_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FORGE_API_TOKEN", raising=False)
    result = runner.invoke(app, ["serve", str(EXAMPLES), "--host", "0.0.0.0"])
    assert result.exit_code == 1
    assert "FORGE_API_TOKEN" in result.output


def test_run_reports_invalid_spec() -> None:
    bad = EXAMPLES / "invalid" / "unknown-provider.yaml"
    result = runner.invoke(app, ["run", str(bad), "-i", "x"])
    assert result.exit_code == 1
    assert "model.provider" in result.output


def test_schema_stdout_matches_committed_file(tmp_path: Path) -> None:
    result = runner.invoke(app, ["schema"])
    assert result.exit_code == 0
    committed = (ROOT / "schemas" / "agent.schema.json").read_text(encoding="utf-8")
    assert result.output == committed

    out = tmp_path / "s.json"
    assert runner.invoke(app, ["schema", "--out", str(out)]).exit_code == 0
    assert out.read_text(encoding="utf-8") == committed


def test_cli_paths_use_forward_slashes() -> None:
    result = runner.invoke(app, ["validate", str(EXAMPLES / "invalid" / "blocked-host.yaml")])
    assert "\\" not in result.output.split(":")[0]
    assert "examples/invalid/blocked-host.yaml" in result.output
