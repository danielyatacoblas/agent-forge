from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent_forge.errors import SpecError
from agent_forge.spec import load_agent, validate_data, with_model
from tests.conftest import EXAMPLES


def _minimal(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "version": 1,
        "name": "demo",
        "model": {"provider": "anthropic", "id": "claude-haiku-5-5"},
        "prompt": {"system": "You are helpful."},
    }
    data.update(overrides)
    return data


def _issues(data: Any, base_dir: Path | None = None) -> list[str]:
    with pytest.raises(SpecError) as exc:
        validate_data(data, source="test.yaml", base_dir=base_dir)
    return exc.value.issues


@pytest.mark.parametrize("name", ["basic.yaml", "support.yaml"])
def test_valid_examples_load(name: str) -> None:
    agent = load_agent(EXAMPLES / name)
    assert agent.spec.version == 1
    assert "hardware store" in agent.system_prompt  # ./prompts/basic.md was resolved


def test_defaults_are_filled() -> None:
    agent = validate_data(_minimal())
    assert agent.spec.model.max_tokens == 1024
    assert agent.spec.guardrails.max_steps == 8
    assert agent.spec.memory.type == "window"
    assert agent.spec.tools == []
    assert agent.system_prompt == "You are helpful."


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "unknown-provider.yaml",
            ["model.provider: Input should be 'anthropic'", "(got 'openai')", "model.max_tokens"],
        ),
        (
            "missing-and-unknown-fields.yaml",
            [
                "name: String should match pattern",
                "model.id: Field required",
                "prompt.sytem: unknown field",
                "guardrails.max_steps: Input should be greater than or equal to 1",
            ],
        ),
        (
            "capability-mismatch.yaml",
            ["model.cache: provider 'ollama' does not support prompt caching"],
        ),
        (
            "blocked-host.yaml",
            [
                "guardrails.allow_hosts[1]: host 'api.deepseek.com' is blocked by data policy",
                "tools[0].mcp.url: host 'api.deepseek.com' is blocked",
            ],
        ),
        (
            "mcp-two-transports.yaml",
            ["tools[0].mcp: set exactly one of 'command' (stdio) or 'url' (HTTP)"],
        ),
    ],
)
def test_invalid_examples_are_rejected_with_clear_messages(name: str, expected: list[str]) -> None:
    with pytest.raises(SpecError) as exc:
        load_agent(EXAMPLES / "invalid" / name)
    text = "\n".join(exc.value.issues)
    for fragment in expected:
        assert fragment in text
    assert name in str(exc.value)  # the file name is in the message


def test_all_invalid_examples_are_covered() -> None:
    files = sorted(p.name for p in (EXAMPLES / "invalid").glob("*.yaml"))
    assert len(files) >= 3
    for path in files:
        with pytest.raises(SpecError):
            load_agent(EXAMPLES / "invalid" / path)


def test_yaml_syntax_error_reports_line(tmp_path: Path) -> None:
    bad = tmp_path / "agent.yaml"
    bad.write_text("version: 1\nname: [unclosed\n", encoding="utf-8")
    with pytest.raises(SpecError) as exc:
        load_agent(bad)
    assert "line 3" in exc.value.issues[0] or "line 2" in exc.value.issues[0]
    assert "YAML syntax error" in exc.value.issues[0]


def test_missing_file() -> None:
    with pytest.raises(SpecError, match="cannot read"):
        load_agent("does-not-exist.yaml")


@pytest.mark.parametrize("data", [None, [], "text", 3])
def test_top_level_must_be_a_mapping(data: Any) -> None:
    assert _issues(data) == ["(top level): expected a mapping of fields"]


def test_wrong_version() -> None:
    assert any(i.startswith("version:") for i in _issues(_minimal(version=2)))


def test_prompt_file_missing(tmp_path: Path) -> None:
    issues = _issues(_minimal(prompt={"system": "./nope.md"}), base_dir=tmp_path)
    assert issues[0].startswith("prompt.system: file not found: ./nope.md")


def test_prompt_file_empty(tmp_path: Path) -> None:
    (tmp_path / "empty.md").write_text("  \n", encoding="utf-8")
    issues = _issues(_minimal(prompt={"system": "./empty.md"}), base_dir=tmp_path)
    assert issues == ["prompt.system: file is empty: ./empty.md"]


def test_tools_rejected_when_provider_lacks_tool_calling() -> None:
    data = _minimal(
        model={"provider": "deepseek-vertex", "id": "deepseek-v4.1-flash-maas"},
        tools=[{"mcp": {"url": "http://localhost:8808/mcp"}}],
    )
    assert _issues(data) == [
        "tools: provider 'deepseek-vertex' does not support tool calling; "
        "remove 'tools' or pick another provider"
    ]


def test_http_mcp_rejects_stdio_only_fields() -> None:
    data = _minimal(tools=[{"mcp": {"url": "http://localhost/mcp", "args": ["x"]}}])
    assert "only apply to 'command'" in _issues(data)[0]


def test_mcp_needs_a_transport() -> None:
    assert "set exactly one" in _issues(_minimal(tools=[{"mcp": {}}]))[0]


def test_with_model_switches_provider_and_drops_cache() -> None:
    agent = validate_data(
        _minimal(
            model={"provider": "anthropic", "id": "claude-haiku-5-5", "cache": {"system": "1h"}}
        )
    )
    switched = with_model(agent, provider="ollama", model_id="deepseek-r1:8b")
    assert switched.spec.model.provider == "ollama"
    assert switched.spec.model.id == "deepseek-r1:8b"
    assert switched.spec.model.cache is None
    assert switched.system_prompt == agent.system_prompt


def test_with_model_rechecks_capabilities() -> None:
    agent = validate_data(_minimal(tools=[{"mcp": {"command": "uvx"}}]))
    with pytest.raises(SpecError, match="does not support tool calling"):
        with_model(agent, provider="deepseek-vertex")


def test_with_model_without_changes_returns_same_agent() -> None:
    agent = validate_data(_minimal())
    assert with_model(agent) is agent
