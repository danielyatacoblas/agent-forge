"""Full local demo at $0: validate, run with MCP tools, trace, eval, cost, export, HTTP API.

    make demo                                   # or: uv run python scripts/demo_local.py
    uv run python scripts/demo_local.py --fake  # instant: scripted model, no Ollama needed

The model is a local Ollama model when one is reachable (DEMO_MODEL, default qwen3:4b),
otherwise the scripted `fake` provider. No paid provider is ever called: the HTTP API only
serves copies of the agents switched to the local or fake provider.

Stop the HTTP API with Ctrl+C. Everything the demo writes goes to .forge/ (git-ignored)
and demo/export/.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".forge" / "demo"
QUESTION = "¿Tienen martillos? ¿Cuántos quedan?"


def say(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def forge(*args: str, check: bool = True) -> int:
    cmd = [sys.executable, "-m", "agent_forge.cli", *args]
    print("$ forge " + " ".join(args), flush=True)
    code = subprocess.run(cmd, cwd=ROOT, env=_env()).returncode
    if check and code != 0:
        raise SystemExit(f"step failed (exit {code}): forge {' '.join(args)}")
    return code


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env.setdefault("OLLAMA_TIMEOUT", "1200")
    # MCP stdio servers are started with `python`: make it this environment's python.
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
    return env


def ollama_model(wanted: str) -> str | None:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    if "://" not in host:
        host = f"http://{host}"
    try:
        tags = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=3).json()
    except (httpx.HTTPError, ValueError):
        return None
    names = {m.get("name") for m in tags.get("models", [])}
    return wanted if wanted in names else None


def demo_agents(provider: str, model: str) -> Path:
    """Copies of the example agents that can only run locally (no paid provider)."""
    out = WORK / "agents"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for name in ("basic.yaml", "tienda-mcp.yaml"):
        src = ROOT / "examples" / name
        data: dict[str, Any] = yaml.safe_load(src.read_text(encoding="utf-8"))
        data["model"]["provider"] = provider
        data["model"]["id"] = model
        data["model"].pop("cache", None)
        data["description"] = f"Local demo copy of {name}: runs on {provider}/{model} at $0."
        system = str(data["prompt"]["system"])
        if system.startswith("./"):
            data["prompt"]["system"] = (src.parent / system).read_text(encoding="utf-8")
        for tool in data.get("tools", []):
            mcp = tool["mcp"]
            mcp["args"] = [
                str((src.parent / a).resolve()) if a.endswith(".py") else a
                for a in mcp.get("args", [])
            ]
        data.get("guardrails", {}).pop("max_usd_per_run", None)
        (out / name).write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    return out


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def serve(agents: Path, port: int, token: str, once: bool) -> None:
    port = port or free_port()
    env = _env() | {"FORGE_API_TOKEN": token}
    cmd = [sys.executable, "-m", "agent_forge.cli", "serve", str(agents), "--port", str(port)]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            if proc.poll() is not None:
                raise SystemExit(f"forge serve exited with code {proc.returncode}")
            try:
                health = httpx.get(f"{base}/healthz", timeout=1)
                if health.status_code == 200 and health.json() == {"status": "ok"}:
                    break
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(0.5)
        else:
            raise SystemExit("forge serve did not start")
        headers = {"Authorization": f"Bearer {token}"}
        listed = httpx.get(f"{base}/v1/agents", headers=headers, timeout=10)
        if listed.status_code != 200:
            raise SystemExit(f"GET /v1/agents -> {listed.status_code}: {listed.text[:300]}")
        agents_list = listed.json()
        print("agents:", ", ".join(a["id"] for a in agents_list["agents"]), flush=True)
        reply = httpx.post(
            f"{base}/v1/agents/tienda-mcp/run",
            headers=headers,
            json={"input": "¿A qué hora abren el sábado?"},
            timeout=1800,
        ).json()
        print(
            "POST /v1/agents/tienda-mcp/run ->",
            json.dumps(
                {k: reply.get(k) for k in ("output", "steps", "stop_reason", "cost_usd")},
                ensure_ascii=False,
            ),
            flush=True,
        )
        if once:
            return
        print(
            f"\nAPI running on {base}  (Ctrl+C to stop)\n"
            f'  curl -s -H "Authorization: Bearer {token}" -H "Content-Type: application/json" '
            f'-d \'{{"input": "Tienen martillos?"}}\' {base}/v1/agents/tienda-mcp/run',
            flush=True,
        )
        stop = threading.Event()
        try:
            while proc.poll() is None and not stop.wait(1):
                pass
        except KeyboardInterrupt:
            print("\nstopping...", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--fake", action="store_true", help="scripted model, skip Ollama")
    parser.add_argument("--model", default=os.environ.get("DEMO_MODEL", "qwen3:4b"))
    parser.add_argument("--port", type=int, default=0, help="0 = pick a free port")
    parser.add_argument("--no-serve", action="store_true", help="skip the HTTP API step")
    parser.add_argument("--once", action="store_true", help="serve one request, then stop")
    args = parser.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    model = None if args.fake else ollama_model(args.model)
    provider, model_id = ("ollama", model) if model else ("fake", "scripted")
    say(f"Agent Forge local demo: provider {provider}/{model_id}, cost $0")
    if not args.fake and model is None:
        print(f"Ollama or {args.model} not found: using the scripted fake model instead.")

    say("1. Validate the examples (structure, capabilities, data policy)")
    forge("validate", "examples/basic.yaml", "examples/tienda-mcp.yaml")
    forge("validate", "examples/invalid/capability-mismatch.yaml", check=False)

    say("2. Run an agent with real MCP tools")
    trace = WORK / "trace.json"
    ledger = WORK / "ledger.sqlite"
    forge(
        "run", "examples/tienda-mcp.yaml", "--provider", provider, "--model", model_id,
        "-i", QUESTION, "--trace-out", str(trace), "--ledger", str(ledger),
    )  # fmt: skip

    say("3. The trace (every model and tool call, honest source)")
    t = json.loads(trace.read_text(encoding="utf-8"))
    print("source:", t["source"])
    for s in t["steps"]:
        print(f"  {s['type']:<11} {s['duration_ms']:>8} ms  {s['content'][:70]!r}")

    say("4. Evals: checks + judge + gate (offline fake agent and judge)")
    forge("eval", "examples/basic-evals.yaml", "--provider", "fake", "--judge-provider", "fake")

    say("5. Cost ledger")
    forge("cost", "--ledger", str(ledger))

    say("6. Demo export for the portfolio site")
    forge("demo", "export")

    if not args.no_serve:
        say("7. HTTP API (forge serve) with a one-time token")
        serve(demo_agents(provider, model_id), args.port, secrets.token_urlsafe(24), args.once)

    say("Done")


if __name__ == "__main__":
    main()
