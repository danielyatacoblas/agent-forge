# MCP tools

An agent gets its tools from MCP servers declared in `agent.yaml`. Agent Forge connects to
them, lists their tools, and hands them to the agent loop.

## Declaring servers

Each entry under `tools` is one server, with exactly one transport:

```yaml
tools:
  # stdio: Agent Forge starts the process and talks over stdin/stdout
  - mcp:
      command: python
      args: ["./mcp_servers/tienda_server.py"]
      env: { TIENDA_DB: "./data/tienda.db" }   # optional
  # streamable HTTP: the server is already running
  - mcp: { url: "http://localhost:8808/mcp" }
```

- **stdio** (`command`, `args`, `env`): the process starts with its working directory set
  to the folder of the `agent.yaml`, so relative paths in `args` work. It inherits only a
  minimal environment (`PATH`, and `SYSTEMROOT`, `APPDATA`, etc. on Windows; `HOME`,
  `PATH`, etc. elsewhere) plus what `env` sets. API keys in your shell do **not** leak to
  the server unless you pass them in `env`. Server stderr goes to your stderr.
- **HTTP** (`url`): streamable HTTP. `args` and `env` are not allowed.

Tool names must be unique across all of an agent's servers; a duplicate is an error that
names both servers.

## Using them from Python

```python
from agent_forge.mcp import open_tools
from agent_forge.runtime.loop import run
from agent_forge.spec.loader import load_agent

agent = load_agent("examples/support.yaml")
with open_tools(agent, timeout=30) as tools:  # connects every server
    result = run(agent, "¿Tienen martillos?", adapter, tools=tools)
# here every session is closed and every server process has stopped
```

`open_tools` also accepts a list of `McpServerSpec` (then `base_dir` sets the stdio cwd).
`timeout` (default 30 s) bounds each tool call; `connect_timeout` (default: `timeout`)
bounds starting each server and listing its tools. A server that cannot connect raises
`ForgeError` naming it, for example `MCP server tools[0] (python ./srv.py): cannot connect`.

A tool call never raises. A tool error (`isError`), a protocol error or a timeout comes back
as a tool result with `is_error=True`, so the model can see it and recover. Images, audio
and binary resources are not sent to the model; the result says they were there, e.g.
`[image not shown: image/png, ~2048 bytes]`.

Try it with the example server, which costs nothing to run:

```sh
python examples/mcp_servers/tienda_server.py                  # stdio
python examples/mcp_servers/tienda_server.py --http --port 8808
```

## Security

- **Tool output is untrusted data.** Text from an MCP server reaches the model only inside
  a tool result. Agent Forge never runs instructions found in it and never adds it to the
  system prompt. The example tool `leer_resena` returns a review with an injected "ignore
  your instructions" line; the integration tests check it stays a tool result. Your system
  prompt should still tell the model that tool results are data.
- **`guardrails.require_approval`** lists tools that run only after a human says yes
  (`run(..., approve=callback)`). Use it for anything that writes, sends or spends.
- **`guardrails.allow_hosts`**: when it is not empty, an HTTP server's host must be on the
  list. `open_tools(agent)` checks this before connecting, and `run()` checks it again.
  Loopback hosts are always allowed; hosts blocked by the data policy never are.
- **`guardrails.tool_output_max_chars`** truncates long tool output before it reaches the
  model.
- A stdio server runs with your user's permissions. Only declare servers you trust, and
  pin their versions.
