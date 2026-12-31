# agent_core

Shared library for the agent ecosystem. Provides the daemon runtime, socket
protocol, inference client, retrieval, web search, wisdom, learning, channels,
token-budgeted context compaction, a capture store for large tool results,
scratchpad, fetcher/chunker/converter, CLI REPL, an opt-in Discord gateway adapter, and an
**MCP worker layer** with risk-gated tool dispatch + audit. Agents subclass
`Agent`, implement a few handlers, and get the rest for free.

## Status

Extracted from PAL and in active use. Releases are git tags; what each one
changed is in [`CHANGELOG.md`](CHANGELOG.md). Two consumers: **PAL** (knowledge agent) and
**PARE** (RE-lab agent). Original design:
`docs/superpowers/specs/2026-04-25-agent-core-extraction-design.md` in the PAL repo.

## Architecture

An agent is a thin subclass of `Agent`. `run_daemon` wires the framework managers
onto it, builds the tool/command registries, binds a Unix socket, awaits the agent's
`astartup()` (where workers are loaded), and then dispatches each incoming message to the agent's handlers. The handlers `yield` messages; the
daemon encodes and streams them back to the client.

```mermaid
flowchart TB
    subgraph boot["startup — run_daemon(agent)"]
        CFG["load config"] --> MGRS["attach managers:<br/>inference · retrieval · websearch · fetcher<br/>profile · wisdom · learning · channels"]
        MGRS --> SU["agent.setup()"]
        SU --> AR["_attach_registries:<br/>ToolExecutor + CommandRegistry<br/>(cls.tools + register_tools())"]
        AR --> SOCK["bind unix socket"]
        SOCK --> AST["agent.astartup()<br/>(load workers)"]
    end
    AST --> CONN["per connection: read NDJSON messages"]
    CONN --> DISP{"message type?"}
    DISP -->|"ChatMessage"| HC["agent.handle_chat"]
    DISP -->|"CommandMessage"| HCMD["agent.handle_command"]
    DISP -->|"ToolApprovalResponse"| RESP["resolve approval future"]
    DISP -->|"other"| HO["agent.handle_other"]
    HC --> RUN["_run_handler: encode + write each yielded message"]
    HCMD --> RUN
    RUN --> CONN
```

### Worker discovery

MCP workers are declared in `workers.yaml`. `WorkerManager` connects each worker,
lists its tools (capturing per-tool risk tiers from MCP `_meta`), and synthesizes a
`Tool` subclass per tool that dispatches back through the `RiskAwareToolPool`. An
unreachable worker is logged and skipped — the agent still starts. `load_autoload()`
is the boot path and `load()`/`unload()`/`reload()` the runtime one; they are the
same code.

`discover_and_register` is the deprecated boot-only predecessor (see the changelog);
new code should use `WorkerManager`. Whichever you use, pass the `RiskAwareToolPool`,
never the inner `MCPClientPool` — both accept the same calls, and the inner one gates,
audits and records tiers for nothing.

```mermaid
flowchart LR
    YAML["workers.yaml"] --> REG["WorkerRegistry.load"]
    REG --> SPECS["WorkerSpec list"]
    SPECS --> DAR["WorkerManager.load / load_autoload"]
    DAR --> LT["per worker: RiskAwareToolPool.list_tools"]
    LT --> MCP["MCPClientPool → stdio / streamable_http worker"]
    MCP -->|"tool defs + _meta risk tiers"| MTC["make_tool_class"]
    MTC --> TC["Tool subclasses"]
    TC --> TE["ToolExecutor (LLM-facing schemas)"]
```

### Risk-gated dispatch

Every worker tool call flows through `RiskAwareToolPool`. It resolves an effective
risk tier — the **max** of the worker's `risk_default` floor, the per-tool tier
advertised over the wire, and any operator pin in `workers.yaml` — gates
high/critical calls on operator approval (delivered over the connection via
`ctx.emit`), and audits every dispatch to a JSONL log. A critical call also needs a
typed justification; approving one without it counts as a denial.

```mermaid
flowchart TD
    CALL["tool.run → pool.call_tool(worker, tool, args)"] --> RES["resolve_declared_tier:<br/>floor (risk_default) vs wire (_meta)"]
    RES --> GATE["RiskGate: apply operator pins"]
    GATE --> EFF["effective = max(floor, wire, pin)"]
    EFF --> Q{"high or critical?"}
    Q -->|"no"| EXEC["MCPClientPool.call_tool → worker"]
    Q -->|"yes"| APP["ToolApprovalRegistry + ctx.emit → operator"]
    APP -->|"approved"| EXEC
    APP -->|"denied / timeout"| BLOCK["error result to caller"]
    EXEC --> AUD[("AuditLog (JSONL)")]
    BLOCK --> AUD
```

## Installation

Install from git, pinned to a
[release tag](https://github.com/EdibleTuber/agent_core/tags):

```bash
pip install "agent_core @ git+https://github.com/EdibleTuber/agent_core.git@<tag>"
```

The Discord adapter needs the `discord` extra: `agent_core[discord] @ git+…`.

For development against a local checkout:

```bash
pip install -e /path/to/agent_core
```

## Building an agent

Subclass `agent_core.agent.Agent` and implement the handlers the daemon dispatches to.

**At minimum you must implement `handle_chat`** — it is the per-turn loop (call the
model, stream the reply, dispatch tool calls). The base class is a bare
`raise NotImplementedError`, so an agent that implements only
`setup`/`system_prompt`/`register_tools` will boot fine, register its tools, and serve
its socket — then fail on the **first chat message** with an empty `NotImplementedError`.
Don't get caught by this (PARE did).

Overrides:

- `handle_chat(self, msg, ctx) -> AsyncIterator[object]` — **required to converse.** Yield
  `StreamChunkMessage` / `ResponseMessage` / `ErrorMessage` / `ToolProgressMessage`. Use
  `agent_core.inference.InferenceClient` (`.stream()` / `.complete()`, with tool-call
  support) to talk to your model, and dispatch any tool calls through your tool pool so they
  are risk-gated + audited.
- `system_prompt(self, ctx) -> str` — **required** (also `NotImplementedError` in the base).
- `handle_command(self, msg, ctx)` — implement if you accept `/commands` (also a stub).
- `setup(self)` — optional; construct domain resources (framework managers are already populated).
- `register_tools(self)` — optional; return tool classes built at runtime. It runs before
  `astartup()`, so it is not the place for MCP workers.
- `astartup(self)` / `ashutdown(self)` — optional async hooks around serving. Load MCP
  workers from `astartup()` with `WorkerManager.load_autoload()`, and close them in
  `ashutdown()`. If `astartup()` raises, the daemon logs it and serves without them.

The terminal REPL (`agent_core.adapters.cli.run_repl`) is a **library, not an entry point**.
Each agent ships its own launcher that calls `run_repl(config.socket_path, renderer)` with a
`Renderer` (two methods: `splash()` and `format_message()`).

### Gotchas

- **Deprecated `discover_and_register` isn't resilient to unreachable workers.**
  It runs workers sequentially; an unreachable `streamable_http` worker's cancellation can
  cascade and cancel *sibling* workers' discovery, and closing clients logs a noisy but
  harmless anyio "cancel scope" traceback. If a healthy worker isn't registering, check
  whether an unreachable worker precedes it in the registry. `WorkerManager.load_autoload`
  gathers per worker and does not have this failure mode.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT. See [`LICENSE`](LICENSE).
