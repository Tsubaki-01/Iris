<p align="center">
  <img src="imgs/logo/logo.png" alt="Iris logo" width="420">
</p>

<h1 align="center">Iris</h1>

<p align="center">
  <strong>Declare Agents in YAML. Embed durable execution into Python.</strong>
</p>

<p align="center">
  <a href="README_zh.md">简体中文</a> ·
  <a href="https://tsubaki-01.github.io/iris-web/">Website</a> ·
  <a href="docs/getting-started/quickstart.md">Quickstart</a> ·
  <a href="docs/architecture/overview.md">Architecture</a> ·
  <a href="docs/index.md">Docs</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
</p>

---

**Iris** is a local-first, lightweight Agent Kit for Python developers. It organizes model calls, tool execution, context engineering, human-in-the-loop (HITL) interaction, and durable run lifecycles into a composable core—so you can start from a terminal assistant and embed the exact same YAML Agent into your Python application or web host.

## Architecture

```mermaid
flowchart LR
    YAML["agent.yaml"] --> Runner["AgentRunner"]
    Host["CLI / Python / Web Host"] --> Runner
    Runner --> Runtime["AgentRuntime<br/>Context + Model & Tool Loop"]
    Runtime --> Provider["ProviderClient<br/>Responses / Chat Completions"]
    Runtime --> Tools["Python / MCP / Command / Subagent"]
    Runner --> Store["LifecycleStore<br/>In-Memory / SQLite"]
    Runtime -->|"Commit facts"| Store
    Runner --> Host
```

- **`AgentRunner`** owns logical runs, HITL resume, cancellation, recovery, and persistence.
- **`AgentRuntime`** executes a single activation (context budgeting, compaction, tool bridge) and commits exact facts via `RuntimeCommitPort`.
- **Host application** owns UI, user input, and process lifecycle.

## Quickstart (3 Minutes)

Requires **Python 3.12+**, [`uv`](https://docs.astral.sh/uv/), and a model API key.

```powershell
git clone https://github.com/Tsubaki-01/Iris.git
cd Iris
uv sync
```

Create `agent.yaml`:

```yaml
name: first-agent
model: deepseek/deepseek-flash
system: You are a helpful assistant. State your evidence clearly and never fabricate project facts.
```

Set credentials and launch the terminal host:

```powershell
# PowerShell (Bash/Zsh: export IRIS_PROVIDER_API_KEYS__DEEPSEEK="your-api-key")
$env:IRIS_PROVIDER_API_KEYS__DEEPSEEK = "your-api-key"
uv run iris chat agent.yaml
```

> Defaults to the `responses` API style. For services requiring Chat Completions, set `model.api_style: chat_completions`. See [Quickstart](docs/getting-started/quickstart.md) and [Python SDK](docs/getting-started/python-sdk.md) to add file tools, SQLite persistence, and Python embedding.

## Key Capabilities

- **Config-First & Embeddable**: Declare models, system prompts/context, permissions, and tools in YAML; share the exact same config between `iris chat` and `AgentRunner.from_config_path()`.
- **Durable Lifecycle & Safe Recovery**: First-class `Session` / `Run` / `Activation` / `Checkpoint` state in memory or SQLite, typed HITL (`permission` & `question`), fail-closed `outcome_unknown` recovery, session branching (`fork`), and optional Docker + SQLite environment snapshots.
- **Context Engineering Built In**: Unified request token budgeting, large-result offloading + `context_read`/`context_search`, deterministic pruning & trimming, compaction, per-step `ContextSource`, session working memory, and deferred `tool_search`.
- **Composable Tooling & Extensions**: Python `@tool` / `BaseTool`, MCP (STDIO / Streamable HTTP / SSE), Native & Docker command/Python execution, project `SKILL.md`, subagent delegation with proxied HITL, Hooks, ToolMiddleware, and Decision evaluators.
- **Optional Long-Term & Host Capabilities**: Long-term Memory (SQLite + Markdown mirror + idle generation), Project Evolution, persistent Goals & Markdown Todos, multimodal images, streaming ASR, SSE/WebSocket gateway, and OpenTelemetry tracing.

## Documentation

Full documentation (in Chinese, synced to [iris-web](https://tsubaki-01.github.io/iris-web/)):

| Layer | Entry Points |
| --- | --- |
| **Getting Started** | [Quickstart](docs/getting-started/quickstart.md) · [Core Concepts](docs/getting-started/concepts.md) · [Python SDK](docs/getting-started/python-sdk.md) |
| **How-To Guides** | [Configuration](docs/guides/configuration.md) · [Tools & MCP](docs/guides/tools-and-mcp.md) · [Sessions & HITL](docs/guides/sessions-and-hitl.md) · [Context](docs/guides/context-management.md) · [Skills & Subagents](docs/guides/skills-and-delegation.md) · [Memory & Goals](docs/guides/memory-and-goals.md) · [Media, Streaming & OTel](docs/guides/media-streaming-observability.md) · [Extensions](docs/guides/extensions.md) · [Troubleshooting](docs/guides/troubleshooting.md) |
| **Architecture & ADRs** | [Overview](docs/architecture/overview.md) · [Lifecycle & Recovery](docs/architecture/lifecycle-and-recovery.md) · [Context Engineering](docs/architecture/context-engineering.md) · [Tools & Extensions](docs/architecture/tools-and-extensions.md) · [Memory & Evolution](docs/architecture/memory-and-evolution.md) · [ADRs](docs/architecture/adr/0001-runner-runtime-store-split.md) |
| **Reference** | [Configuration](docs/reference/configuration.md) · [SDK](docs/reference/sdk.md) · [Tools](docs/reference/tools.md) · [Context](docs/reference/context.md) · [Memory & Goals](docs/reference/memory-and-goals.md) · [Media & Streaming](docs/reference/media-and-streaming.md) · [CLI](docs/reference/cli.md) |

## Contributing & License

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, module ownership, testing, and PR guidelines, and [SECURITY.md](SECURITY.md) for vulnerability disclosure. Released under the [MIT License](LICENSE).

## Star History

<a href="https://www.star-history.com/?repos=Tsubaki-01%2FIris&type=date&logscale=&legend=bottom-right">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=Tsubaki-01/Iris&type=date&theme=dark&legend=bottom-right" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=Tsubaki-01/Iris&type=date&legend=bottom-right" />
   <img alt="Star History Chart" width="65%" src="https://api.star-history.com/chart?repos=Tsubaki-01/Iris&type=date&legend=bottom-right" />
 </picture>
</a>
