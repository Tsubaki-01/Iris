<p align="center">
  <img src="imgs/logo/logo.png" alt="Iris logo" width="420">
</p>

<h1 align="center">Iris</h1>

<p align="center">
  <strong>用 YAML 声明 Agent，用 Python 接入自己的应用。</strong>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="https://tsubaki-01.github.io/iris-web/">官网与文档站</a> ·
  <a href="docs/getting-started/quickstart.md">快速开始</a> ·
  <a href="docs/architecture/overview.md">架构总览</a> ·
  <a href="docs/index.md">文档首页</a> ·
  <a href="CONTRIBUTING.md">参与贡献</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
</p>

---

**Iris** 是面向 Python 开发者的本地优先、轻量级 Agent Kit。它将模型调用、工具执行、上下文工程、人工交互与运行状态持久化组织在边界清晰的可组合内核中——从终端助手起步，无缝嵌入你自己的脚本、服务或桌面/Web 宿主。

## 整体架构

```mermaid
flowchart LR
    YAML["agent.yaml"] --> Runner["AgentRunner"]
    Host["CLI / Python / Web 宿主"] --> Runner
    Runner --> Runtime["AgentRuntime<br/>上下文 + 模型与工具循环"]
    Runtime --> Provider["ProviderClient<br/>Responses / Chat Completions"]
    Runtime --> Tools["Python / MCP / 命令 / 子 Agent"]
    Runner --> Store["LifecycleStore<br/>内存 / SQLite"]
    Runtime -->|"提交运行事实"| Store
    Runner --> Host
```

- **`AgentRunner`**：完整任务入口，管理 Run 生命周期、人工回复、取消、恢复与存储。
- **`AgentRuntime`**：单次激活内环，负责上下文预算、压缩与工具桥接，通过 `RuntimeCommitPort` 提交事实。
- **宿主应用**：负责 UI、用户输入与进程资源生命周期。

## 3 分钟快速上手

需要 **Python 3.12+**、[`uv`](https://docs.astral.sh/uv/) 及可用的模型 API Key：

```powershell
git clone https://github.com/Tsubaki-01/Iris.git
cd Iris
uv sync
```

新建 `agent.yaml`：

```yaml
name: first-agent
model: deepseek/deepseek-flash
system: 你是一个中文助手，清楚说明依据，不编造项目事实。
```

设置凭据并启动终端助手：

```powershell
# PowerShell（Bash/Zsh: export IRIS_PROVIDER_API_KEYS__DEEPSEEK="替换为你的 API key"）
$env:IRIS_PROVIDER_API_KEYS__DEEPSEEK = "替换为你的 API key"
uv run iris chat agent.yaml
```

> 默认使用 `responses` 协议；若服务仅支持 Chat Completions，设置 `model.api_style: chat_completions`。继续阅读[快速开始](docs/getting-started/quickstart.md)或[接入 Python 应用](docs/getting-started/python-sdk.md)。

## 核心特性

- **配置与代码边界清晰**：YAML 声明模型、上下文、权限与工具；CLI 与自定义 Python 宿主复用同一配置。
- **可恢复的运行生命周期**：内存 / SQLite 权威状态、typed 人工确认与提问（HITL）、fail-closed `outcome_unknown` 恢复、会话历史分支（`fork`）及可选环境快照。
- **完整上下文工程**：统一请求 token 预算、大结果外置与 `context_read`/`context_search` 回读、确定性剪枝裁剪、历史摘要、每步 `ContextSource`、会话工作记忆与延迟 `tool_search`。
- **可组合工具与扩展**：Python `@tool`/`BaseTool`、MCP（STDIO / Streamable HTTP / SSE）、Native & Docker 命令执行、项目 `SKILL.md`、子 Agent 委派（含代理 HITL）、Hook、ToolMiddleware 与 Decision 评估器。
- **按需启用高级能力**：长期记忆（SQLite + Markdown 投影 + 空闲生成）、项目经验与有限修订（Evolution）、跨 Run Goal 与 Todo 清单、多模态图片、流式 ASR、SSE/WebSocket 网关与 OpenTelemetry 观测。

## 文档导航

| 层次 | 入口 |
| --- | --- |
| **开始使用** | [快速开始](docs/getting-started/quickstart.md) · [核心概念](docs/getting-started/concepts.md) · [接入 Python 应用](docs/getting-started/python-sdk.md) |
| **使用指南** | [配置 Agent](docs/guides/configuration.md) · [工具与 MCP](docs/guides/tools-and-mcp.md) · [会话与 HITL](docs/guides/sessions-and-hitl.md) · [上下文管理](docs/guides/context-management.md) · [Skill 与委派](docs/guides/skills-and-delegation.md) · [记忆与目标](docs/guides/memory-and-goals.md) · [媒体、流式与观测](docs/guides/media-streaming-observability.md) · [扩展点](docs/guides/extensions.md) · [故障排查](docs/guides/troubleshooting.md) |
| **架构与决策** | [架构总览](docs/architecture/overview.md) · [运行与恢复](docs/architecture/lifecycle-and-recovery.md) · [上下文工程](docs/architecture/context-engineering.md) · [工具与扩展](docs/architecture/tools-and-extensions.md) · [记忆与演化](docs/architecture/memory-and-evolution.md) · [ADR 记录](docs/architecture/adr/0001-runner-runtime-store-split.md) |
| **参考手册** | [配置](docs/reference/configuration.md) · [运行 SDK](docs/reference/sdk.md) · [工具](docs/reference/tools.md) · [Context](docs/reference/context.md) · [记忆与长期能力](docs/reference/memory-and-goals.md) · [媒体与流式](docs/reference/media-and-streaming.md) · [CLI](docs/reference/cli.md) |

## 参与贡献与许可

贡献流程、开发环境与测试约定见 [CONTRIBUTING.md](CONTRIBUTING.md)，安全披露见 [SECURITY.md](SECURITY.md)。项目基于 [MIT License](LICENSE) 开源。

## Star History

<a href="https://www.star-history.com/?repos=Tsubaki-01%2FIris&type=date&logscale=&legend=bottom-right">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=Tsubaki-01/Iris&type=date&theme=dark&legend=bottom-right" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=Tsubaki-01/Iris&type=date&legend=bottom-right" />
   <img alt="Star History Chart" width="65%" src="https://api.star-history.com/chart?repos=Tsubaki-01/Iris&type=date&legend=bottom-right" />
 </picture>
</a>
