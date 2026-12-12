# 配置 Agent

`agent.yaml` 声明一个 Agent 具备哪些能力，宿主应用负责驱动运行与资源生命周期。完整字段与默认值查[配置参考](../reference/configuration.md)。

## 1. 声明模型与协议

简单场景使用短写 `model: deepseek/deepseek-flash`；需要采样、输出上限或切换协议时使用展开形式：

```yaml
name: project-assistant
model:
  provider: deepseek
  name: deepseek-flash
  api_style: responses       # 可选 responses（默认）或 chat_completions
  temperature: 0.2
  max_tokens: 2048
  timeout: 60
system: 根据用户任务使用已配置能力，清楚区分观察和推测。
permissions:
  workspace: .
session:
  backend: sqlite
  path: .iris/session.db
```

关键约定：

- **协议构造期固定**：若服务仅支持 Chat Completions，显式设置 `api_style: chat_completions` 并重建 Runner；Iris 不会在请求失败后静默切换协议。
- **内置逻辑 provider**：`openai`、`anthropic`、`deepseek`。自定义网关通过进程配置 `init_config(providers=...)` 注册，并配合 `IRIS_PROVIDER_API_KEYS__<NAME>` 提供凭据。
- **`max_tokens` 与 `timeout` 均为单次模型请求级参数**，不等于整次 Run 的步数上限或命令执行超时。

## 2. 将系统要求拆为结构化 `context.yaml`

当需要分别维护身份、规则、固定资料与当前任务背景时，将 `system` 替换为 `context.path`（两者互斥，必须二选一）：

```yaml
name: project-assistant
model: deepseek/deepseek-flash
context:
  path: context.yaml
```

同目录创建 `context.yaml`：

```yaml
system:
  slots:
    - name: identity
      order: 10
      content: 你是项目阅读助手。
    - name: rules
      order: 20
      content:
        - 先读取实际文件，再描述实现。
        - 将事实、推断和建议分别表达。
before_current_input:
  slots:
    - name: task_background
      content: 当前使用者熟悉 Python，但可能初次接触此仓库。
```

更多动态上下文与预算配置见[上下文管理指南](context-management.md)。

## 3. 按需开启可选能力

功能开关只声明本领域配置，不会隐式替你完成全部宿主接线（例如开启 `command` 不会自动注册 `exec.command`；SDK 开启 `memory.generation` 需额外绑定维护协调器）：

| 需求 | YAML 配置段 | 对应指南 |
| --- | --- | --- |
| 内置 / Python 工具 | `tools.builtin`、`tools.python` | [工具、MCP 与命令执行](tools-and-mcp.md) |
| 外部 MCP 服务 | `mcp.path` | [工具、MCP 与命令执行](tools-and-mcp.md) |
| 本地 Shell / Python / Docker | `command` + `tools.builtin` 中的 `exec.*` | [工具、MCP 与命令执行](tools-and-mcp.md) |
| 项目 Skill / 子 Agent | `skills` / `tools.subagent` | [Skill 与子 Agent 委派](skills-and-delegation.md) |
| 长期记忆与项目经验 | `memory` / `evolution` / `maintenance` | [记忆、经验与目标清单](memory-and-goals.md) |
| 持续目标与会话待办 | `goal` / `todo` | [记忆、经验与目标清单](memory-and-goals.md) |
| 环境恢复点（Docker + SQLite） | `environment_recovery.enabled: true` | [会话、HITL 与恢复](sessions-and-hitl.md) |
| 语音输入 / OTel 观测 | `speech` / `observability` | [媒体、流式与观测](media-streaming-observability.md) |

配置在构造 Runner 时冻结采用；修改配置后应关闭旧实例并重建 Runner。宿主可调用 `runner.describe_configuration()` 查看当前实例实际采用的冻结配置快照。

## 4. 使用内置模板快速起步

内置 Python scaffold 提供 `file-agent` 模板（CLI 仅提供 `iris chat`，无 `init` 子命令）：

```shell
uv run python -c "from iris.templates import scaffold_template; print(scaffold_template('file-agent', 'my-agent'))"
```

生成目录后按需编辑 `agent.yaml`，设置模型凭据，再执行 `uv run iris chat my-agent/agent.yaml`。
