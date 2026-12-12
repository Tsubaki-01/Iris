# 配置参考

Iris 分为两层配置：**Agent YAML** 声明单个 Agent 的模型、上下文、工具与可选能力；**进程配置（`Config`）** 管理服务凭据、自定义 provider 注册与统一观测导出。使用示例见[配置 Agent 指南](../guides/configuration.md)。

## 1. 加载入口与相对路径规则

- `iris.agents.load_agent_config(path: str | Path) -> AgentConfig`：从 YAML 文件读取并校验。
- `iris.agents.parse_agent_config(raw_config: dict[str, Any], *, config_path: Path) -> AgentConfig`：校验已有字典。
- `AgentRunner.from_config_path(path)` / `AgentRunner.from_config(config, *, config_path=None)`：装配完整运行环境；省略 `config_path` 时以当前工作目录为相对路径基准。

| 配置路径 | 相对解析基准 |
| --- | --- |
| `permissions.workspace`、`session.path` | 声明它的 `agent.yaml` 所在目录 |
| `context.path`、`mcp.path`、`decision.path`、`tools.subagent` | 声明它的 `agent.yaml` 所在目录 |
| `context.yaml` 中 section 的 `template` | `context.yaml` 所在目录 |
| 子 Agent catalog 中的 child `path` | catalog YAML 所在目录 |
| `skills.root`、`prompts.root`、`memory.*` | 有效 `workspace` |
| 文件工具参数路径 | 当前 Agent 有效 `workspace` |

## 2. Agent YAML 顶层字段

配置严格拒绝未知字段；`system` 与 `context` 必须恰好二选一。

| 字段 | 默认值 / 必填 | 说明与详细参考 |
| --- | --- | --- |
| `name` | 必填非空字符串 | Agent 名称 |
| `model` | 必填 | `provider/model` 短写或完整 `ModelConfig` 对象 |
| `system` | `null` | 简单系统提示，与 `context` 互斥 |
| `context` | `null` | `{path: context.yaml}`；见 [Context 参考](context.md) |
| `tools` | 默认空列表，`web_provider: tavily` | 内置工具、Python 工具、子 Agent 与 Web 服务；见[工具参考](tools.md) |
| `permissions` | `workspace: "."`，`writes/execute: confirm` | 见下文第 4 节 |
| `session` | `backend: none`，`path: null` | 见下文第 4 节 |
| `compaction` | 自动上下文压缩预算 | 见 [Context 参考](context.md#5-压缩预算compaction) |
| `context_policy` | `enabled: true`，`deferred_tools: false`，`working_memory: false` | 见 [Context 参考](context.md#3-上下文策略与回读工具context_policy) |
| `skills` | `null`（声明对象后 `enabled` 默认仍为 `false`） | 见[工具参考](tools.md#6-skill-与子-agent) |
| `mcp` | `null` | 见[工具参考](tools.md#4-mcp) |
| `decision` | `null` | `{path: decision.yaml}`；见[工具参考](tools.md#8-decisionirisdecision) |
| `hooks` | `[]` | 固定生命周期/工具事件处理器；见[工具参考](tools.md#7-hook-与-middleware) |
| `middleware` | `{tools: []}` | 工具包装链；见[工具参考](tools.md#7-hook-与-middleware) |
| `command` | Native 模式 | 不自动注册 `exec.*` 工具；见[工具参考](tools.md#5-命令环境command) |
| `environment_recovery` | `{enabled: false}` | root 显式环境快照；child 禁止显式声明该段；见[SDK 参考](sdk.md#6-环境快照保存与恢复) |
| `memory` | `{enabled: false}` | 见[长期能力参考](memory-and-goals.md#1-memory-配置与-sdk) |
| `prompts` | `{root: ".iris/prompts"}` | 项目命名 `.j2` 模板目录；见 [Context 参考](context.md#6-项目命名模板prompts) |
| `maintenance` | `idle_seconds: 300`，`min_pending_runs: 10` | 共享后台学习准入门槛（空闲秒数 `>= 0`，Run 数 `> 0`） |
| `evolution` | `{enabled: false}` | 要求 `skills.enabled: true`；见[长期能力参考](memory-and-goals.md#2-维护协调器与-evolution-sdk) |
| `goal` | `{enabled: false}` | 要求 `context_policy.enabled: true`；见[长期能力参考](memory-and-goals.md#3-goal-sdk) |
| `todo` | `{enabled: false}` | 要求 `context_policy.enabled: true`；见[长期能力参考](memory-and-goals.md#4-todo-sdk-与文件格式) |
| `observability` | `{enabled: false}` | 见[媒体、流式与观测参考](media-and-streaming.md#4-观测配置与-sdkirisobservability) |
| `speech` | `{enabled: false}` | 见[媒体、流式与观测参考](media-and-streaming.md#2-图片与语音转录asr) |

## 3. 模型与协议（`model`）

| 字段 | 类型 / 默认值 | 说明 |
| --- | --- | --- |
| `provider` | 必填 `str` | 凭据与自定义网关查找用的逻辑服务名（内置 `openai` / `anthropic` / `deepseek`） |
| `name` | 必填 `str` | 模型名称 |
| `api_style` | `"responses"` | `"responses"` 或 `"chat_completions"`，构造时固定，不自动降级切换 |
| `base_url` | `null` | 覆盖 provider endpoint |
| `temperature` / `top_p` | `null` | 采样参数 |
| `max_tokens` | `null` | 单次模型输出 token 上限 |
| `timeout` | `null` | 单次模型请求超时（秒） |
| `tool_choice` | `null` | `"auto"` / `"none"` / `"required"` 或 `{name: 工具名}` |
| `response_format` | `null` | `"text"` / `"json_object"` 或 `{name, schema, strict?}` |
| `provider_options` | `{}` | 透传少量 provider 选项（如 `num_retries`），不可用于设置 `api_style` |
| `metadata` | `{}` | Iris 请求元数据 |

## 4. Workspace、权限与会话存储

| 字段 | 默认值 | 规则 |
| --- | --- | --- |
| `permissions.workspace` | `"."` | 文件操作与项目资源基准目录 |
| `permissions.writes` | `"confirm"` | `"confirm"` / `"allow"` / `"deny"`，普通文件与工作记忆写入策略 |
| `permissions.execute` | `"confirm"` | `"confirm"` / `"allow"` / `"deny"`，命令执行独立策略 |
| `session.backend` | `"none"` | `"none"` 使用进程内 `InMemoryLifecycleStore`；`"sqlite"` 使用 `SQLiteStore` |
| `session.path` | `null` | `sqlite` 模式下省略默认 `.iris/session.db`；显式注入 `store=` 优先 |

## 5. 进程配置（`iris.config`）

公开入口（从 `iris` 导入）：

- `init_config(*, env_file: str | None = None, **kwargs) -> Config`（单进程仅可调用一次）
- `get_config() -> Config`
- `reset() -> None`（仅用于测试或重新引导，非运行时热更新）

优先级：**显式参数 > 环境变量 > 显式 `env_file` > 默认值**。环境变量前缀 `IRIS_`，嵌套分隔符 `__`（大小写不敏感）。

| 字段 | 默认值 | 常用环境变量 |
| --- | --- | --- |
| `api_key` | `null` | `IRIS_API_KEY`（全局兜底凭据） |
| `provider_api_keys` | `{}` | `IRIS_PROVIDER_API_KEYS__<PROVIDER>`（如 `DEEPSEEK`、`OPENAI`、`TAVILY`、`TYPESAFE`） |
| `providers` | `{}` | `IRIS_PROVIDERS__<NAME>__BASE_URL` 等，注册自定义逻辑 provider（`litellm_provider`、`base_url`、`headers`） |
| `observability` | 默认导出配置 | `IRIS_OBSERVABILITY__TRACES_ENDPOINT`、`IRIS_OBSERVABILITY__SERVICE_NAME` 等 |

## 6. 冻结配置查询与来源采用事实

- `runner.describe_configuration() -> EffectiveConfiguration` 同步返回该实例构造期冻结的配置、workspace、`configuration_snapshot_id`、冻结的 `source_documents`（MCP 凭据已脱敏）、实际 `storage` 身份、工具目录与 Skill 目录，不重读磁盘。
- 每次 Activation 发布 `ConfigurationApplied` 事实（网络流事件 `configuration.applied` 仅投影 ID）；压缩、Memory、Evolution 与 `load_skill` 在实际消费来源时发布 `SourceAdopted` 事实。

## 7. 模板 Scaffold 与可选安装项

- **模板生成**：`iris.templates.scaffold_template(template_name, target_dir, *, overwrite=False) -> list[Path]`（内置模板：`file-agent`）。
- **依赖安装**：
  - `uv sync`：核心运行与开发依赖
  - `uv sync --extra sandbox`：Docker 命令环境（`aiodocker`）
  - `uv sync --extra observability`：OTel SDK 与 OTLP HTTP 导出
  - `uv sync --group eval`：仓库级 Inspect AI 评测接入

源码入口：[agents/config/base.py](../../src/iris/agents/config/base.py)、[config.py](../../src/iris/config.py)、[providers/factory.py](../../src/iris/providers/factory.py)、[templates/scaffold.py](../../src/iris/templates/scaffold.py)。
