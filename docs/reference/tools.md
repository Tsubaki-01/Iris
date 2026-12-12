# 工具与扩展参考

本页维护工具注册、权限、Artifact、内置工具、延迟发现、MCP、命令环境、Skill、子 Agent、Hook/Middleware 与 Decision 的精确契约。实践示例见[工具、MCP 与命令指南](../guides/tools-and-mcp.md)与[扩展点指南](../guides/extensions.md)。

## 1. 工具定义、注册与执行

从 `iris.tools` 导入 `tool`、`CallableTool`、`BaseTool`、`ToolDefinition`、`ToolRegistry`、`ToolExecutor`、`ToolExecutionContext`、`ToolResult`、`ToolArtifact`、`ToolErrorInfo`、`DefaultPermissionPolicy`、`WorkspacePolicy`、`CircuitBreaker`。

### `@tool` / `CallableTool` / `ToolRegistry.register_function`

| 参数 | 默认值与规则 |
| --- | --- |
| `name` / `description` | 未指定时依次取装饰器值、函数名 / docstring |
| `input_model` | 仅 `CallableTool` / `register_function` 接受；默认按函数类型注解自动生成 |
| `preset_kwargs` | 宿主绑定参数，从模型 schema 隐藏且不可被模型覆盖 |
| `capabilities` | `set[ToolCapability]`（`read/write/execute/network/mcp/agent`） |
| `group` / `deferred` | `"core"` / `False` |
| `examples` / `tags` / `version` | 检索与展示元数据 |
| `deprecated` / `deprecation_message` | 仅附加弃用说明，不提供兼容别名 |
| `execution_mode` | `CallableExecutionMode.INLINE`（默认）或 `THREAD`（仅限同步函数） |
| `concurrency_safe` | `None`（默认允许只读并发） |

### `ToolDefinition` 与 `ToolResult`

- **`ToolDefinition`**：`name`（`^[A-Za-z_][A-Za-z0-9_]{0,63}$`）、非空 `description`、`input_schema`（根类型为 `object`）、`capabilities`、`group`、`aliases`、`deferred`、`max_result_chars=50000`、`preview_chars=8000`、`preview_mode="head" | "head_tail"`、`context_retention="keep" | "observation"`、`metadata`。
- **`ToolResult`**：`tool_use_id`、`tool_name`、`content: list[DataBlock]`、`is_error`、`error: ToolErrorInfo | None`、`data: dict`、`artifact: ToolArtifact | None`、`stats`、`metadata`、`hook_feedback`。`model_blocks` / `model_content` 生成模型可见投影。
- **权限策略**：`DefaultPermissionPolicy(*, write_mode="confirm", execute_mode="confirm")` 评估 `PermissionDecision(effect="allow" | "deny" | "require_human", reason=...)`；文件路径限制由 `WorkspacePolicy.resolve_path(path, *, workspace_root)` 在文件服务边界执行。
- **Artifact 存储**：`ToolArtifactStore(root, preview_chars=8000, *, preview_mode="head")` 提供 `persist_file()`、`persist_json()`、`persist_if_large()`，默认保存至 `<workspace>/.iris/tool-results/{session}/`。
- **熔断器**：可选注入 `CircuitBreaker(failure_threshold=3, cooldown_seconds=30.0)`，仅统计真实工具 body 连续失败。

## 2. 内置工具目录

| YAML `tools.builtin` 键 | 模型工具名 | 参数与行为 |
| --- | --- | --- |
| `file.read` | `read_file` | `file_path`；文本支持 `offset`/`column`/`limit`（0–1000）与 `with_line_numbers`；静态 PNG/JPEG/WebP 走图片读取 |
| `file.list` | `list_files` | `path="."`、`pattern=None`（glob）、`max_results=200`（0–1000） |
| `file.grep` | `grep_search` | `pattern`（Python 正则）、`path="."`、`max_results=200`（0–1000） |
| `file.write` | `write_file` | `file_path`、`content`；原子写入并保留已有文件权限位；已有文件需先读后改 |
| `file.edit` | `edit_file` | `file_path`、非空 `old_string`、`new_string`；唯一替换，先读后改 |
| `file.publish` | `publish_artifact` | `file_path`；复制不可变发布副本到 artifact 目录 |
| `exec.command` | `exec_command` | 非空 `command`、`cwd="."`、`timeout_seconds=None` |
| `exec.python` | `run_python` | 非空完整 `code`、`cwd="."`、`timeout_seconds=None` |
| `human.ask` | `ask_question` | 非空 `question`、`options=[]`（经 HITL 返回回答） |
| `web.search` | `web_search` | 由 `tools.web_provider` 选择 Tavily（`query/max_results/time_range/include_domains/exclude_domains`）或 DeepSeek（`query` <=128 字、`max_results` 1–50） |
| `web.fetch` | `web_fetch` | Tavily（`urls` 1–20、`query` 可选摘录）或 DeepSeek（单个 `url` <=8192 字，返回 Markdown） |

> 由能力开关**自动装配**（勿写入 `tools.builtin`）：`load_skill`、`subagent`、`tool_search`、`context_read`、`context_search`、`update_working_memory`、`get_goal`、`report_goal`、`memory_search`、`memory_fetch`。

## 3. 延迟工具发现（`tool_search`）

启用 `context_policy.enabled: true` 与 `context_policy.deferred_tools: true` 时自动注册 `tool_search` 并将 MCP 工具标记为 deferred：

- 输入：`ToolSearchInput(queries: list[str], include_groups: list[str] | None = None)`，每条意图至多匹配 1 个允许范围内的 deferred 工具（不包含 eager 工具、Skill 或子 Agent）。
- 结果：`data.selections` 按输入保序，`data.tools` 去重摘要；executor 认证真实发现列表交 runtime 按预算披露完整 schema。

## 4. MCP

`mcp.path`（相对 `agent.yaml`）指向包含 `mcpServers` / `servers` / `mcp_servers` 之一的 JSON / JSONC / TOML 文件；`mcp.overrides` 可按原 server 名覆盖 `required`、`trust_annotations`、`startup_timeout_sec`、`tool_timeout_sec`。

| Server 字段 | 默认值与规则 |
| --- | --- |
| `type` | 有 `command` 默认 `stdio`，否则 `streamable-http`（支持 `stdio / streamable-http / sse`） |
| `command` / `args` / `cwd` | STDIO 必填 `command`；`cwd` 省略用 workspace，相对路径基于 MCP 文件目录 |
| `env` / `env_vars` / `envFile` | STDIO 环境变量覆盖顺序 `env_vars -> envFile -> env`；支持 `${VAR}` / `${env:VAR}` / `${VAR:-default}` |
| `url` / `headers` / `env_http_headers` / `bearer_token_env_var` | HTTP/SSE 连接与鉴权头（header 名归一小写） |
| `enabled` / `disabled` / `required` | 默认启用且 `required: true` |
| `startup_timeout_sec` / `tool_timeout_sec` | 均默认 `30`（正有限数） |
| `enabled_tools` / `disabled_tools` | 按原始 wire name 过滤，`disabled_tools` 优先 |

`trust_annotations` 默认 `false`；工具规范名为 `mcp__<server>__<tool>`（冲突/超长附加稳定后缀）。低层入口：`iris.mcp.load_mcp_config()` 与 `MCPManager`。

## 5. 命令环境（`command`）

`CommandConfig`（`iris.command`）：`mode="native" | "docker"`、`timeout_seconds=120`、`docker=None`。Native 不可声明 `docker`；child 借用 root 命令服务且不可声明 `command`。

| `command.docker` 字段 | 默认值 |
| --- | --- |
| `image` | `"iris-command:local"`（须本地已存在，不自动 pull/build） |
| `endpoint` | `None`（显式仅支持本地 unix socket / Windows npipe） |
| `network` | `"none"`（可选 `"bridge"`） |
| `cpus` / `memory_mb` / `pids_limit` | `2.0` / `1024` / `128` |
| `environment` | `{}` |

命令错误码：`COMMAND_FAILED`、`COMMAND_TIMEOUT`、`COMMAND_CANCELLED`、`COMMAND_ENVIRONMENT_INTERRUPTED`、`COMMAND_UNAVAILABLE`。后端协议：`CommandService`（`prepare`、`execute`、`stop -> StopOperation(wait_stopped / wait_drained)`、`aclose`）。

## 6. Skill 与子 Agent

- **Skill（`iris.skill`）**：`skills: { enabled: false, root: ".agents/skills", require: [] }`。扫描 `root` 直接子目录的小写 kebab-case 目录及 `SKILL.md`（description <= 1024 字符）。公开类型：`discover_skills`、`SkillDiscoveryOptions`、`SkillRegistry`、`SkillCatalog`、`LoadSkillTool`。
- **Subagent**：`tools.subagent` 指向 catalog YAML（必填 `default` 与 `agents.<selector>.{path, description}`）。父工具 `subagent(prompt, agent=None)` 仅传最终文本回父模型；父子共享 Store 与 root 命令环境，workspace 与权限收窄，无递归委派。

## 7. Hook 与 Middleware

- **Hook（`iris.hooks`）**：支持 `run.started`、`run.finished`、`tool.before`、`tool.after`。handler 签名 `async (event: HookEvent) -> HookResult`。`tool.before` 可返回 `ToolBeforeResult(deny_reason)`，`tool.after` 可返回 `ToolAfterResult(feedback)`。命令 Hook 经 stdin 接收事件 JSON、stdout 输出单 JSON 对象。
- **ToolMiddleware（`iris.tools`）**：实现 `async wrap_tool_call(call: ToolCall, call_next: ToolNext) -> ToolResult`，至多调用一次 `call_next()`。
- **执行链**：参数与权限检查 → `tool.before` → Middleware / body →（仅真实 body 后）`tool.after` → Artifact。

## 8. Decision（`iris.decision`）

`decision.path` 指向独立 YAML：`provider="typesafe"`、`model="jev-1.13.0"`、`timeout_seconds=5.0`、`tools.discovery=False`、`memory.recall=False`。默认凭据 `IRIS_PROVIDER_API_KEYS__TYPESAFE`。

公开类型：`DecisionRequest`、`ChoiceQuestion`（Jev 上限 255 项，工具发现含 `none` 故最多 254 候选）、`BooleanQuestion`、`ScoreQuestion`（2–10 等级）、`DecisionResponse`、`DecisionUsage`、`JevClient`。

源码入口：[tools/base.py](../../src/iris/tools/base.py)、[tools/permissions.py](../../src/iris/tools/permissions.py)、[mcp/models.py](../../src/iris/mcp/models.py)、[command/models.py](../../src/iris/command/models.py)、[hooks/models.py](../../src/iris/hooks/models.py)、[decision/models.py](../../src/iris/decision/models.py)。
