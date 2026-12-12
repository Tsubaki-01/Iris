# 常见问题排查（Troubleshooting）

本指南按现象分类排查 Iris 在配置、运行、工具、恢复与可选能力中的常见问题。需要精确字段定义时，查阅[配置参考](../reference/configuration.md)与[运行 SDK 参考](../reference/sdk.md)。

## 1. 启动与配置问题

| 现象 | 常见原因 | 排查与解决 |
| --- | --- | --- |
| 提示缺少 provider API key | 环境变量未在当前终端生效，或未显式传入 `--env-file` | 检查 `IRIS_PROVIDER_API_KEYS__<PROVIDER>`（或全局 `IRIS_API_KEY`）；Iris 默认**不会**自动加载 `.env`，需显式传 `--env-file .env.local` 或 `init_config(env_file=...)` |
| 模型服务拒绝请求或报协议错误 | 服务商不支持所选 `model.api_style` 或模型名 | Iris 默认使用 `responses`，且**不会**在失败后静默切换协议；如服务仅支持 Chat Completions，显式设置 `model.api_style: chat_completions` 后重建 Runner |
| `system` 与 `context` 校验报错 | 同时声明了 `system` 和 `context`，或两者皆空 | 顶层必须恰好二选一 |
| 相对路径指向意外位置 | 混淆了配置文件基准与 workspace 基准 | `permissions.workspace`、`session.path`、`context.path`、`mcp.path`、`decision.path`、`tools.subagent` 相对 `agent.yaml` 目录；`skills.root`、`prompts.root`、`memory.*` 及文件工具路径相对有效 workspace |
| `init_config()` 报错 | 同一进程中重复调用 `init_config()` | 每个进程仅初始化一次；测试中重新引导前调用 `iris.reset()` |

## 2. 运行、人工交互与恢复问题

| 现象 | 常见原因 | 排查与解决 |
| --- | --- | --- |
| `start()` 报会话冲突（`IrisRunConflictError`） | 该 `session_id` 已有非终态 Run（`active` 或 `waiting`） | 用 `runner.get_session_lane(session_id)` 检查占用者：`waiting` 走 `resume()`，遗留 `active` 走 `recover()`，或先 `cancel()` |
| `resume()` 报类型或身份不匹配 | Interaction ID 过期、属于另一 Run，或 response `kind` 不符 | 从最新的 `RunResult.pending_interaction` 获取当前 `interaction_id`，权限请求传 `PermissionInteractionResponse`，提问传 `QuestionInteractionResponse` |
| Web UI 点击恢复按钮失败 | Durable `WAITING` 已提交，但旧 task 仍在收尾 | 以 `manager.snapshot().allowed_commands` 是否包含 `resume` 为准，避免仅凭持久化状态开放按钮 |
| 恢复后返回 `stop_reason="outcome_unknown"` | 崩溃或中断发生时存在已 `claimed` 但未 `committed` 的工具调用 | Iris 采用 fail-closed 策略，不自动重放结果未知的副作用；结合 `runner.list_tool_calls(run_id)` 与实际外部状态确认后再发起新 Run |
| `cancel()` 抛出 `IrisRunObservationTimeoutError` | 在 `settlement_timeout` 内未观察到终态 | 取消请求已持久化，但工具清理/排空尚未完成；继续轮询 `get_result(run_id)`，不要误判为“取消失败”或“已完成” |
| 退出时 `runner.aclose()` 报 `IrisRunStateError` | 仍有活跃 Activation 未结束 | 使用 `SessionManager` 时先 `await manager.close(cancel_run=True)`；直接使用 Runner 时先等待原 `start/resume/recover` 任务退出 |
| 流式界面已显示文字但最终状态为失败 | 上游流在完整响应提交前中断 | 部分流式增量不等于已提交结果；始终以 `RunResult` 与 `LifecycleStore` 为权威状态 |

## 3. 工具、MCP 与命令环境

| 现象 | 常见原因 | 排查与解决 |
| --- | --- | --- |
| `edit_file` / `write_file` 拒绝覆盖 | 文件在读取后被外部修改，或尚未读取过已有文件 | 先调用 `read_file` 建立最新观测，再执行编辑 |
| 文件工具报越界错误 | 目标路径或符号链接指向 `permissions.workspace` 之外 | 将目标文件移入 workspace 或调整 `permissions.workspace` |
| Native 模式下命令工具装配失败 | `permissions.writes` / workspace 只读配置与命令执行冲突 | 检查 `command` 配置与 `permissions.execute`；普通命令工具默认需人工确认（`execute: confirm`） |
| Docker 命令环境准备失败 | 未安装 `sandbox` extra、Docker 引擎未启动，或本地缺少目标镜像 | 运行 `uv sync --extra sandbox` 并预构建镜像（如 `docker build --load -t iris-command:local .`）；Iris 不会自动 pull/build，也不会静默回退 Native |
| MCP 工具总是请求人工确认 | 默认 `trust_annotations: false` | 如确认信任某只读服务，在 `mcp.overrides.<server>.trust_annotations` 中显式设为 `true` |
| Hook `tools` 过滤未命中 | 填写了 YAML builtin 键（如 `file.write`）而非模型工具名 | Hook 过滤匹配模型实际调用名（如 `write_file`） |

## 4. 上下文、记忆、Evolution 与观测

| 现象 | 常见原因 | 排查与解决 |
| --- | --- | --- |
| 长对话报上下文预算不足（`IrisContextError`） | `compaction.input_budget_tokens` 设置过小或必选内容超预算 | 按所用模型实际窗口调整 `input_budget_tokens`（已扣除输出预留），或将非必要 `ContextContribution` 标为 `required=False` |
| 自动记忆 / Evolution 长期未触发 | 未同时满足空闲时间（默认 300s）与合格新 Run 数（默认 10）或未绑定协调器 | SDK 需在运行前调用 `runner.bind_maintenance(...)`；检查 `coordinator.snapshot()` 的 `pending_new_runs / min_pending_runs`，可调低 `maintenance.min_pending_runs: 1` 或手动调用 `request_memory_cycle()` / `request_project_experience()` |
| 已写入新记忆，但当前会话概览未变 | 概览仅在新会话首次输入和成功压缩时采用 | `memory_search` / `memory_fetch` 实时读取数据库最新活跃条目；需新概览时开启新会话或执行压缩 |
| OTel 看板无 trace 记录 | 未安装 `observability` extra、未开启 `observability.enabled` 或缺少导出 endpoint | 执行 `uv sync --extra observability`，确认 `IRIS_OBSERVABILITY__TRACES_ENDPOINT` 可达，且宿主正常调用了 `aclose()` 排空导出缓冲 |
| SQLite 打开失败（`IrisLifecycleSchemaError` / `IrisMemoryError`） | 数据库 schema 版本与当前代码不匹配 | Iris 不自动迁移旧开发 schema；使用新库路径或按需重建本地数据库 |

## 下一步

- 核对精确配置与默认值：[配置参考](../reference/configuration.md)
- 深入运行与恢复契约：[运行与恢复架构](../architecture/lifecycle-and-recovery.md)
- 发现可复现缺陷：通过仓库 [Bug Report](../../.github/ISSUE_TEMPLATE/bug_report.yml) 提交最小复现示例
