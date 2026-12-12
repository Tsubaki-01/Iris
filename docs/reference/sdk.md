# 运行、会话与持久化 SDK 参考

本页提供 `AgentRunner`、`SessionManager`、`SessionHistory`、`HumanInteraction`、`LifecycleStore`、轨迹导出与环境恢复点的精确接口契约。上手步骤见[接入 Python 应用](../getting-started/python-sdk.md)与[会话、HITL 与恢复指南](../guides/sessions-and-hitl.md)。

## 1. `AgentRunner` 构造与资源生命周期

从 `iris.harness` 导入 `AgentRunner`、`SessionManager`、`SessionHistory`；从 `iris.lifecycle` 导入请求、选项与状态快照模型；从 `iris.hitl` 导入交互模型；从 `iris.store` 导入 `InMemoryLifecycleStore` / `SQLiteStore`。

```python
AgentRunner.from_config_path(path: str | Path, *, ...) -> AgentRunner
AgentRunner.from_config(config: AgentConfig, *, config_path: Path | None = None, ...) -> AgentRunner
```

| 共享关键字参数 | 类型 / 默认值 | 说明 |
| --- | --- | --- |
| `provider` | `CompletionProvider \| None = None` | 注入自定义 provider（否则按模型配置构造） |
| `permission_policy` | `PermissionPolicy \| None = None` | 注入自定义权限策略 |
| `child_provider_factory` | `ChildProviderFactory \| None = None` | 自定义子 Agent provider 构造 |
| `memory_service` | `MemoryService \| None = None` | 注入共享记忆服务（按 `memory.enabled` 挂载） |
| `prompt_source` | `PromptSource \| None = None` | 注入已初始化的项目模板来源 |
| `observability` | `Observability \| None = None` | 注入 OTel 观测服务 |
| `decision_client` | `DecisionEvaluator \| None = None` | 注入可选 Decision 评估器 |
| `context_source` | `ContextSource \| None = None` | 注入每步动态上下文来源 |
| `hooks` / `tool_middlewares` | `Sequence[...] = ()` | 程序级扩展，排在 YAML 项之后 |
| `store` | `LifecycleStore \| None = None` | 显式注入优先；否则按 `session.backend` 选择内存或 SQLite |
| `observers` | `Sequence[RunEventObserver] = ()` | 已提交运行事件观察者 |
| `observer_event_timeout_s` | `float = 30.0` | 单 observer 单事件超时（有限正数） |
| `clock` | `Clock \| None = None` | 自定义 UTC 时钟（`now() -> datetime`） |
| `api_key` | `str \| None = None` | 显式 provider 凭据 |
| `live_publisher` | `LivePublisher \| None = None` | 同进程实时事实发布目标（如 `LiveStreamBroker`） |

资源管理方法：

- `await runner.aprepare() -> None`：预准备 MCP/命令等资源（`start()` 也会自动确保准备；失败即清理，之后需新建 Runner）。
- `await runner.aclose() -> None`：关闭 Runner 自有运行环境（仍有 active Activation 时抛 `IrisRunStateError`）。
- `runner.bind_maintenance(coordinator, *, memory=None, evolution=None) -> None`：首次运行前借用宿主维护协调器。

## 2. 请求、选项与核心运行方法

### `AgentRunRequest` 与 `AgentRunOptions`

| 类型 / 字段 | 默认值与约束 |
| --- | --- |
| `AgentRunRequest.input` | 必填 `str \| list[DataBlock]`（文本去空白非空，块列表至少含非空文本或图片） |
| `AgentRunRequest.session_id` / `run_id` / `metadata` | `"default"` / `None`（自动生成 `run_...`） / `{}`（严格 JSON-safe） |
| `RunLimits.max_model_steps` | `20`（正整数；跨 `resume`/`recover` 累计不重置） |
| `RunLimits.deadline_at` / `interaction_timeout_seconds` | `None`（带时区绝对时间，归一 UTC） / `None`（正数秒） |
| `RuntimeExecutionOptions.include_tools` | `True` |
| `RuntimeExecutionOptions.request_options` / `tool_timeout_seconds` | `{}` / `None`（正数秒） |
| `RuntimeExecutionOptions.tool_error_policy` | `ToolErrorPolicy.RETURN_TO_MODEL`（可选 `STOP`） |

### 生命周期驱动与查询

| 方法 | 语义 |
| --- | --- |
| `await runner.start(request, *, options=None) -> RunResult` | 创建新 Run，推进至 `waiting` 或 `terminal` |
| `await runner.resume(run_id, *, interaction_id, response) -> RunResult` | 提交 `waiting` Run 的 typed response 并开启新 Activation |
| `runner.request_cancel(run_id, *, reason=None) -> RunSnapshot` | 同步持久化首次取消请求（不改写首次原因） |
| `await runner.cancel(run_id, *, reason=None, settlement_timeout=None) -> RunResult` | 请求取消并等待 durable `terminal`；超时抛 `IrisRunObservationTimeoutError` |
| `await runner.recover(run_id, *, expected_activation_id=None) -> RunResult` | 显式接管/结算遗留 `active` Run（须传精确 Activation ID） |
| `runner.get_run(run_id)` / `get_run_control(run_id)` / `get_result(run_id)` | 读取 Run 快照 / 轻量控制快照 / 等待或终态结果 |
| `runner.get_session(session_id)` / `get_session_lane(session_id)` | 读取会话快照 / 当前占用会话的非终态 Run |
| `runner.list_sessions(after=None, limit=50)` / `list_runs(session_id, ...)` / `list_child_runs(parent_run_id, ...)` | 键集分页导航（`limit` 由 Store 唯一校验） |
| `runner.read_session_messages(session_id, start=0, limit=50)` / `list_tool_calls(run_id)` / `list_events(run_id, after_sequence=0, *, limit=None)` | 读取消息页、工具调用记录、持久运行事件 |
| `runner.get_run_lineage(run_id)` / `describe_configuration()` / `await get_todo(session_id)` | 读取父子谱系 / 冻结配置快照 / 会话 Todo |

### 状态枚举与结果结构

- **`RunPhase`**：`active`、`waiting`、`terminal`。
- **`RunStopReason`**（仅 `terminal`）：`completed`、`failed`、`cancelled`、`deadline_exceeded`、`interaction_expired`、`budget_exhausted`、`outcome_unknown`。
- **`RunResult`**：`run: RunSnapshot`、`assistant_message: Msg | None`、`pending_interaction: HumanInteraction | None`、`error: RunErrorInfo | None`。
- **`RunUsage`**：`model_steps_reserved`、`model_steps_committed`、`tool_calls_committed`、`input_tokens`、`output_tokens`、`total_tokens`、`compaction: TokenUsage`。
- **`RunErrorInfo`**：`code`、`message`、`source`（`config/context/provider/tool/memory/session/runtime/lifecycle/persistence`）、`details`。

## 3. 人工交互类型（`iris.hitl`）

| 类型 | 字段 |
| --- | --- |
| `PermissionPrompt` / `PermissionInteractionResponse` | `kind="permission"`、`reason` / `decision: Literal["approve", "reject"]` |
| `QuestionPrompt` / `QuestionInteractionResponse` | `kind="question"`、`question`、`options` / `answer: str`（非空） |
| `HumanInteraction` | `interaction_id`、`session_id`、`run_id`、`step_index`、`tool_call_id`、`status`（`pending/resolved/closed`）、`request`、`response`、`version`、时间戳 |

响应须匹配精确 `run_id`、`interaction_id` 与 `kind`；相同已保存回答重试具备幂等性，不同回答抛出 `HITLConflictError`。

## 4. `SessionManager`（单会话进程内准入）

```python
SessionManager(
    runner: AgentRunner,
    session_id: str,
    *,
    max_pending_steer: int = 64,
    max_pending_follow_up: int = 64,
    max_buffered_submission_events: int = 256,
    max_tracked_durable_runs: int = 64,
    submission_publisher: LivePublisher | None = None,
    observation_mode: Literal["mixed", "broker_only"] = "mixed",
)
```

| 方法 / 属性 | 语义 |
| --- | --- |
| `await submit(input, *, mode=None, options=None) -> SubmitReceipt` | `mode` 可为 `None`（需空闲）、`"steer"`、`"follow_up"` 或 `"auto"` |
| `await resume(*, interaction_id, response) -> RunResult` / `await admit_resume(...) -> ResumeReceipt` | 继续当前 waiting Run（等待终态或仅等待接纳） |
| `await interrupt(*, reason=None) -> RunSnapshot \| None` | 取消当前 Run，使未投递 steer 失败，保留 follow-up |
| `await restore(run_id, expected_activation_id=None) -> RestoreReceipt` | 显式接管当前会话已有 Run（`already_managed/attached_waiting/recovery_started/settled`） |
| `snapshot() -> SessionControlSnapshot` | 无锁同步返回不可变控制投影（含 `driver_state`、`pending`、`allowed_commands`） |
| `events() -> AsyncIterator[SessionEvent]` | `mixed` 模式单一消费者（`RunEvent \| SubmissionEvent \| GoalChanged`）；`broker_only` 模式禁用 |
| `await close(*, cancel_run=False, reason=None) -> None` | 默认 detach；`cancel_run=True` 停止准入并取消等待托管任务收尾 |

## 5. `SessionHistory`（终态截点与分支）

`SessionHistory(store: LifecycleStore)` 仅支持**终态顶层 Run**：

- `list_fork_points(session_id, *, after=None, limit=50) -> ForkPointPage`
- `get_at_run(source_run_id) -> RunHistorySnapshot`
- `fork(source_run_id) -> SessionSnapshot`：原子创建独立 `session_...` 并复制截点消息与摘要，不复制旧 Run 预算、Checkpoint、Interaction 或 `context_window`。

## 6. 环境快照保存与恢复

启用 `environment_recovery.enabled: true`（仅 root，要求本地 Docker 与专用 SQLiteStore，快照目录位于 workspace 之外）：

- `await runner.save_environment_snapshot(directory: Path) -> EnvironmentSnapshotManifest`：要求 root 空闲无活跃前台任务，原子发布 workspace、Docker 镜像、lifecycle DB 与绑定的 Memory/Evolution DB。
- `await AgentRunner.from_environment_snapshot(config, directory, *, ...) -> AgentRunner`：要求目标路径已腾空，离线还原环境并重建惰性命令服务，随后沿用常规 `resume()` / `recover()`。

## 7. 轨迹导出与离线归档

- `iris.harness.collect_trajectory(runner, session_id)`：收集根会话及全部子 Run 的消息、结果、工具调用、事件、用量与配置快照（`schema_version=1`）。
- `iris.harness.write_trajectory(document, output_dir)`：复制被引用的图片与 artifact 到 `assets/` 并写出 `trace.json`，`export.status` 标示 `complete` / `partial` / `failed`。

## 8. 扩展实现者协议（`LifecycleStore` 与 `AgentRuntime`）

- **`LifecycleStore`**（[lifecycle/store.py](../../src/iris/lifecycle/store.py)）：同步持久化协议，覆盖 Run/Session/Activation/Checkpoint/ToolCall/Interaction/Event/Subagent/Fork 与 CAS 写命令；内置 `InMemoryLifecycleStore` 与 `SQLiteStore`（当前 schema 12，拒绝旧 schema 不自动迁移），复用共享契约测试 [test_lifecycle_store_contract.py](../../tests/store/test_lifecycle_store_contract.py)。启用 Goal 时须同时满足 `GoalStore`。
- **`AgentRuntime`**（[runtime/runtime.py](../../src/iris/runtime/runtime.py)）：低层单次 Activation 执行引擎，通过 `RuntimeCommitPort` 提交精确事实，由 `RuntimeFactory` 独立装配。

## 9. 关键领域异常

| 异常 | 触发语义 |
| --- | --- |
| `IrisRunNotFoundError` | 查询或操作的 Run/关联记录不存在 |
| `IrisRunStateError` | 当前状态不允许该操作（如对 active 调 `resume`、未停完即 `aclose`） |
| `IrisRunConflictError` | 会话被占用、CAS revision 或 Activation fence 冲突 |
| `IrisRunRecoveryError` | Checkpoint 或环境快照缺失、损坏或不符合当前契约 |
| `IrisRunPersistenceError` / `IrisLifecycleSchemaError` | 存储 I/O 失败 / SQLite schema 不匹配 |
| `IrisRunObservationTimeoutError` | `cancel()` 等待终态超时 |
| `HITLResponseMismatchError` / `HITLConflictError` | 交互响应类型/身份不匹配或试图覆盖已有回答 |
| `IrisCommandCleanupError` | 命令环境停止或收尾失败 |

源码入口：[harness/runner.py](../../src/iris/harness/runner.py)、[harness/session_manager.py](../../src/iris/harness/session_manager.py)、[lifecycle/models.py](../../src/iris/lifecycle/models.py)、[lifecycle/store.py](../../src/iris/lifecycle/store.py)。
