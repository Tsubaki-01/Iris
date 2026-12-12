# 会话管理、人工交互与恢复

顺序多轮对话只需复使用同一 `session_id` 调用 `runner.start()`。当应用需要在执行期间接收新输入（steer / follow-up）、处理人工确认或提问（HITL）、从崩溃中恢复或创建历史分支时，结合 `SessionManager` 与 `SessionHistory` 使用。完整签名见[运行 SDK 参考](../reference/sdk.md)。

## 1. 运行中输入（Steer / Follow-up）与历史分支

`SessionManager` 绑定一个 `AgentRunner` 与单个 `session_id`，在进程内序列化并发输入：

| 场景 | 调用 | 行为 |
| --- | --- | --- |
| 空闲启动新一轮 | `await manager.submit(text)` | 创建新 Run |
| 聊天框自动适配 | `await manager.submit(text, mode="auto")` | 空闲创建 Run，忙碌时作为 steer |
| 修正当前任务 | `await manager.submit(text, mode="steer")` | 排队并在安全边界提交进**当前 Run**，沿用原预算 |
| 排入下一轮 | `await manager.submit(text, mode="follow_up", options=...)` | 当前 Run 到达 `terminal` 后自动创建新 Run |
| 中断当前任务 | `await manager.interrupt(reason="用户停止")` | 持久化取消请求；未投递 steer 失败，follow-up 保留 |

```python
"""最小会话管理与历史分支流程（可替换任意 provider）。"""

from iris.harness import AgentRunner, AgentRunRequest, SessionHistory, SessionManager

# 1. 创建单会话管理器并提交任务
manager = SessionManager(runner, "main")
first = await manager.submit("先分析报告")
steer = await manager.submit("重点看成本", mode="steer")
follow_up = await manager.submit("再写一份摘要", mode="follow_up")

# 2. 浏览终态截点并创建独立分支（不调用模型，不继承旧 Run 预算或等待状态）
history = SessionHistory(runner.store)
page = history.list_fork_points("main", limit=10)
branch = history.fork(first.run_id)
result = await runner.start(
    AgentRunRequest(input="换一个角度分析", session_id=branch.session_id)
)

# 3. 应用退出前先取消并收尾 Manager 任务，再关闭 Runner
await manager.close(cancel_run=True)
await runner.aclose()
```

- **持久会话**：在 `agent.yaml` 中配置 `session: { backend: sqlite, path: .iris/session.db }`（路径相对 YAML）。
- **只读控制快照**：Web/桌面 UI 在进程内刷新时，调用 `manager.snapshot()` 获取待投递队列与 `allowed_commands`；请以 `allowed_commands` 包含 `resume` 为准开放恢复按钮。
- **跨进程接管**：新进程的 `SessionManager` 不会自动接管数据库里的旧 Run，调用 `await manager.restore(run_id, expected_activation_id=...)` 显式接管。

## 2. 处理人工确认与提问（HITL）

当工具需要确认（如 `writes: confirm`、`execute: confirm`）或模型调用 `ask_question` 时，`start()` 返回 `phase == "waiting"` 的 `RunResult`，协程立即退出，宿主可在本进程或新进程中响应：

| `pending_interaction.request.prompt.kind` | 展示信息 | 提交的 typed response（`from iris.hitl import ...`） |
| --- | --- | --- |
| `permission` | `reason` 与 `request.tool_call`（名称、参数） | `PermissionInteractionResponse(decision="approve" \| "reject")` |
| `question` | `question` 与可选 `options` | `QuestionInteractionResponse(answer="...")` |

```python
from iris.hitl import PermissionInteractionResponse, QuestionInteractionResponse

saved = runner.get_result(run_id)
assert saved is not None and saved.pending_interaction is not None
interaction = saved.pending_interaction

if interaction.request.prompt.kind == "question":
    response = QuestionInteractionResponse(answer="业务读者")
else:
    response = PermissionInteractionResponse(decision="approve")

result = await runner.resume(
    saved.run.run_id,
    interaction_id=interaction.interaction_id,
    response=response,
)
```

使用 `SessionManager` 时，通过 `await manager.resume(...)` 等待完整结果，或 `await manager.admit_resume(...)` 在响应被接纳后立即返回 `ResumeReceipt`。仓库 [examples/lifecycle/](../../examples/lifecycle/) 提供完整的 `start / status / events / resume / cancel / recover` 演示脚本。

## 3. 故障恢复（`recover`）与取消（`cancel`）

| 当前状态 | 推荐操作 |
| --- | --- |
| `waiting`（等待人工回答） | `resume(run_id, interaction_id=..., response=...)` |
| `active`（原进程意外退出） | 先查 `run = runner.get_run(run_id)`，再显式 `await runner.recover(run_id, expected_activation_id=run.current_activation_id)` |
| 需要停止运行中任务 | `await runner.cancel(run_id, reason="...", settlement_timeout=10)` |
| `terminal` | 在同一 Session 发起新 `start()`，或 `SessionHistory.fork()` |

- 若崩溃发生在工具 `claimed` 之后、`committed` 之前，`recover()` 会 fail-closed 结算为 `stop_reason="outcome_unknown"` 而**不会**自动重放工具；结合 `runner.list_tool_calls(run_id)` 核对实际外部效果。
- `cancel()` 超时抛出 `IrisRunObservationTimeoutError` 只表示观察窗口到期，取消请求仍已落库。

## 4. 保存与还原完整环境恢复点（可选）

当跨进程恢复不仅需要 lifecycle 状态，还需保留同一时刻的 workspace 文件、Docker 容器内已装依赖及绑定的 Memory/Evolution 数据库时，在 root 配置中启用：

```yaml
environment_recovery:
  enabled: true
```

前提：使用本地 Docker 命令环境与专用 SQLiteStore，快照目录位于 workspace 之外。

```shell
# 1. 保存环境快照（要求 root 空闲、无活跃前台任务）
uv run --extra sandbox python -m examples.lifecycle.environment_recovery save \
  --workspace demo/workspace --database demo/state.sqlite \
  --snapshot-directory demo/snapshots --run-docker

# 2. 移空原 workspace 与数据库后，在新进程还原并继续原 HITL/Run
uv run --extra sandbox python -m examples.lifecycle.environment_recovery restore \
  --workspace demo/workspace --database demo/state.sqlite \
  --snapshot-directory demo/snapshots --run-docker
```

Python SDK 对应入口为 `await runner.save_environment_snapshot(directory)` 与 `await AgentRunner.from_environment_snapshot(config, directory)`，还原后沿用标准 `resume()` / `recover()`。

## 下一步

- 深入理解状态机与恢复边界：[运行生命周期与恢复架构](../architecture/lifecycle-and-recovery.md)
- 查阅完整模型字段、分页查询与轨迹导出：[运行 SDK 参考](../reference/sdk.md)
