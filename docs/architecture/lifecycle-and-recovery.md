# 运行生命周期、人工交互与恢复

仅保存聊天消息只能回答“说过什么”，无法回答“哪个工具已开始执行”“还剩几步预算”“当前在等待谁的确认”。Iris 用独立的生命周期模型把执行控制、人工等待、运行中输入与故障恢复统一到一套权威状态上。

操作步骤见[会话、HITL 与恢复指南](../guides/sessions-and-hitl.md)，精确契约见[运行 SDK 参考](../reference/sdk.md)。

## 1. 核心状态模型

| 概念 | 表达的事实 | 生命周期 |
| --- | --- | --- |
| **Session** | 连续讨论共享的已提交消息、摘要与上下文窗口 | 跨多轮长期存在 |
| **Run** | 一次用户或目标触发的完整任务，固定预算与选项 | `active` / `waiting` → `terminal` |
| **Activation** | 某个执行者从当前检查点推进 Run 的一段过程 | 单次 `start` / `resume` / `recover` 对应一段 |
| **Checkpoint** | 已提交事实对应的下一执行游标（步数、工具批次、会话版本） | 随每次关键提交原子推进 |

同一 Session 在任意时刻最多只能有一个非终态 Run（`active` 或 `waiting`）。等待人工回答的 Run 仍占用会话位置；`resume()` 创建新的 Activation 继续原 Run，不重置步数预算。

## 2. 人工回答与运行中输入

```mermaid
sequenceDiagram
    participant User as 用户 / 宿主
    participant Manager as SessionManager
    participant Runner as AgentRunner
    participant Store as LifecycleStore
    User->>Manager: submit("分析销售数据")
    Manager->>Runner: start()
    Runner->>Store: 提交输入、模型步与工具准备事实
    User->>Manager: submit("重点看成本", mode="steer")
    Manager-->>User: SubmitReceipt(pending)
    Runner->>Store: 在安全执行边界提交 steer
    Manager-->>User: SubmissionEvent(delivered)
    Runner->>Store: 写入需确认 -> 保存 Interaction 与 WAITING 检查点
    Runner-->>Manager: RunResult(phase=waiting)
    User->>Manager: resume(interaction_id, approve)
    Manager->>Runner: resume()
    Runner->>Store: 保存回答 -> 新 Activation -> 工具提交与终态
```

不同用户意图有明确隔离：

- **普通输入**：空闲 Session 上创建新 Run。
- **Steer**：排队并在当前模型响应或工具批次完整提交后的边界进入**当前 Run**，沿用原预算，不打断正在执行的工具体。
- **Follow-up**：独立队列，等待当前 Run 到达真正的 `terminal` 状态后创建下一 Run（`waiting` 或取消中不触发）。
- **HITL Response**：通过精确 `interaction_id` 与 typed response（`PermissionInteractionResponse` 或 `QuestionInteractionResponse`）解决当前等待事项，不与普通聊天消息混用。
- **Interrupt / Cancel**：持久化首次取消请求；`interrupt()` 使待投递 steer 失败，但保留 follow-up。

`SessionManager` 仅负责**当前进程内**的单会话输入序列化与队列；队列与 `SubmissionEvent` 不持久化。进程重启后通过 `manager.restore()` 显式接管旧 Run。

## 3. 工具三态与 Fail-Closed 恢复

工具调用在权威存储中经历明确阶段：

1. **`prepared`**：模型提出调用，随模型步原子落库。
2. **`claimed`**：调用真实工具体**之前**登记。
3. **`committed`**：收到确定结果后落库。

当进程崩溃或中断留下未结算的 `claimed` 工具时，无法仅凭历史判断外部写文件或命令是否已生效。因此显式 `recover(run_id, expected_activation_id=...)` 采用 **fail-closed** 策略（详见 [ADR-0002](adr/0002-fail-closed-tool-claim-recovery.md)）：

| 已提交事实 | `recover()` 行为 |
| --- | --- |
| 可继续检查点且无未结算 `claimed` 工具 | 核对 `expected_activation_id` 围栏后创建恢复 Activation 继续 |
| 完整回答已提交，仅差最终结算 | 直接完成终态，不再调用模型 |
| 存在未结算 `claimed` 工具 | 结算为 `stop_reason="outcome_unknown"`，绝不自动重放工具 |
| Run 已终态 | 直接返回已有 `RunResult` |
| 普通 `waiting` | 应通过 `resume()` 提交 typed response |

恢复前如果模型请求已发出但完整响应未提交，检查点仍在模型步之前；恢复会复用已预留的逻辑步数，避免重复扣除预算。

## 4. 取消、结算与流式一致性

- **`request_cancel()`** 只写入持久化取消事实并通知本进程 Activation，不代表工具已完成停止。
- **`cancel(settlement_timeout=...)`** 在此基础上等待 Store 出现终态；超时抛出 `IrisRunObservationTimeoutError` 仅表示观察期限到期，不改写运行事实。
- **流式展示与持久权威分离**：模型增量（`LiveStreamBroker` / `StreamingGateway`）可按通道合并或在压力下丢弃普通 partial，客户端必须使用 payload 中的 `snapshot` 刷新当前显示；最终状态与完整正文始终以 `LifecycleStore` / `RunResult` 为准。断线关闭订阅，不会自动取消 Run。

## 5. 历史分支与环境恢复点

- **历史分支（`SessionHistory.fork()`）**：从任意**终态顶层 Run** 的已提交消息截点创建独立 Session，复制截至该点的消息与当时摘要，不继承旧 Run 预算、Checkpoint、Interaction 或固定上下文窗口。适合“从某一步分叉重探”。
- **环境恢复点（`environment_recovery`）**：默认关闭的显式 root 级快照。在 root 空闲后先停写并排空后台维护，冻结 Docker 容器并原子发布 workspace、容器镜像、lifecycle DB 以及绑定的 Memory/Evolution DB。`AgentRunner.from_environment_snapshot()` 在离线环境还原原路径与独立工作库，随后沿用标准 `resume()` / `recover()` 继续任务。

## 源码入口

- 运行编排：[runner.py](../../src/iris/harness/runner.py)、[session_manager.py](../../src/iris/harness/session_manager.py)、[recovery_point.py](../../src/iris/harness/recovery_point.py)
- 状态契约与存储：[lifecycle/models.py](../../src/iris/lifecycle/models.py)、[lifecycle/store.py](../../src/iris/lifecycle/store.py)、[store/](../../src/iris/store)
- HITL 服务：[hitl/models.py](../../src/iris/hitl/models.py)、[hitl/service.py](../../src/iris/hitl/service.py)
