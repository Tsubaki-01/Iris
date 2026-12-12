# 长期记忆、项目经验与目标清单

长期运行涉及四类不同性质的持久化需求：跨任务检索的**长期记忆（Memory）**、可复用的工作方法与有限策略修订（**Evolution**）、跨 Run 持续推进的**目标（Goal）**，以及当前会话的人机共享**待办清单（Todo）**。Iris 保持它们各自独立，避免混淆事实存储、工作方法与调度控制。

配置与操作见[记忆、经验与目标指南](../guides/memory-and-goals.md)，精确接口见[长期能力参考](../reference/memory-and-goals.md)。

## 1. 长期记忆（Memory）：材料、知识与导航分离

```mermaid
flowchart LR
    Run["已提交的 Run 原文"] --> Episode["Episode（不可变原始材料）"]
    Episode -->|"flush（提炼）"| Obs["Observation（带证据观察）"]
    Obs -->|"dream（整理去重）"| Item["Item（正式知识 · SQLite）"]
    Explicit["显式 remember / update / forget"] --> Item
    Item --> Mirror["分类 Markdown 与 Memory.md 概览"]
    Item --> Query["memory_search / memory_fetch"]
```

- **三层递进**：`Episode` 记录原始经历；`flush` 在独立预算内提炼带原文证据区间的 `Observation`（输出截断时自动缩批重试一次）；`dream` 结合现有知识原子更新 `Item` 并刷新派生投影，显式 `remember / update / forget` 直接更新 `Item` 与 FTS 索引。
- **权威与投影分离**：`.iris/memory/memory.db`（SQLite + FTS）是唯一事实来源，`.iris/memory/namespaces/` 下的 Markdown 分类与 `Memory.md` 概览是派生投影，编辑文件不会反向改库。
- **概览引导 + 按需检索**：新会话首次输入与成功压缩时采用已发布概览（所有读取 namespace 共用输入预算的 2%，超额时退化为完整知识范围，仍超额报错）。普通后续 Run 与恢复沿用已采用窗口；模型可随时通过 `memory_search`（本地 FTS 或可选 Decision 评分）与 `memory_fetch` 查询最新活跃条目。

## 2. 项目经验与有限修订（Evolution）

Memory 回答“知道什么事实”，Evolution 关注“在这个项目里该怎样工作”。

- **经验沉淀（Stage A）**：从 `.iris/evolution/evolution.db` 捕获的真实工作材料中，参照策略 Skill（默认包内 `self-evolution/SKILL.md`）生成或更新 `<skills.root>/project-experience/SKILL.md`，并可在发现有原文证据的机制问题时提交修订提案。捕获层自动过滤 `memory_search` / `memory_fetch` / `load_skill` 的读回正文，防止自我回声循环。
- **有限修订（Stage B）**：仅针对配置显式开放的 `prompt_targets`（命名 `.j2` 模板）或 `config_targets`（主 `agent.yaml` 白名单叶字段）生成候选；发布前按对应领域契约完成渲染或完整配置解析校验。
- **材料与原子发布**：`.iris/evolution/evolution.db`（SQLite schema 7）保存来源水位、原文块、修订队列与最近步骤状态；`SKILL.md` 及通过领域校验的 prompt/config 候选均采用原子文件写入，避免半写入损坏项目文件。
- **采用时机不热改运行中 Run**：新 Skill 目录在新 Runner 构造时发现，已有 Skill 正文在下一次 `load_skill` 生效；prompt 快照在下一次对应操作生效；主 YAML 字段修订仅由新构建的 Runner 采用。

## 3. 共享维护协调（`MaintenanceCoordinator`）

Memory 生成与 Evolution 均不自带隐式后台守护进程，而是由宿主显式持有 `MaintenanceCoordinator` 并通过 `runner.bind_maintenance()` 借用：

- **双门槛准入（AND）**：新一批自动原文学习默认同时要求前台空闲满 `maintenance.idle_seconds`（300s）且累积 `maintenance.min_pending_runs`（10）个完整捕获、终态、有有效原文且会话未 `WAITING` 的合格新 Run；达到门槛后持久准入，按预算分轮消化（重启不重新凑数）。已有 Observation、投影修复、显式修订请求与手动触发跳过新 Run 数量门槛。
- **前台抢占与跨进程锁**：任意前台 Run 进入时撤销未提交的后台生成并排空短 IO；跨进程按数据库/namespace 与 workspace 分别持有文件锁，防止覆盖人工编辑。维护成本独立统计，不混入主 Run usage。

## 4. Goal 与 Todo 的协作

| 维度 | Goal | Todo |
| --- | --- | --- |
| 职责 | 定义跨 Run 最终目标与自动续跑状态 | 记录当前会话的人机共享工作项 |
| 权威位置 | `LifecycleStore`（`GoalStore` 扩展协议） | 工作区 `.iris/todos/<session-hex>.md` |
| 调度权限 | `SessionManager.goal` + 进程内 `armed` 意图 | 无调度权；勾完清单不会自动完成 Goal |
| 模型交互 | `get_goal` / `report_goal` 工具 | 普通文件工具编辑；runtime 每步只读投影 |

- **结算严格基于事实**：模型调用 `report_goal(complete | blocked | continue)` 仅记录普通工具结果，不立即结束 Run。本轮正常结束后，Store 核对最新报告的版本以及报告之后是否又执行了工作工具或收到新用户输入，再原子结算 Goal 状态。非正常 Run 终态或达到 `max_rounds` 会暂停 Goal。
- **重启安全**：新进程的 `SessionManager` 默认未 `armed`，即使持久化状态为 `active` 也不会擅自发起自动轮次，必须由宿主显式调用 `goal.resume()`。
- **Todo 自查**：模型给出无工具结束响应时，若清单仍有未完成项或格式错误且尚有步骤/期限余额，runtime 在当前 Run 内最多安排一次结束自查；checkpoint 仅保存提醒步骤号，不复制清单正文。

## 源码入口

- 记忆与维护：[memory/service.py](../../src/iris/memory/service.py)、[memory/generation.py](../../src/iris/memory/generation.py)、[harness/maintenance.py](../../src/iris/harness/maintenance.py)
- 项目经验：[evolution/service.py](../../src/iris/evolution/service.py)、[evolution/revision.py](../../src/iris/evolution/revision.py)、[evolution/materials.py](../../src/iris/evolution/materials.py)
- Goal 与 Todo：[goal/session.py](../../src/iris/goal/session.py)、[goal/service.py](../../src/iris/goal/service.py)、[todo/document.py](../../src/iris/todo/document.py)
