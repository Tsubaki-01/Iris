# 上下文工程机制

这篇总览解释 Iris 如何在有限窗口中保留任务方向、选择当前材料并回读原文。需要实际配置时先看[上下文管理指南](../guides/context-management.md)，精确字段与默认值查[Context 参考](../reference/context.md)。

贯穿全文的核心区分是：**已经保存的任务事实，与这一步实际提供给模型的视图，是两份不同的东西。** 下文的裁剪、折叠和选材大多改变后者，不意味着删除前者。

## 实现概览

Iris 通过以下机制控制模型每一步接收到的信息，同时保留任务经过和可回看的原始材料：

| 机制 | 主要解决的问题 | Iris 的做法 |
| --- | --- | --- |
| **Compaction** | 长任务的历史持续增长 | 将较早经历整理成摘要，结合当前任务和近期内容继续工作 |
| **Offload 与回读** | 一次工具结果特别大 | 保存完整结果，先展示预览，需要时分段取回 |
| **Tool Result Pruning** | 重复正文和旧工具输出占据空间 | 对完全重复的结果折叠展示，对较早正文进行 Trim |
| **Dynamic Context** | 应用状态不断变化 | 每个主模型步骤获取当前状态，不沿用过时快照 |
| **Working Memory** | 会话中不断演进的约束与结论 | 维护会话级 JSON 工作记忆，在每步注入且跨压缩保留 |
| **Context Budgeting** | 不同来源的内容共同挤占窗口 | 对完整请求统一计量，并协调选材、裁剪和摘要 |
| **Tool Discovery** | 大量工具说明占用上下文 | 先发现相关工具，再提供选中工具的完整说明 |

结构化上下文、记忆按需召回、技能渐进加载和子任务上下文隔离，也共同参与 Iris 的上下文组织。

## 1. Compaction：历史摘要压缩

当对话、工具调用和中间结论持续累积，确定性减载仍不足时，Iris 使用模型总结较早的历史，让模型基于“历史摘要 + 任务原始要求 + 保留的近期内容”继续工作。

### 摘要什么，保留什么

- **保留任务锚点**：保留任务发起背景、用户原始要求和最新补充要求的原文，避免目标只能依赖摘要转述。
- **增量后缀读取**：有已保存摘要时，模型准备只读取未被摘要覆盖的后缀及保留锚点；完整历史仍留在存储中可供回读。
- **完整消息组保护**：工具调用及其结果作为完整一组处理，不拆开尚未完成的交互。摘要材料来自权威历史，不使用本步临时裁剪版本，也不把瞬时动态快照写入摘要。
- **去重产物预览与保留归属**：已外置工具结果在摘要输入中保留已交付正文与 artifact 定位，不重复附加 `artifact.preview`；默认模板区分用户要求、助手实现选择和工具验证事实，规则冲突时保留两者，避免一次实现选择在反复概括中变成用户要求。

### 何时继续，何时停止

| 情况 | 处理方式 |
| --- | --- |
| 确定性整理后已有足够空间 | 直接继续，不额外生成摘要 |
| 仍有容量压力且存在可摘要的旧历史 | 生成摘要并重新检查完整请求是否满足压力线且更小 |
| 没有新的可摘要历史，但仍在硬输入上限内 | 保留当前内容继续 |
| 必要内容已超出硬输入上限且无法进一步缩减 | 报错停止，不擅自删减任务要求 |
| 摘要生成失败，或摘要后仍不满足容量要求 | 停止本次 Run，保留原始历史与上一次有效摘要 |

## 2. Offload：大结果外置与回读

Offload 处理**单次特别大的工具结果**。正文超过 `max_result_chars` 时，完整内容保存到工作区 `.iris/tool-results/`，模型先收到预览与回读定位，需要细节时通过 `context_read` 或 `read_file` 分页取回。

- **回读基于当时快照**：`context_read` 读取当时保存的文本或原生 artifact，不重新执行来源工具。
- **按需线索检索**：`context_search` 按子串扫描已提交消息与预览返回 `message:N` / `result:N:B` 线索，再由 `context_read` 展开正文。

## 3. Pruning 与 Trim：工具结果减载

**Pruning** 是工具结果减载的整体策略，包含两条不依赖模型重写的确定性分支：

| 场景 | 动作 | 模型看到的变化 |
| --- | --- | --- |
| 同一工具、相同参数且完整结果完全相同 | 重复折叠 | 较早的重复正文换成指向该次调用原文的引用 |
| 多次不同查询的旧观察结果不断累积 | Trim | 将可裁剪旧正文换成短预览与回读入口 |
| 整段对话经历过长需要概括进展 | Compaction | 由模型总结已完成事项、结论与待办 |

- 受近期保护（`preserve_recent_tool_groups`）、错误结果、未闭合工具批次及声明 `context_retention="keep"` 的结果不参与裁剪；本步无法调用 `context_read` 时不新增依赖回读的裁剪。
- **持久化稳定投影**：采用的新替换文字在主请求发送前写入 `SessionContextWindow.result_projections`，后续步骤与恢复固定重放，避免每步扰动历史前缀缓存。

## 4. Dynamic Context 与会话工作记忆

- **`ContextSource` 动态快照**：宿主在每个获准主模型步骤前返回完整当前状态（如当前打开文件），不追加到持久历史；缺席条目不自动沿用。`required=True` 的条目必须保留，可选条目按较低 `priority` 优先退出，同一步摘要后不再填回。
- **会话工作记忆（`working_memory`）**：启用后自动注册 `update_working_memory`，由主模型维护工作区 `.iris/working-memory/<session-hex>.json` 中的稳定 ID 条目。Runtime 每步以必选 `iris.working_memory` 快照注入全部条目，跨越历史压缩持续生效。

## 5. Context Budgeting：统一上下文预算

**统一预算把单次模型请求中的全部实际输入放在一起计量**：系统要求、固定背景、记忆概览、Skill 目录、历史/摘要、动态快照、本步工具完整 schema 以及输出格式要求共同分享 `compaction.input_budget_tokens`（已扣除输出预留）。

达到 **80% 整理压力线** 后的协调顺序：

```mermaid
flowchart TD
    A["准备完整请求、重放固定投影并计量"] --> B{"达到 80% 压力线？"}
    B -->|否| Send["发送本步请求"]
    B -->|是| C["1. 撤下尾部可选动态贡献<br/>2. 折叠重复正文并 Trim 旧输出（目标 60%）<br/>3. 必要时撤下可选工具 schema"]
    C --> D{"压力已解除（< 80%）？"}
    D -->|是| Adopt["原子提交新增正文投影"] --> Send
    D -->|否| E{"存在新的可摘要历史？"}
    E -->|有| F["放弃本步新裁剪 -> 执行 Compaction 并重检"]
    F --> G{"摘要有效且 < 80%？"}
    G -->|是| Send
    G -->|否| Stop["停止 Run，保留原历史与旧摘要"]
    E -->|无| H{"仍在 100% 硬上限内？"}
    H -->|是| Send
    H -->|否| Stop
```

每一步的真实选材、各阶段计量与决策还会通过 `ContextPreparation` 实时事实交给宿主观察层（`context.preparation` 摘要事件），用于诊断预算消耗，不进入 checkpoint 也不额外触发估算。

## 6. Tool Discovery：按需披露工具定义

工具目录庞大时，启用 `context_policy.deferred_tools: true` 后仅先披露 eager 工具与 `tool_search`：

1. 模型用自然语言提交一个或多个意图给 `tool_search`（默认本地元数据相关性排序，可选接入 Decision 后端）。
2. Executor 认证真实搜索结果返回的披露列表，Runtime 在后续请求按预算载入完整 schema，并结合搜索相关性与近期使用排序。
3. 发现记录随会话增量维护，不同会话隔离；HITL 恢复保持原批次工具范围并继续检查执行权限。

## 7. 相关机制的协作边界

- **结构化上下文（`context.yaml`）**：区分持续生效的 `system`、固定背景 `memory` 与随首次输入保存的 `before_current_input`。
- **长期记忆按需召回**：新会话首次输入与成功压缩时采用概览，模型按需 `memory_search` / `memory_fetch`。
- **Skill 渐进加载**：先给名称与描述目录，按需 `load_skill` 读取正文。
- **子 Agent 上下文隔离**：子任务拥有独立会话与上下文窗口，探索细节不涌入父窗口，仅返回最终文本结果。

## 源码入口

- 请求装配与选材：[assembler.py](../../src/iris/runtime/assembler.py)、[_context_projection.py](../../src/iris/runtime/_context_projection.py)、[compaction.py](../../src/iris/runtime/compaction.py)、[runtime.py](../../src/iris/runtime/runtime.py)
- 动态快照与工作记忆：[context/source.py](../../src/iris/context/source.py)、[context/working_memory.py](../../src/iris/context/working_memory.py)
- 详细配置与回读工具：[Context 参考](../reference/context.md) · [上下文管理指南](../guides/context-management.md)
