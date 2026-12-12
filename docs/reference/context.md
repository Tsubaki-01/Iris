# Context、压缩与项目模板参考

本页维护 `context.yaml` 格式、每步动态快照、上下文策略与回读工具、会话工作记忆、压缩预算、命名 `.j2` 模板以及 `ContextPreparation` 诊断事实的精确定义。使用说明见[上下文管理指南](../guides/context-management.md)，机制原理见[上下文工程机制](../architecture/context-engineering.md)。

## 1. `context.yaml` 格式与静态构建

`iris.context.load_context_build_input(path) -> ContextBuildInput` 读取 YAML。顶层包含 `system`（必填，至少一个启用 slot）、`memory`（可选）、`before_current_input`（可选）。

| 层级 / 字段 | 默认值与约束 |
| --- | --- |
| `section.slots` | `[]`；同 section 按 `(order, name)` 升序渲染 |
| `section.template` | `null`；自定义 Jinja 路径（YAML 中相对 `context.yaml`，typed 构造需绝对路径），接收 `slots` 列表 |
| `section.max_chars` | `null`；正整数字符硬上限，超出报错不自动截断 |
| `slot.name` / `content` | 必填；`name` 满足合法 XML 标签名 |
| `slot.order` / `attributes` / `enabled` | `100` / `{}`（合法 XML 属性名） / `true` |

公开类型：`ContextSlot`、`ContextSection`、`ContextBuildInput`、`ContextBuildOutput`、`ContextBuilder.build(input_data, *, system_addendum="")`。

## 2. 每步动态快照（`ContextSource`）

从 `iris.context` 导入：

```python
async ContextSource.collect(scope: ContextBuildScope) -> ContextSnapshot
ContextBuildScope(session_id, run_id, step_index, workspace_root, run_input)
ContextContribution(key, text, required=True, priority=100)
ContextSnapshot(contributions=())
```

- 通过 `AgentRunner.from_config*(..., context_source=source)` 绑定；每个获准主模型步骤采集一次，不写入持久历史。
- `key` 在单份快照内唯一；缺席旧项不自动沿用；可选条目（`required=False`）按较低 `priority` 及靠后顺序优先移除，同一步摘要后不再填回。

## 3. 上下文策略与回读工具（`context_policy`）

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `enabled` | `true` | 启用会话回读能力并自动注册 `context_read` / `context_search` |
| `preserve_recent_tool_groups` | `2` | 非负整数，保留近期完整工具组不做旧正文裁剪 |
| `old_result_preview_chars` | `512` | 非负整数，旧结果裁剪后的预览字符额度（`0` 仅留引用说明） |
| `deferred_tools` | `false` | 开启按需工具发现 `tool_search`（要求 `enabled=true`） |
| `working_memory` | `false` | 开启会话 JSON 工作记忆与 `update_working_memory`（要求 `enabled=true`） |

- **持久化结果投影**：每步先重放 `SessionContextWindow.result_projections` 中已固定的替换文字，再判断是否新增裁剪；原始消息与 artifact 保持完整。
- **`context_read`**：参数 `ref`（`message:N` 或 `result:N:B`，0 起始）、`offset=0`（Unicode 字符偏移）、`limit=4000`（1–8000）、`representation="text" | "raw"`（`raw` 仅适用带 artifact 的 result 引用），返回 `ContextReadPage`。
- **`context_search`**：参数非空白 `query`、`after=0`、`limit=10`（1–20），按 Unicode casefold 子串单次最多扫描 200 条消息，返回 `ContextSearchPage`。

## 4. 会话工作记忆（`working_memory`）

启用 `context_policy.working_memory: true` 自动注册 `update_working_memory`（`context` 组，声明 `WRITE` 能力，遵循 `permissions.writes`）：

- 存储文件：`<workspace>/.iris/working-memory/<session_id_hex>.json`，结构为 `{"items": [{"id": "m1", "text": "..."}]}`。
- 输入参数 `changes`（非空列表），支持操作：`add(text)`、`replace(id, text)`、`remove(id)`；整批原子替换文件。
- Runtime 每步读取该文件并通过保留键 `iris.working_memory`（`required=True`）注入模型请求尾部；模板为 `working_memory_context.j2`。

## 5. 压缩预算（`compaction`）

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `input_budget_tokens` | `96000` | 正整数，已扣除输出预留的完整请求输入上限 |
| `keep_recent_ratio` | `0.15` | `(0, 1)`，近期原文软保留目标比例 |
| `summary_ratio` | `0.10` | `(0, 1)`，摘要请求输出上限比例（向上取整，默认 9600 tokens） |
| `timeout_seconds` | `300` | 正有限数，单次完整压缩超时 |

派生阈值：整理压力线 `floor(input_budget_tokens * 0.8)`，正文批量裁剪目标 `floor(input_budget_tokens * 0.6)`。压缩用量独立记入 `RunUsage.compaction`。

## 6. 项目命名模板（`prompts`）

`prompts.root` 默认 `.iris/prompts`（相对 root workspace）。`PromptSource.initialize(workspace_root, root)` 仅补齐缺失模板，不覆盖已有正文；`PromptSource.snapshot()` 冻结模板快照供单次完整操作使用。

| 领域 | 固定模板 ID（对应 `<id>.j2`） |
| --- | --- |
| 压缩与工作记忆 | `compaction`、`compaction_input`、`working_memory_context` |
| 长期记忆 | `memory_context`、`memory_flush`、`memory_dream`、`memory_overview`、`memory_recall_instruction` |
| Goal / Todo | `goal_context`、`goal_continuation`、`todo_context`、`todo_reminder` |
| Skill / 工具发现 | `skill_catalog_usage`、`tool_discovery_instruction` |
| 项目经验 | `project_skill_update`、`evolution_review` |

## 7. 上下文准备诊断事实（`ContextPreparation`）

Runtime 在每个获准 `before_model` 步骤向 `live_publisher` 发布完整 `ContextPreparation`（含 `preparation_id`、`configuration_snapshot_id`、各真实减载阶段 `stages` / `decisions`、`final_input_tokens` 与 `phase: ready | failed | cancelled`），网络流投影为摘要事件 `context.preparation`。该事实不进入 checkpoint，也不额外触发 token 估算；`before/after_input_tokens` 为完整请求估算，不可拆分相加为分块饼图。

源码入口：[context/models.py](../../src/iris/context/models.py)、[context/source.py](../../src/iris/context/source.py)、[runtime/_context_projection.py](../../src/iris/runtime/_context_projection.py)、[prompts/source.py](../../src/iris/prompts/source.py)。
