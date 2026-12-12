# 上下文管理与预算控制

不同材料的更新节奏不同：系统规范相对稳定、会话工作记忆随任务演进、应用界面状态每步变化。选择正确的上下文入口既能保持提示清晰，也能有效控制窗口占用。机制原理见[上下文工程机制](../architecture/context-engineering.md)，精确字段见[Context 参考](../reference/context.md)。

## 1. 选型速查

| 材料类型 | 推荐入口 | 生命周期 |
| --- | --- | --- |
| 长期遵循的系统指令 | `system` 或 `context.yaml` 的 `system` slots | 每次模型请求 |
| 人工维护的固定项目背景 | `context.yaml` 的 `memory` slots | 每次模型请求 |
| 本次任务开始时的背景 | `context.yaml` 的 `before_current_input` slots | 随输入持久化一次，恢复不重复追加 |
| 会话内演进的约束与决策 | `context_policy.working_memory: true` | 会话 JSON 文件，每步必选注入，跨压缩保留 |
| 每步变化的界面/编辑器状态 | Python SDK `ContextSource.collect()` | 仅当前步骤有效，不写入持久历史 |
| 跨会话积累的可检索知识 | `memory.enabled: true` | SQLite 长期记忆（见[记忆指南](memory-and-goals.md)） |

## 2. 使用 `context.yaml` 与会话工作记忆

结构化 `context.yaml` 支持 `system`、`memory`、`before_current_input` 三个区段；同区段 slot 按 `order`（升序）与 `name` 排序，也可指定自定义 Jinja `template`：

```yaml
system:
  slots:
    - name: identity
      order: 10
      content: 你是项目分析助手，依据材料作答。
memory:
  slots:
    - name: project_background
      content: 项目面向 Python 开发者，重点关注本地集成。
before_current_input:
  slots:
    - name: response_preference
      content: 解释时先给结论，再给事实依据。
```

启用会话 JSON 工作记忆后，框架自动注册 `update_working_memory` 工具（遵循 `permissions.writes` 写权限），将数据持久化到 workspace 的 `.iris/working-memory/<session-hex>.json`，并在每个获准模型步骤自动注入：

```yaml
context_policy:
  working_memory: true
```

## 3. 通过 `ContextSource` 注入每步动态状态

宿主实现异步 `collect(scope: ContextBuildScope) -> ContextSnapshot` 并在构造 Runner 时通过 `context_source=` 传入：

```python
from dataclasses import dataclass

from iris import init_config
from iris.context import ContextBuildScope, ContextContribution, ContextSnapshot
from iris.harness import AgentRunner
from iris.lifecycle import AgentRunRequest


@dataclass
class EditorContext:
    active_document: str

    async def collect(self, scope: ContextBuildScope) -> ContextSnapshot:
        return ContextSnapshot(
            contributions=(
                ContextContribution(
                    key="active-document",
                    text=f"当前打开：{self.active_document}",
                    required=True,
                ),
                ContextContribution(
                    key="session-hint",
                    text=f"当前会话：{scope.session_id}",
                    required=False,
                    priority=10,
                ),
            )
        )


init_config()
runner = AgentRunner.from_config_path(
    "agent.yaml",
    context_source=EditorContext(active_document="pyproject.toml"),
)
```

- 返回值代表**本步完整快照**，缺席条目不自动沿用；多会话共享同一 source 时请按 `scope.session_id` 隔离状态。
- `required=False` 的条目在达到预算压力线时按较低 `priority` 优先退出，同一步摘要后不会填回。

## 4. 配置长对话预算、减载与历史回读

```yaml
compaction:
  input_budget_tokens: 32000     # 已扣除输出预留的完整请求输入上限
  keep_recent_ratio: 0.15        # 近期原文软保留比例
  summary_ratio: 0.10            # 摘要输出上限比例
  timeout_seconds: 300
context_policy:
  enabled: true                  # 默认开启，自动提供 context_read / context_search
  preserve_recent_tool_groups: 2 # 保留近期工具组不做旧正文裁剪
  old_result_preview_chars: 512  # 旧观察结果裁剪后的预览字符数
  deferred_tools: false          # 工具多时可设为 true 启用 tool_search
```

- 系统指令、历史、动态快照、活动工具 schema 与输出格式共同计入 `input_budget_tokens`。
- 完整请求达到 **80%** 压力线时，依次撤下尾部可选动态项 → 折叠重复工具正文与裁剪旧输出（尽力降至 60%）→ 撤下可选工具 schema → 仍有压力才触发摘要压缩。
- 裁剪与压缩绝不删除原始历史；开启 `context_policy.enabled` 后，模型可通过自动注册的 `context_search` 查找 `message:N` / `result:N:B` 引用，再用 `context_read` 按字符分页回读原文或原生 artifact。
