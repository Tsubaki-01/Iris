# 记忆、经验、Goal 与 Todo 参考

本页汇总 Memory、Evolution、共享 `MaintenanceCoordinator`、Goal 与 Todo 的精确配置项、SDK 签名与文件格式。操作示例见[记忆、经验与目标指南](../guides/memory-and-goals.md)，设计边界见[长期记忆与演化架构](../architecture/memory-and-evolution.md)。

## 1. Memory 配置与 SDK

### Agent YAML（`memory`）

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `enabled` | `false` | 统一控制服务挂载、概览采用与自动注册 `memory_search` / `memory_fetch` |
| `root` / `path` | `".iris/memory"` / `".iris/memory/memory.db"` | Markdown 投影目录与 SQLite 数据库（须位于 workspace 内） |
| `read_namespaces` / `write_namespace` | `["project"]` / `"project"` | 读取范围与单一写入目标 namespace |
| `overview.input_budget_tokens` / `max_tokens` / `system_budget_ratio` | `96000` / `8192` / `0.02` | 概览生成预算与主请求占用比例 `(0, 1]` |
| `generation.enabled` | `false` | 开启 Run 原文捕获与宿主维护（SDK 须绑定协调器） |
| `generation.flush_input_budget_tokens` / `flush_output_budget_tokens` | `32000` / `8000` | flush 独立预算（截断时缩半批重试一次） |
| `generation.flush_reasoning_effort` | `null` | 仅传给 flush 的可选推理强度 |
| `generation.dream_input_budget_tokens` / `dream_output_budget_tokens` | `32000` / `8000` | dream 独立预算 |

### `MemoryService` 核心接口（`iris.memory`）

- 工厂：`build_memory_service_from_config(config, workspace_root, *, memory_service=None, overview_provider=None, overview_model=None, prompt_source=None, observability=None) -> MemoryService | None`、`resolve_memory_path(value, workspace_root) -> Path`。
- 读写（同步与 `a*` 异步成对，除 `observe`）：`observe(input)`、`remember(input)`、`update(item_id, namespace, patch, *, reason, ...)`、`forget(item_id, namespace, *, reason, ...)`、`get_item(item_id, namespaces)`、`search(query, namespaces)`、`list_items(namespaces, *, limit=50, categories=None, kinds=None)`、`list_events(namespace, *, item_id=None, limit=100)`。
- 分类枚举：`MemoryCategory`（`user/feedback/reference/task/session`）、`MemoryItemKind`（`fact/preference/note/summary/task_state/correction`）、`MemoryItemStatus`（`active/deleted/superseded`）。
- 维护与历史：`await flush()`、`await dream(retry_blocked=False)`、`await refresh_overview()`、`await maintain_cycle()`、`generation_state()`、`load_overviews()`、`list_episodes()`、`list_generation_results()`、`get_observation()`、`list_publications()`、`get_publication()`（`limit` 范围 1–100，由 `MemoryStore` 校验；SQLite 当前 schema 7）。
- 内置写工具（按需加入 `tools.builtin`）：`memory.remember`、`memory.update`、`memory.forget`；独立工具装配函数 `register_memory_tools(...)`。
- 投影文件布局：`.iris/memory/namespaces/ns_<urlsafe_b64>/` 下含 `Memory.md`（首行 `<!-- iris-memory source_revision: N -->`，`<!-- iris-memory-knowledge-scope -->` 分隔核心事实与知识范围）及各分类 `.md` 文件。

## 2. 维护协调器与 Evolution SDK

### 配置（`maintenance` 与 `evolution`）

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `maintenance.idle_seconds` / `min_pending_runs` | `300` / `10` | 新自动原文学习批次须同时满足的空闲时长与合格新 Run 数 |
| `evolution.enabled` | `false` | 要求同时启用 `skills.enabled: true` |
| `evolution.policy_skill` | `null` | 可选策略 Skill（相对 workspace）；空则用包内默认策略 |
| `evolution.skill_max_chars` | `8000` | `project-experience/SKILL.md` 正文字符上限 |
| `evolution.input_budget_tokens` / `output_budget_tokens` | `32000` / `8000` | 经验整理与修订独立请求预算 |
| `evolution.prompt_targets` | `()` | 显式开放的 prompt 白名单：`memory_flush`、`memory_dream`、`memory_overview`、`project_skill_update`、`compaction`、`compaction_input` |
| `evolution.config_targets` | `()` | 显式开放的主 YAML 叶字段白名单：`context_policy.preserve_recent_tool_groups`、`context_policy.old_result_preview_chars`、`compaction.input_budget_tokens`、`compaction.keep_recent_ratio`、`compaction.summary_ratio`、`todo.enabled`、`system` |

### `MaintenanceCoordinator`（`iris.harness`）

- 构造与绑定：`MaintenanceCoordinator(*, idle_seconds=300, min_pending_runs=10, observability=None, live_publisher=None)`、`MemoryMaintenanceBinding(service, database_path, namespace)`、`ProjectEvolutionBinding(workspace_root, service)`、`build_project_evolution_binding(...)`、`runner.bind_maintenance(coordinator, *, memory=None, evolution=None)`。
- 控制方法：`await prepare()`、`snapshot() -> MaintenanceSnapshot`、`await request_memory_cycle(binding) -> MemoryCycleResult`、`await request_project_experience(binding) -> EvolutionResult`、`await request_revision(binding, request) -> EvolutionResult`、`await unbind_memory(binding)`、`await unbind_evolution(binding)`、`await aclose()`。

### Evolution 领域类型与发布历史（`iris.evolution`）

- 请求类型：`RevisionTarget(kind="prompt" | "config", name)`、`EvolutionSession(lifecycle_source_id, session_id)`、`RevisionRequest(description, targets, session=None)`、`EvolutionResult`。
- 材料库与历史查询（`.iris/evolution/evolution.db`，SQLite schema 6）：`list_publications()`、`get_publication() -> PublicationHistoryEntry | None`（含 `summary`、`detail_status: available | expired`、`detail: PublicationRecord | None`、`evidence`、`proposed_issue_summary`）、`list_revision_requests()`、`get_revision_request()`。每个 workspace 保留最近 10 条已收尾非 `unconfirmed` 尝试的完整文档详情。

## 3. Goal SDK

启用 `goal: { enabled: true, max_rounds: 20 }`（要求 `context_policy.enabled: true`）后，通过 `SessionManager.goal` 控制：

| 异步方法 | 说明 |
| --- | --- |
| `await goal.create(objective, *, max_rounds=None, run_options=None)` | 保存目标并开启本进程自动推进（`armed=True`） |
| `await goal.get() -> GoalView` | 纯只读查看当前 `goal`、`armed`、`run`、`interaction`、`settlement_pending` |
| `await goal.edit(*, objective=None, max_rounds=None, run_options=None)` | 修改目标或总轮数上限（不可小于已用轮数）并暂停 |
| `await goal.pause(*, reason)` / `await goal.complete(*, reason)` | 暂停后续自动轮 / 用户声明完成（不取消已准入 Run） |
| `await goal.resume(*, expected_activation_id=None)` | 显式开启推进并优先接手已有 Run |
| `await goal.clear()` | 解除当前选择，保留历史记录 |

模型自动获得 `get_goal` 与 `report_goal(goal_id, revision, decision="complete" | "blocked" | "continue", reason)`。低层同步领域服务 `iris.goal.GoalService` 与持久化扩展协议 `iris.goal.GoalStore` 供自定义宿主/存储实现者使用。

## 4. Todo SDK 与文件格式

启用 `todo: { enabled: true }`（要求 `context_policy.enabled: true`）后，通过 `await runner.get_todo(session_id) -> TodoSnapshot` 只读查看：

- 文件路径：`<workspace>/.iris/todos/<session_id.encode("utf-8").hex()>.md`（UTF-8 / UTF-8 BOM）。
- 严格语法：仅允许空行、ATX 标题（最多 3 个前导空格）以及无缩进单行条目：
  - `- [ ] 待处理`（`pending`）
  - `- [-] 进行中`（`in_progress`）
  - `- [x]` 或 `- [X]`（`completed`）
- 格式错误时 `TodoSnapshot.items` 为空、`TodoSnapshot.error` 返回整份诊断；文件缺失返回空清单且无错误。

源码入口：[memory/__init__.py](../../src/iris/memory/__init__.py)、[evolution/config.py](../../src/iris/evolution/config.py)、[harness/maintenance.py](../../src/iris/harness/maintenance.py)、[goal/models.py](../../src/iris/goal/models.py)、[todo/document.py](../../src/iris/todo/document.py)。
