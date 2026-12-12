# 长期记忆、项目经验与目标清单

本指南介绍 Iris 的四项可选长期能力：**Memory（长期记忆）**、**Evolution（项目经验与有限修订）**、**Goal（跨 Run 持续目标）** 和 **Todo（会话工作清单）**。它们默认全部关闭，可按需独立或组合开启。架构原理见[长期记忆与演化架构](../architecture/memory-and-evolution.md)，精确接口见[长期能力参考](../reference/memory-and-goals.md)。

## 1. 启用长期记忆（Memory）

```yaml
name: project-assistant
model: deepseek/deepseek-flash
system: |
  帮助用户处理项目工作。需要历史约定时先查看记忆概览，按需搜索。
  仅在用户明确要求保存时使用记忆写工具并说明原因。
permissions:
  workspace: .
memory:
  enabled: true
  read_namespaces: [project]
  write_namespace: project
  generation:
    enabled: true
maintenance:
  idle_seconds: 300
  min_pending_runs: 10
tools:
  builtin:
    - memory.remember
    - memory.update
    - memory.forget
```

- `memory.enabled: true` 自动注册 `memory_search` 与 `memory_fetch`（切勿手写 `memory.search` / `memory.fetch` 到 `tools.builtin`）；写工具按需显式声明。
- `iris chat` 自动挂载 `MaintenanceCoordinator`。新一批自动原文学习需同时满足空闲时长与合格新 Run 数门槛；希望更快触发时可将 `maintenance.min_pending_runs` 设为 `1`。
- 权威数据库位于 `.iris/memory/memory.db`，`.iris/memory/namespaces/` 下的 Markdown 与 `Memory.md` 为只读派生投影。需要通过 Python 直接检查或写入条目时，使用 `MemoryService(SQLiteMemoryStore(...), mirror=...)` 的 `remember()` / `search()` / `get_item()` / `update()` / `forget()`。
- **概览采用时机**：新会话首次输入与成功压缩时采用已发布概览；`memory_search` / `memory_fetch` 实时查询最新数据库条目。

## 2. 启用项目经验与有限修订（Evolution）

开启 Evolution 要求同时启用 `skills.enabled: true`：

```yaml
skills:
  enabled: true
evolution:
  enabled: true
  prompt_targets: [project_skill_update]   # 默认为空，按需显式开放
  config_targets: [system]                 # 默认为空，按需显式开放
maintenance:
  idle_seconds: 300
  min_pending_runs: 10
```

- **经验产物**：后台维护将工作经历整理并发布到 `.agents/skills/project-experience/SKILL.md`。
- **有限修订**：仅修改显式开放的 `prompt_targets` 或 `config_targets` 白名单字段；YAML 发布会重新序列化文件。
- **Python 宿主绑定维护协调器**：在 SDK 中开启 `memory.generation.enabled` 或 `evolution.enabled` 时，须在运行前显式创建并绑定共享 `MaintenanceCoordinator`，退出时先关闭协调器再关闭 Runner：

```python
import asyncio
from pathlib import Path

from iris import init_config
from iris.agents import load_agent_config
from iris.evolution import RevisionRequest, RevisionTarget
from iris.harness import (
    AgentRunner,
    MaintenanceCoordinator,
    MemoryMaintenanceBinding,
    build_project_evolution_binding,
)
from iris.lifecycle import AgentRunRequest
from iris.memory import build_memory_service_from_config, resolve_memory_path
from iris.prompts import PromptSource
from iris.providers import create_provider_client


async def main() -> None:
    init_config()
    config_path = Path("agent.yaml").resolve()
    config = load_agent_config(config_path)
    workspace = (config_path.parent / config.permissions.workspace).resolve()
    prompts = PromptSource.initialize(workspace, config.prompts.root)
    provider = create_provider_client(
        config.to_model_route(),
        api_style=config.model.api_style,
        base_url=config.model.base_url,
        timeout=config.model.timeout,
    )
    memory = build_memory_service_from_config(
        config.memory,
        workspace,
        prompt_source=prompts,
        overview_provider=provider,
        overview_model=config.model.name,
    )
    evolution = build_project_evolution_binding(
        config,
        workspace_root=workspace,
        prompt_source=prompts,
        provider=provider,
        config_path=config_path,
    )
    runner = AgentRunner.from_config(
        config,
        config_path=config_path,
        provider=provider,
        memory_service=memory,
        prompt_source=prompts,
    )
    coordinator = MaintenanceCoordinator(
        idle_seconds=config.maintenance.idle_seconds,
        min_pending_runs=config.maintenance.min_pending_runs,
    )
    memory_binding = (
        MemoryMaintenanceBinding(
            service=memory,
            database_path=resolve_memory_path(config.memory.path, workspace),
            namespace=config.memory.write_namespace,
        )
        if memory is not None and config.memory.generation.enabled
        else None
    )
    runner.bind_maintenance(coordinator, memory=memory_binding, evolution=evolution)
    try:
        await runner.start(AgentRunRequest(input="总结本项目回答规范。"))
        if memory_binding is not None:
            await coordinator.request_memory_cycle(memory_binding)
        if evolution is not None:
            await coordinator.request_project_experience(evolution)
    finally:
        await coordinator.aclose()
        await runner.aclose()


asyncio.run(main())
```

手动调用 `request_memory_cycle()` / `request_project_experience()` / `request_revision()` 会跳过自动空闲与 Run 数门槛，但仍遵守前台退让、会话 `WAITING` 检查与跨进程文件锁。

## 3. 持续推进目标（Goal）与会话待办（Todo）

两者均依赖默认的 `context_policy.enabled: true`：

```yaml
goal:
  enabled: true
  max_rounds: 6
todo:
  enabled: true
tools:
  builtin:
    - file.read
    - file.write
```

### 在 `iris chat` 中操作

```text
/goal 将 notes.md 整理为 summary.md，核对遗漏项
/goal status
/todo
/goal pause
/goal resume
/goal complete
/goal clear
```

### 在 Python SDK 中驱动与观察

```python
manager = SessionManager(runner, "notes-session")
assert manager.goal is not None
await manager.goal.create("将 notes.md 整理为 summary.md", max_rounds=6)

async for event in manager.events():
    if isinstance(event, GoalChanged):
        view = event.view
        if view.interaction is not None or (view.goal and view.goal.status.value != "active"):
            break

snapshot = await runner.get_todo("notes-session")
print(snapshot.path, snapshot.items, snapshot.error)
```

- **Todo 文件**：位于 `<workspace>/.iris/todos/<session_id_hex>.md`，仅接受 ATX 标题、空行及 `- [ ]` / `- [-]` / `- [x]` 单行条目，由普通文件工具或人工直接编辑。
- **跨进程重启**：新进程必须显式调用 `goal.resume()` 才会重新开启自动推进；若旧 Run 仍处于 `active`，须传入查得的 `expected_activation_id` 接管。
