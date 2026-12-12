# Skill 与子 Agent 委派

**Skill** 用于复用任务方法说明，正文按需读入当前 Agent 上下文；**子 Agent（Subagent）** 用于委派需要独立模型、提示词或工具集合的局部工作，在独立 Session 中执行并返回最终文本。原理边界见[工具与扩展点架构](../architecture/tools-and-extensions.md)，详细规则见[工具与扩展参考](../reference/tools.md)。

## 1. 用项目 Skill 保存可复用方法

在 workspace 下新建 `.agents/skills/review-note/SKILL.md`（仅扫描直接子目录，目录名须为小写 kebab-case 且包含大小写精确的 `SKILL.md`）：

```markdown
---
name: review-note
description: 将给定需求整理为问题、依据和下一步三段说明。
---

# 需求整理方法

先提取用户实际要完成的事情，再区分已提供的事实与待确认假设。
输出三部分：问题、依据、下一步。
```

在 `agent.yaml` 中启用：

```yaml
skills:
  enabled: true
  root: .agents/skills
  require:
    - review-note
```

- **构造期目录 + 按需加载正文**：启动时发现名称与描述 catalog（`require` 校验启动必存在，不代表自动加载全文）；模型在需要时调用自动注册的 `load_skill` 读取当前 `SKILL.md` 正文。
- **纯指令材料**：加载 Skill 不会执行脚本，也不会注册新工具；新增或改名 Skill 需重建 Runner，编辑已有 Skill 正文在下一次 `load_skill` 时生效。

## 2. 配置与调用子 Agent

可直接运行仓库现成示例：

```shell
uv run iris chat examples/subagent/agent.yaml
```

一套完整的父配置、目录文件与子 Agent 配置如下：

```yaml
# agent.yaml
name: parent
model: openai/gpt-4o-mini
system: 将专注的子任务交给 researcher，再结合其结果给出最终回答。
tools:
  subagent: subagents.yaml
```

```yaml
# subagents.yaml
default: researcher
agents:
  researcher:
    path: agents/researcher/agent.yaml
    description: 梳理专注的子任务并给出简洁结论。
```

```yaml
# agents/researcher/agent.yaml
name: researcher
model: openai/gpt-4o-mini
system: 只处理交给你的子任务，必要时向用户提问，最后返回结论。
tools:
  builtin: [human.ask]
```

关键规则：

- **路径解析**：`tools.subagent` 相对父 YAML，catalog 内 `path` 相对 catalog 文件；只有被选中的 child 才会加载和装配。
- **显式传参、隔离上下文**：父模型调用 `subagent(prompt=..., agent=...)`（省略 `agent` 使用 `default`）。子 Agent 从独立 Session 启动，**不会**自动继承父会话历史，必要材料须写入 `prompt`。父侧只收到最终文本及 `agent_selector` / `child_run_id`，详细历史与 usage 留在 child Run 中。
- **子 Agent 的 HITL 代理**：当 child 触发 `ask_question` 或权限确认时，父 Run 进入 `waiting` 并返回代理 `pending_interaction`。宿主只需对**父 `run_id` 与父 `interaction_id`** 调用 `runner.resume()`，无需直接操作 child Runner。
- **安全与资源收窄**：父子共享 `LifecycleStore` 与 root 命令服务（child 不可另行声明 `command`）；workspace 取交集较小范围，权限取父子更严格者；child 不自动继承父 Hook/Middleware，且不开放递归 subagent 委派。
