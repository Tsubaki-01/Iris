# 核心概念

使用 Iris 构建稳定应用前，只需分清 4 组核心概念。完整原理与状态机见[架构总览](../architecture/overview.md)。

## 1. 配置、宿主与运行内核

```mermaid
flowchart LR
    Config["agent.yaml（声明能力）"] --> Runner["AgentRunner（完整运行控制）"]
    Host["宿主应用（CLI / Python / Web）"] --> Runner
    Runner --> Runtime["AgentRuntime（模型与工具循环）"]
    Runtime --> Model["模型服务"]
    Runtime --> Tools["工具"]
    Runner --> Store["LifecycleStore（内存 / SQLite）"]
    Runner --> Host
```

- **Agent YAML**：声明模型、系统指令、工具与可选能力，不负责 UI 与进程生命周期。
- **宿主应用**：决定用户输入来源、人工确认界面、流式展示与资源关闭（`iris chat` 是内置终端宿主）。
- **`AgentRunner`**：宿主调用的完整运行门面，管理任务创建、人工恢复、取消、持久化与资源清理。

## 2. Session、Run、Model Step 与 Activation

| 概念 | 含义 |
| --- | --- |
| **Session（会话）** | 连续讨论共享的已提交消息、摘要与上下文窗口 |
| **Run（逻辑运行）** | 单次输入触发的完整任务（含固定步数与时间预算），状态为 `active` / `waiting` / `terminal` |
| **Model Step（模型步骤）** | 一次完整的模型请求与响应；一个 Run 可包含多步 |
| **Activation（执行段）** | 某个执行者推进 Run 的一段过程；人工等待后 `resume()` 会开启新 Activation，仍属于同一个 Run |

同一 Session 任意时刻最多容纳一个非终态 Run。回答权限确认或提问是**继续原 Run**，而非另起无关任务。

## 3. 权威历史与模型上下文

- **历史（History）**：权威记录已经发生的输入、模型回复与工具结果。
- **上下文（Context）**：当前模型步骤实际提交的输入视图，由系统指令、历史/摘要、动态快照与本步活动工具 schema 共同组成。

超大工具结果外置（Offload）、旧正文裁剪（Trim）与历史摘要（Compaction）都只调整模型视图，不删除原始历史。详情见[上下文工程机制](../architecture/context-engineering.md)。

## 4. 工具、Skill 与子 Agent

- **工具（Tool）**：可执行动作（读/写文件、联网、MCP、Shell/Python 命令等），模型传结构化参数并获得 `ToolResult`。
- **Skill**：可按需加载的方法说明（`SKILL.md`），不执行脚本也不自动注册工具。
- **子 Agent（Subagent）**：拥有独立模型、工具与会话的委派执行单元，父 Agent 仅接收其最终文本结果。

## 下一步

- 把 YAML Agent 嵌入你的 Python 代码：[接入 Python 应用](python-sdk.md)
- 按任务查阅操作手册：[文档首页](../index.md)
