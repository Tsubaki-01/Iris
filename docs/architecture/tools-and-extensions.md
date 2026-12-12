# 工具执行、委派与扩展点边界

Iris 将“可执行动作”“方法复用”“任务委派”“进程/容器资源”与“行为扩展”拆分为清晰的领域边界，避免把所有需求塞进一个无所不能的回调或再套一层模型循环。

## 1. 工具生命周期与并发控制

工具定义（`ToolDefinition`）、目录视图（`ToolRegistry` / `ToolRegistryView`）与本次请求 schema（`ToolSpec`）逐层解耦：Python 函数（`CallableTool`）、内置工具与 MCP 工具共享同一执行管道。

```mermaid
flowchart TD
    A["模型返回 ToolUseBlock"] --> B["名称解析与边界参数校验"]
    B --> C["权限裁决（writes / execute / MCP annotations）"]
    C -->|需人工确认或提问| W["保存 Interaction，Run 进入 WAITING"]
    C -->|允许| D["执行前刷新权限与 effect 边界（claim）"]
    D --> E["tool.before Hook"]
    E --> F["ToolMiddleware 链包裹真实 body"]
    F --> G["仅真实 body 产出结果后执行 tool.after Hook"]
    G --> H["归一 identity、超大正文外置为 Artifact"]
    H --> I["提交 ToolResult，进入下一模型步"]
```

- **窗口并发**：`ToolExecutor` 只对相邻且声明只读、并发安全的工具并行执行；遇到写入、命令执行或人工交互时自动收拢顺序，保证“先读、再写、再读”的因果关系。
- **先读后改**：文件修改工具由 `WorkspaceFileService` 维护读取观测，防止覆盖在读取后已被外部修改的文件。
- **结果三面向**：`ToolResult` 区分模型可见正文（`model_blocks`）、宿主结构化数据（`data`）与本地文件产物（`artifact`）。普通工具失败包装为 `ToolResult(is_error=True)` 交回模型修正，不直接升级为 Run 异常。

## 2. Skill、子 Agent 与命令资源的职责分工

| 机制 | 解决什么问题 | 独立会话 / 状态 | 资源归属 |
| --- | --- | --- | --- |
| **Skill** | 复用方法说明（`SKILL.md`） | 否，正文读入当前上下文 | 不执行脚本，不注册工具 |
| **Subagent** | 委派局部任务给独立模型/工具配置 | 是，独立 Session 与 Run，共享 Store | 受控单层委派，无递归 |
| **Command** | 运行 Shell 或完整 Python 代码 | 否，单次调用为独立进程 | 由 root Runner 拥有，session 与 child 借用 |

### 子 Agent 委派与代理交互

父子共享 `LifecycleStore`，`subagent` 工具调用与唯一 child Run 建立持久化关联防止恢复时重复创建。当 child 请求人工确认或提问时，父 Run 同步进入 `waiting` 并呈现代理 `HumanInteraction`；宿主只需针对父 `run_id` 提交 `resume()`，harness 负责路由回原 child 并在完成后继续父任务。

### 命令服务与两阶段停止

命令环境由 root Runner 拥有（Native 使用宿主 shell/Python；Docker 使用本地预建镜像与 `/workspace` 挂载，绝不静默回退 Native）。异常退出时的资源回收区分两个阶段：

1. **`wait_stopped()`**：确认进程或容器已物理停止，返回进程内 `CommandStopReceipt`。
2. **`wait_drained()`**：等待旧输出采集任务与调用收尾排空，再由 harness 提交 Run 终态，防止旧收尾干扰后续新环境。

## 3. 扩展点选型：Hook、Middleware、Observer 与 Decision

| 需求 | 选型 | 介入时机 | 可影响范围 |
| --- | --- | --- | --- |
| 在固定生命周期/工具事件上做规则检查或追加反馈 | **Hook** | `run.started/finished`、`tool.before/after` | before 可拒绝调用；after 可附加模型反馈；不改写 Store |
| 计时、缓存短路或改写单次工具结果 | **ToolMiddleware** | 包裹获准后的普通工具 `body` | 最多调用一次 `call_next()`，返回新 `ToolResult` |
| 将已提交运行事实转发给外部日志或界面 | **RunEventObserver** | Store 事务提交结算之后 | 只读观察；超时或异常记录后继续，不回滚结果 |
| 为延迟工具发现或记忆召回做结构化筛选 | **DecisionEvaluator** | 特定接点（`tool_search` / `memory_search`） | 按统一契约返回候选；失败显式报错，不静默回退 |

普通工具的权限确认、`ask_question` 与外层 `subagent` 属于运行控制路径，不进入普通工具 Middleware 链；Middleware 短路未执行真实 body 时不触发 `tool.after` 也不计入熔断器统计。

## 4. 消息协议与媒体边界

- **协议固定**：`ProviderClient` 在构造时固定 `responses`（默认）或 `chat_completions`，确保请求投影、token 估算与响应解析口径一致，不在失败后静默切换协议。
- **图片引用与编码分离**：`runner.import_image()` 将原图与尺寸受控的模型副本存入 `.iris/image-cache/`，会话历史仅保存 `ImageBlock` 文件引用而非巨型 base64，由 provider 在请求时刻编码。
- **语音作为宿主前置输入**：`SpeechClient` 消费 16 kHz / 16-bit / 单声道 PCM 返回 `TranscriptionEvent(text, is_final)`，宿主在确认最终文本后通过常规输入路径提交给 Agent。

## 源码入口

- 工具内核：[tools/base.py](../../src/iris/tools/base.py)、[tools/registry.py](../../src/iris/tools/registry.py)、[tools/executor.py](../../src/iris/tools/executor.py)、[tools/discovery.py](../../src/iris/tools/discovery.py)
- 委派与命令：[harness/_subagent.py](../../src/iris/harness/_subagent.py)、[command/service.py](../../src/iris/command/service.py)、[harness/_command_lifecycle.py](../../src/iris/harness/_command_lifecycle.py)
- 扩展与协议：[hooks/models.py](../../src/iris/hooks/models.py)、[tools/_middleware_chain.py](../../src/iris/tools/_middleware_chain.py)、[providers/client.py](../../src/iris/providers/client.py)、[speech/client.py](../../src/iris/speech/client.py)
