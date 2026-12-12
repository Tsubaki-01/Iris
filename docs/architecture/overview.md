# 架构总览

Iris 是面向 Python 开发者的本地优先 Agent Kit：用 YAML 声明 Agent 能力，用 Python SDK 控制完整任务，把模型调用、工具执行、上下文管理、人工交互与持久化组织在清晰的职责边界内。

## 系统分层

```mermaid
flowchart TD
    YAML["Agent YAML"] --> Config["iris.agents · AgentConfig"]
    Host["宿主应用（CLI / Python / Web）"] --> Runner["iris.harness · AgentRunner（完整运行入口）"]
    Host -.-> Manager["可选 SessionManager（单会话准入）"]
    Manager --> Runner
    Config --> Runner
    Runner --> Assembly["runtime._assembly（组件装配）"]
    Assembly --> Runtime["iris.runtime · AgentRuntime（单次激活循环）"]
    Runtime --> Context["ContextBuilder + 预算与压缩"]
    Context --> Provider["iris.providers（Responses / Chat Completions）"]
    Runtime --> Tools["iris.tools（Python / MCP / 命令 / 子 Agent）"]
    Runtime --> Port["RuntimeCommitPort"]
    Port --> Store["iris.store · LifecycleStore（内存 / SQLite）"]
    Runner --> Store
    Runner --> Result["RunResult / RunEvent"]
    Result --> Host
```

普通应用通过 `AgentRunner.from_config_path()` 完成标准装配，无需手动构造底层 `AgentRuntime` 或 `RuntimeFactory`。

## 一次请求如何流转

以“读取项目配置并解释启动方式”为例：

1. **声明与装配**：`iris.agents` 解析并校验 `agent.yaml`，确定模型路由、工具目录、workspace 与可选能力；`AgentRunner` 选择存储后端并装配运行时环境。
2. **提交任务**：宿主通过 `runner.start()` 或 `manager.submit()` 发起任务。Runner 在 `LifecycleStore` 中原子创建 logical `Run`、首个 `Activation` 和初始 `Checkpoint`，占用该 Session 的唯一活跃位置。
3. **上下文准备与预算**：`AgentRuntime` 读取当前历史、静态配置、每步动态快照（`ContextSource` / Working Memory / Todo / Goal）与活动工具 schema，统一计量并在达到压力线时按顺序执行确定性减载与摘要压缩。
4. **模型调用与工具循环**：`ProviderClient` 将 `LLMRequest` 投影为构造时选定的协议（默认 `responses` 或 `chat_completions`）。模型提交工具调用后，工具系统执行参数边界校验、权限判断、Hook、Middleware 与真实执行，并通过 `RuntimeCommitPort` 将结果写回权威状态。
5. **人工交互与结算**：工具请求确认或提问时，Run 保存 typed `HumanInteraction` 并进入 `waiting`，协程立即返回给宿主；宿主随后提交 typed response 继续同一 Run。到达完成、失败、取消或预算上限后，Runner 结算终态并返回 `RunResult`。

## 核心模块职责地图

### 1. 配置、消息与协议边界

| 包 / 文件 | 职责 |
| --- | --- |
| [`src/iris/agents`](../../src/iris/agents) | Agent YAML 解析校验、模型路由配置、声明式工具注册 |
| [`src/iris/config.py`](../../src/iris/config.py) | 进程级全局配置、凭据查找与自定义 provider 注册 |
| [`src/iris/context`](../../src/iris/context) | 三段式结构化上下文、`ContextSource` 契约、会话工作记忆 |
| [`src/iris/prompts`](../../src/iris/prompts) | 项目命名 `.j2` 模板补齐与不可变操作快照 |
| [`src/iris/templates`](../../src/iris/templates) | 官方项目 scaffold（如 `file-agent`） |
| [`src/iris/message`](../../src/iris/message) | provider-neutral `Msg`、`ImageBlock`、`LLMRequest`/`LLMResponse` 与模型流事件 |
| [`src/iris/providers`](../../src/iris/providers) | Responses / Chat Completions 请求投影、流式解析与错误映射 |

### 2. 运行内核与权威状态

| 包 | 职责 |
| --- | --- |
| [`src/iris/harness`](../../src/iris/harness) | `AgentRunner`、`SessionManager`、`SessionHistory`、`MaintenanceCoordinator`、轨迹导出与环境恢复点 |
| [`src/iris/runtime`](../../src/iris/runtime) | 单次 activation 推进、上下文选材/压缩、工具桥接与 `RuntimeCommitPort` 契约 |
| [`src/iris/lifecycle`](../../src/iris/lifecycle) | 不可变状态快照、CAS 写命令与 `LifecycleStore` 同步协议 |
| [`src/iris/store`](../../src/iris/store) | `InMemoryLifecycleStore` 与 `SQLiteStore` 的统一存储实现 |
| [`src/iris/hitl`](../../src/iris/hitl) | 权限/提问 typed models 与无状态 `HumanInteractionService` |

### 3. 能力执行与长期工作

| 包 | 职责 |
| --- | --- |
| [`src/iris/tools`](../../src/iris/tools) | 工具定义、schema、注册表、权限、熔断、artifact、延迟发现与内置文件/Web/命令工具 |
| [`src/iris/mcp`](../../src/iris/mcp) | 外部 MCP 配置解析、连接生命周期与工具适配 |
| [`src/iris/command`](../../src/iris/command) | Native / Docker 命令服务、期限与两阶段停止排空 |
| [`src/iris/sandbox`](../../src/iris/sandbox) | 本地 Docker 引擎、容器挂载、资源限额与镜像快照 |
| [`src/iris/skill`](../../src/iris/skill) | 项目级 `SKILL.md` 发现、只读目录与按需加载工具 |
| [`src/iris/hooks`](../../src/iris/hooks) | 固定 run/tool 事件声明、Python 与命令脚本派发 |
| [`src/iris/decision`](../../src/iris/decision) | 可选批量 Choice/Boolean/Score 判断接口（工具发现与记忆召回接点） |
| [`src/iris/memory`](../../src/iris/memory) | 长期知识 SQLite、Markdown 投影、概览、Search/Fetch 与 Episode → Observation → Item 生成 |
| [`src/iris/evolution`](../../src/iris/evolution) | 项目经验 Skill 沉淀与显式开放目标的有限修订 |
| [`src/iris/goal`](../../src/iris/goal) | 跨 Run 持久目标、报告结算与 `GoalDriver` 自动推进 |
| [`src/iris/todo`](../../src/iris/todo) | 会话 Markdown 清单解析与每步只读上下文投影 |

### 4. 宿主适配与支撑设施

| 包 | 职责 |
| --- | --- |
| [`src/iris/cli`](../../src/iris/cli) | `iris chat` 终端宿主，封装 `SessionManager` 与流式输出 |
| [`src/iris/streaming`](../../src/iris/streaming) | 进程内 `LiveStreamBroker`、`StreamingGateway` 与 SSE/WebSocket 传输帧 |
| [`src/iris/observability`](../../src/iris/observability) | 可选 OpenTelemetry trace 与 OTLP HTTP 导出 |
| [`src/iris/speech`](../../src/iris/speech) | PCM 流式语音转录（Doubao ASR / DashScope FunASR） |
| [`src/iris/exceptions`](../../src/iris/exceptions) | 领域异常层次与 runtime source/code 映射 |
| [`src/iris/utils`](../../src/iris/utils) | 模板渲染、图片缩放缓存、原子文件写入与后台 IO 工具 |

## 核心设计原则与 ADR

关键架构取舍记录在架构决策记录（ADR）中：

- [ADR-0001：Runner、Runtime 与 Store 三层分离](adr/0001-runner-runtime-store-split.md)
- [ADR-0002：工具 Claim 故障恢复采用 Fail-Closed（`outcome_unknown`）](adr/0002-fail-closed-tool-claim-recovery.md)
- [ADR-0003：信任边界一次性校验与单一契约演进](adr/0003-boundary-only-validation.md)
- [ADR-0004：按访问模式拆分本地存储而非强行合一](adr/0004-local-first-multi-store.md)

## 深入专题

- [运行生命周期、人工交互与恢复](lifecycle-and-recovery.md)
- [上下文工程机制](context-engineering.md)
- [工具执行、委派与扩展点边界](tools-and-extensions.md)
- [长期记忆、项目经验与目标清单](memory-and-evolution.md)
