# Iris 文档

Iris 是面向 Python 开发者的本地优先 Agent Kit：用 YAML 声明模型、上下文、权限与工具，通过 `iris chat` 或 Python SDK 运行与集成。

本文档按 **Diataxis** 四个象限组织，帮助不同阶段的读者直达所需内容：

## 1. 开始使用（教程）

适合首次接触 Iris，按顺序跑通第一条完整链路：

1. [快速开始](getting-started/quickstart.md)：3 分钟启动 `iris chat`，开启文件读取与 SQLite 持久化。
2. [核心概念](getting-started/concepts.md)：理解 Session、Run、Activation、上下文与工具/Skill/子 Agent 边界。
3. [接入 Python 应用](getting-started/python-sdk.md)：复用同一 YAML，以 Python 宿主控制运行与资源关闭。

## 2. 使用指南（按任务查阅）

面向具体工程场景的操作手册：

| 目标任务 | 指南 |
| --- | --- |
| 模型路由、结构化 `context.yaml`、模板 scaffold | [配置 Agent](guides/configuration.md) |
| Python 工具、MCP 服务、联网检索、Native/Docker 命令 | [工具、MCP 与命令执行](guides/tools-and-mcp.md) |
| 多轮会话、Steer/Follow-up、分支、HITL、崩溃恢复与环境快照 | [会话管理、人工交互与恢复](guides/sessions-and-hitl.md) |
| 静态背景、每步动态快照、工作记忆、预算压缩与回读 | [上下文管理与预算控制](guides/context-management.md) |
| 复用 `SKILL.md` 方法与委派子 Agent | [Skill 与子 Agent 委派](guides/skills-and-delegation.md) |
| 长期记忆、项目经验修订、Goal 与 Todo 清单 | [长期记忆、项目经验与目标清单](guides/memory-and-goals.md) |
| 图片输入、语音 ASR、SSE/WebSocket 流式宿主与 OTel 观测 | [图片、语音、流式宿主与观测](guides/media-streaming-observability.md) |
| Hook、ToolMiddleware、Observer 与 Decision 后端 | [扩展点指南](guides/extensions.md) |
| 配置、恢复、Docker、记忆与观测排错 | [常见问题排查](guides/troubleshooting.md) |

## 3. 架构与决策（理解原理）

深入 Iris 的核心分层、状态机与设计取舍：

- [架构总览与源码地图](architecture/overview.md)
- [运行生命周期、人工交互与恢复](architecture/lifecycle-and-recovery.md)
- [上下文工程机制](architecture/context-engineering.md)
- [工具执行、委派与扩展点边界](architecture/tools-and-extensions.md)
- [长期记忆、项目经验与目标清单](architecture/memory-and-evolution.md)
- **架构决策记录（ADR）**：
  - [ADR-0001：Runner、Runtime 与 Store 三层分离](architecture/adr/0001-runner-runtime-store-split.md)
  - [ADR-0002：工具 Claim 故障恢复采用 Fail-Closed](architecture/adr/0002-fail-closed-tool-claim-recovery.md)
  - [ADR-0003：信任边界一次性校验与单一契约演进](architecture/adr/0003-boundary-only-validation.md)
  - [ADR-0004：按访问模式拆分本地存储](architecture/adr/0004-local-first-multi-store.md)

## 4. 参考手册（精确契约）

随时查阅配置项、默认值、公开 SDK 签名与命令行参数：

- [配置参考](reference/configuration.md)
- [运行、会话与持久化 SDK](reference/sdk.md)
- [工具与扩展参考](reference/tools.md)
- [Context、压缩与项目模板](reference/context.md)
- [记忆、经验、Goal 与 Todo](reference/memory-and-goals.md)
- [消息、媒体、流式与观测](reference/media-and-streaming.md)
- [CLI 参考](reference/cli.md)

## 参与贡献

开发环境、测试命令、提交规范与文档同步说明见仓库根目录 [CONTRIBUTING.md](../CONTRIBUTING.md)。
