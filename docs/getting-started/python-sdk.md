# 接入 Python 应用

沿用[快速开始](quickstart.md)的 `agent.yaml` 与凭据，本页演示如何用 Python 代码作为宿主驱动 Agent。完整接口查[运行 SDK 参考](../reference/sdk.md)。

## 1. 最小完整调用

在 `agent.yaml` 同目录新建 `run_agent.py`：

```python
"""用 Python 宿主完成一次 Iris 调用。"""

import asyncio

from iris import init_config
from iris.harness import AgentRunner
from iris.lifecycle import AgentRunRequest


async def main() -> None:
    init_config()  # 使用 dotenv 时传 init_config(env_file=".env.local")
    runner = AgentRunner.from_config_path("agent.yaml")
    try:
        result = await runner.start(
            AgentRunRequest(
                input="请解释 Python 异步迭代器适合什么场景。",
                session_id="sdk-demo",
            )
        )
        print("运行阶段：", result.run.phase.value)
        print("停止原因：", result.run.stop_reason)
        if result.assistant_message is not None:
            print(result.assistant_message.text)
        if result.pending_interaction is not None:
            print("等待人工输入：", result.pending_interaction)
        if result.error is not None:
            print("运行错误：", result.error.message)
    finally:
        await runner.aclose()


if __name__ == "__main__":
    asyncio.run(main())
```

运行：

```powershell
uv run python run_agent.py
```

关键要点：

- **`init_config()`**：每个进程初始化一次全局配置与凭据。
- **检查 `RunResult`**：`start()` 返回不代表任务必然成功——Run 可能处于 `waiting`（等待人工输入），也可能因错误、取消或步数上限终止。
- **资源所有权**：始终在 `finally` 中调用 `await runner.aclose()` 释放 Runner 自有资源；长期服务应复用同一个 `AgentRunner` 实例。

## 2. 多轮对话与并发输入

- **顺序多轮**：连续调用 `runner.start()` 并复用相同 `session_id` 即可接续会话历史。
- **执行中接收新输入**：当 UI 允许在模型运行期间继续发送消息、中断或处理人工回复时，使用 `SessionManager`（见[会话管理、人工交互与恢复](../guides/sessions-and-hitl.md)）。

## 3. 配置与宿主代码的分工

| 适合放进 `agent.yaml` | 适合由 Python 宿主提供 |
| --- | --- |
| 模型路由、系统指令、工具、workspace、持久化后端 | 用户输入、UI 渲染、进程启停与 `aclose()` |
| Skill、记忆、Evolution、Goal、Todo 等开关 | 共享 `MaintenanceCoordinator` 与自定义 `LifecycleStore` |
| 静态 `context.yaml` 与声明式 Hook/Middleware | 每步动态 `ContextSource`、流式 `LiveStreamBroker` 与自定义 provider |

已有类型化 `AgentConfig` 时可调用 `AgentRunner.from_config(config, config_path=...)` 保留相对路径基准。

## 下一步

- [会话管理、人工交互与恢复](../guides/sessions-and-hitl.md)
- [上下文管理与预算控制](../guides/context-management.md)
- [图片、语音、流式宿主与观测](../guides/media-streaming-observability.md)
- [运行 SDK 参考](../reference/sdk.md)
