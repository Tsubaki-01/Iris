# 扩展点指南：Hook、Middleware、Observer 与 Decision

根据介入时机与修改权限选择正确的扩展点（设计原理见[工具与扩展点架构](../architecture/tools-and-extensions.md)，完整接口见[工具与扩展参考](../reference/tools.md)）：

- **Hook**：在 `run.started`、`run.finished`、`tool.before`、`tool.after` 四个固定事件上拒绝工具调用或追加模型反馈。
- **ToolMiddleware**：包裹获准后的普通工具执行，实现计时、缓存短路或返回替换结果。
- **RunEventObserver**：只读消费已提交的 `RunEvent`，转发到日志或外部系统。
- **DecisionEvaluator**：为延迟工具发现或记忆召回接入可选的批量结构化判断后端（如 TypeSafe/Jev）。

## 1. 编写 Hook（Python / 命令脚本）

Python Hook 通过同步工厂返回异步 handler：

```python
from iris.hooks import HookEvent, HookHandler, HookResult, ToolAfterEvent, ToolAfterResult


def create_feedback(*, text: str) -> HookHandler:
    async def handle(event: HookEvent) -> HookResult:
        if isinstance(event, ToolAfterEvent):
            return ToolAfterResult(feedback=text)
        return None

    return handle
```

在 `agent.yaml` 中按顺序挂载（`tools` 填写模型调用名，如 `write_file`，而非 `file.write`）：

```yaml
hooks:
  - name: explain-result
    event: tool.after
    tools: [write_file]
    handler:
      type: python
      factory: my_ext:create_feedback
      options:
        text: 请向用户说明本次文件修改的影响。
```

也支持 `handler: { type: command, command: "..." }`：脚本通过 stdin 接收事件 JSON，stdout 输出单个 JSON 对象（`{}`、`{"deny_reason": "..."}` 或 `{"feedback": "..."}`），复用当前 Agent 的命令环境且无需向模型暴露 `exec_command`。

## 2. 编写 ToolMiddleware

```python
from time import perf_counter
from iris.tools import ToolCall, ToolMiddleware, ToolNext, ToolResult


class TimingMiddleware(ToolMiddleware):
    async def wrap_tool_call(self, call: ToolCall, call_next: ToolNext) -> ToolResult:
        started = perf_counter()
        result = await call_next()
        return result.model_copy(
            update={"stats": {**result.stats, "wrapped_seconds": perf_counter() - started}}
        )


def create_timing() -> ToolMiddleware:
    return TimingMiddleware()
```

```yaml
middleware:
  tools:
    - factory: my_ext:create_timing
```

- 每个包装器内至多调用一次 `call_next()`；不调用 `call_next()` 短路返回替代结果时，不触发 `tool.after` 也不计入熔断统计。
- 修改结果须返回新 `ToolResult`，不要原地修改下游对象。YAML 声明项排在 SDK 注入项之前，child 不自动继承父扩展。

## 3. 注册 RunEventObserver

实现 `async def on_event(self, event: RunEvent) -> None` 并通过 `AgentRunner.from_config_path(..., observers=[...])` 注入。Observer 在 Store 事务结算后按顺序接收已提交事件；超时或异常记录后继续，绝不回滚运行状态。

## 4. 接入 Decision 后端（可选）

在 `agent.yaml` 同目录创建 `decision.yaml`：

```yaml
tools:
  discovery: true     # 需要 context_policy.deferred_tools: true
memory:
  recall: false       # 开启后替代 memory_search 本地 FTS 排序
```

并在 `agent.yaml` 中引用 `decision: { path: decision.yaml }`，同时设置 `IRIS_PROVIDER_API_KEYS__TYPESAFE`（或向 Runner 注入自定义 `decision_client`）。Decision 调用失败时显式返回工具错误，**不会**静默回退到本地检索。
