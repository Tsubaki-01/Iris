# 工具、MCP 与命令执行

本指南覆盖四类能力接入：自定义 Python 工具、外部 MCP 服务、内置网页检索，以及 Native / Docker 命令与 Python 代码执行。完整参数与权限契约见[工具与扩展参考](../reference/tools.md)。

## 1. 编写并注册 Python 工具

使用 `@tool` 装饰普通 Python 函数，参数类型注解决定 JSON Schema，Google Style docstring 的 `Args:` 提供字段描述。以下脚本无需模型凭据即可本地验证：

```python
"""无需模型服务的工具 schema 与执行示例。"""

import asyncio
from pathlib import Path

from iris.message import ToolUseBlock
from iris.tools import ToolExecutionContext, ToolExecutor, ToolRegistry, tool


@tool(group="math")
def add(left: int, right: int) -> int:
    """计算两个整数的和。

    Args:
        left: 左侧整数。
        right: 右侧整数。

    Returns:
        两个整数之和。
    """
    return left + right


async def main() -> None:
    registry = ToolRegistry()
    registered = registry.register_function(add)
    print(registered.input_schema)
    result = await ToolExecutor(registry).execute_one(
        ToolUseBlock(id="sum-1", name="add", input={"left": 2, "right": 3}),
        ToolExecutionContext(workspace_root=Path.cwd()),
    )
    print(result.model_content)


if __name__ == "__main__":
    asyncio.run(main())
```

在 `agent.yaml` 中以 `module:symbol` 形式挂载（或通过 `tools.python.registrars` 传入接收 `ToolRegistry` 的同步装配函数）：

```yaml
tools:
  python:
    functions:
      - tool_demo:add
```

- **宿主绑定参数**：凭据、客户端等不应暴露给模型的参数通过 `preset_kwargs` 绑定。
- **何时继承 `BaseTool`**：需要访问 `workspace_root`、`session_id`、取消信号，或返回多模态块/`ToolArtifact` 时继承 `BaseTool`，在 `validate_input()` 中使用 Pydantic 模型解析输入。
- **长结果与发布产物**：超长模型正文自动外置到 `.iris/tool-results/` 并返回预览；生成文件可通过内置 `file.publish` 复制不可变发布副本。
- **工具数量较多时**：为专业工具标注 `@tool(deferred=True)` 并在 YAML 中启用 `context_policy.deferred_tools: true`，由模型先调用 `tool_search` 按需披露 schema。

## 2. 接入外部 MCP 服务

仓库内置免凭据本地 STDIO 示例服务 [examples/mcp/server.py](../../examples/mcp/server.py)，配置好模型凭据后可直接运行：

```shell
uv run iris chat examples/mcp/agent.yaml
```

在 `agent.yaml` 中引用 JSON / JSONC / TOML 格式的 MCP 配置（路径相对 `agent.yaml`）：

```yaml
mcp:
  path: mcp.json
  overrides:
    local:
      trust_annotations: true
```

```json
{
  "mcpServers": {
    "local": {
      "command": "python",
      "args": ["server.py"],
      "cwd": "."
    }
  }
}
```

- **默认安全策略**：`trust_annotations` 默认为 `false`；仅当显式信任且服务端声明只读时才自动放行，否则走人工确认。
- **生命周期**：Python 宿主可显式调用 `await runner.aprepare()` 提前暴露 required 服务启动错误，并在退出时 `await runner.aclose()` 释放连接。
- **工具命名与产物**：模型工具名通常为 `mcp__<server>__<tool>`；原生 MCP 返回保存为 artifact，文本与支持的图片进入模型正文。

## 3. 启用内置网页检索（Tavily / DeepSeek）

内置 `web.search` 与 `web.fetch` 默认使用 Tavily（`IRIS_PROVIDER_API_KEYS__TAVILY`），也可切换 DeepSeek（`IRIS_PROVIDER_API_KEYS__DEEPSEEK`）：

```yaml
tools:
  web_provider: deepseek   # tavily（默认）或 deepseek
  builtin:
    - web.search
    - web.fetch
    - file.read
```

可直接运行仓库独立工具脚本或完整 Agent 示例：

```shell
# DeepSeek 检索与抓取
uv run python -m examples.web.tools --provider deepseek search "Python asyncio TaskGroup site:docs.python.org" --max-results 3
uv run python -m examples.web.tools --provider deepseek fetch "https://docs.python.org/3/library/asyncio-task.html"
uv run iris chat examples/web/deepseek.yaml

# Tavily 检索与抓取
uv run python -m examples.web.tools search "Python asyncio TaskGroup" --include-domains docs.python.org --max-results 3
uv run iris chat examples/web/agent.yaml
```

## 4. 运行 Shell 命令与 Python 代码（Native / Docker）

显式注册 `exec.command`（模型工具名 `exec_command`）或 `exec.python`（模型工具名 `run_python`）：

```yaml
tools:
  builtin:
    - file.read
    - file.write
    - exec.command
    - exec.python
permissions:
  workspace: workspace
  writes: allow
  execute: confirm       # 命令执行权限独立于文件写入
command:
  mode: native           # native 或 docker
  timeout_seconds: 15
```

- **无模型本地闭环示例**：执行 `uv run python -m examples.command.native`，通过脚本化 provider 驱动真实文件写入与 shell 命令。
- **无状态独立进程**：每次 `exec_command` / `run_python` 都是独立子进程，不跨调用保留 `cd`、环境变量或 Python 变量，且无交互 stdin/TTY；`run_python` 需通过 `print()` 输出结果。
- **可选本地 Docker 隔离**：安装 `sandbox` extra 并预构建镜像（Iris 不会自动 pull/build，也不会静默回退 Native）：

```shell
uv sync --extra sandbox
docker build --load -t iris-command:local .
uv run --extra sandbox python -m examples.command.docker --run-docker
```

同一 root Runner 下的所有 session 与 child 共享容器与 `/workspace` 挂载，默认 `network: none`。普通完成或 `WAITING` 保留容器环境，Run 异常退出时 harness 会先物理停止并排空旧调用再提交终态，`await runner.aclose()` 负责销毁容器。

## 下一步

- 了解工具并发、权限刷新与停止收据设计：[工具执行与扩展点架构](../architecture/tools-and-extensions.md)
- 查阅内置工具完整目录与 MCP/Command 参数：[工具与扩展参考](../reference/tools.md)
