# 快速开始

本教程带你 3 分钟内从源码启动第一个 Iris Agent，再逐步开启本地项目文件读取和 SQLite 会话持久化。

## 1. 准备环境

需要 **Python 3.12+**、[`uv`](https://docs.astral.sh/uv/) 以及一个可用的模型 API Key（以下示例使用 `deepseek/deepseek-flash`，更换其他服务商见[配置参考](../reference/configuration.md#3-模型与协议model)）：

<!-- iris-web:install:start -->
```powershell
git clone https://github.com/Tsubaki-01/Iris.git
cd Iris
uv sync
```
<!-- iris-web:install:end -->

在运行命令的终端中设置凭据（也可写入 `.env.local` 后通过 `--env-file .env.local` 加载，Iris 默认不自动读取 `.env`）：

```powershell
# PowerShell
$env:IRIS_PROVIDER_API_KEYS__DEEPSEEK = "替换为你的 API key"
```

```bash
# Bash / Zsh
export IRIS_PROVIDER_API_KEYS__DEEPSEEK="替换为你的 API key"
```

## 2. 创建并运行最小 Agent

在仓库根目录新建 `agent.yaml`：

<!-- iris-web:minimal-agent:start -->
```yaml
name: first-agent
model: deepseek/deepseek-flash
system: 你是一个中文助手。清楚说明依据，不编造项目文件内容。
```
<!-- iris-web:minimal-agent:end -->

启动终端交互：

<!-- iris-web:run:start -->
```powershell
uv run iris chat agent.yaml
```
<!-- iris-web:run:end -->

输入任意问题（如“用三句话解释 Python 上下文管理器”）即可开始对话；输入 `/help` 查看交互命令，`/exit` 退出。

> 模型默认使用 `responses` 协议；如所用服务仅支持 Chat Completions，展开 `model` 并设置 `api_style: chat_completions`（见[配置 Agent](../guides/configuration.md)）。

## 3. 开启只读文件工具

将 `agent.yaml` 更新为以下内容，允许 Agent 读取当前项目文件但禁止写入：

```yaml
name: project-reader
model: deepseek/deepseek-flash
system: |
  你是项目阅读助手。需要了解文件内容时先使用工具读取，
  回答时给出依据的文件路径，区分已读事实与推测。
tools:
  builtin:
    - file.list
    - file.read
    - file.grep
permissions:
  workspace: .
  writes: deny
```

重启 `uv run iris chat agent.yaml`，输入：

```text
读取 pyproject.toml，告诉我这个项目要求的 Python 版本和命令行入口。
```

Agent 将主动调用 `read_file` 并返回准确结果（Python `>=3.12` 与 `iris = "iris.cli:main"`）。

## 4. 启用 SQLite 会话持久化

默认使用进程内存储，退出即清空。在 `agent.yaml` 中添加：

```yaml
session:
  backend: sqlite
  path: .iris/session.db
```

使用固定 `--session-id` 启动即可在重启后继续同一会话：

```powershell
uv run iris chat agent.yaml --session-id project-reading
```

## 下一步

- 理解核心对象边界：[核心概念](concepts.md)
- 将同一份 YAML 嵌入自己的 Python 程序：[接入 Python 应用](python-sdk.md)
- 遇到环境或配置报错：[常见问题排查](../guides/troubleshooting.md)
