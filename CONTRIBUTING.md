# Contributing to Iris

感谢参与 Iris 开发！贡献既可以是新增/修复功能、完善测试，也可以是改进文档与可运行示例。动手修改前，请先通过[架构总览](docs/architecture/overview.md)定位目标能力的职责边界。

## 1. 本地开发环境

需要 **Python 3.12+** 与 [`uv`](https://docs.astral.sh/uv/)：

```shell
git clone https://github.com/Tsubaki-01/Iris.git
cd Iris
uv sync
```

按需安装可选依赖：

- Docker 命令沙箱：`uv sync --extra sandbox`
- OpenTelemetry 导出：`uv sync --extra observability`
- Inspect AI 评测接入：`uv sync --group eval`
- Harbor 宿主评测环境：`uv sync --project evals`（详见 [evals/README.md](evals/README.md)）

新增依赖统一使用 `uv add`，并同步提交 `pyproject.toml` 与 `uv.lock`。

## 2. 开发与架构原则

- **先查扩展点再改内核**：业务动作优先通过工具、MCP、`ContextSource`、Skill、Hook 或 `ToolMiddleware` 扩展，见[工具与扩展点架构](docs/architecture/tools-and-extensions.md)。
- **信任边界一次性校验**：原始外部输入（YAML、LLM 参数、provider 响应、SQLite 读取）在入口完整校验；进入内部 typed 领域层后直接消费，不重复写防御性探测或旧接口兼容层（详见 [ADR-0003](docs/architecture/adr/0003-boundary-only-validation.md)）。
- **绝不弱化安全与一致性边界**：保留权限评估、workspace 路径限制、activation fence、CAS/revision、工具 claim/recovery 与执行前权限刷新。
- **代码规范**：
  - 完整参数与返回值类型注解。
  - 项目内部模块统一使用相对导入（`.` / `..`）。
  - 公开模块、类与方法提供中文 Google Style docstring（`Args:` / `Returns:` / `Raises:` 保留英文）。
  - 日志使用标准库 `logging`，业务异常使用 `src/iris/exceptions/` 对应领域异常。

## 3. 测试与质量检查

优先运行覆盖改动的精准测试，提交前检查代码规范与类型：

```shell
# 运行受影响的测试套件
uv run pytest tests/harness/test_session_history.py

# Lint 与类型检查
uv run ruff check src/iris/harness
uv run mypy src/iris/harness
```

按修改领域快速定位测试目录：

| 修改区域 | 测试路径 |
| --- | --- |
| 配置与路由 | `tests/agents/`、`tests/providers/` |
| 上下文与压缩 | `tests/context/`、`tests/runtime/` |
| 运行与会话控制 | `tests/harness/`、`tests/hitl/` |
| 持久化存储 | `tests/store/`（共享契约测试 `test_lifecycle_store_contract.py`） |
| 工具、MCP、命令与 Skill | `tests/tools/`、`tests/mcp/`、`tests/command/`、`tests/skill/`、`tests/hooks/` |
| 记忆、Evolution、Goal、Todo | `tests/memory/`、`tests/evolution/`、`tests/goal/`、`tests/todo/` |
| 流式、观测、语音与 CLI | `tests/streaming/`、`tests/observability/`、`tests/speech/`、`tests/cli/` |
| 评测接入 | `tests/evals/`（Inspect 用 `uv run --group eval pytest tests/evals/inspect/test_solver.py`） |

## 4. 文档维护与官网同步

- `docs/` 是面向用户与贡献者的唯一权威文档来源，遵循 Diataxis 四象限：`getting-started/`（教程）、`guides/`（指南）、`architecture/`（原理与 ADR）、`reference/`（精确参考）。
- 接口、默认值或行为变更时，在同一 PR 中同步受影响的参考页与指南页。
- 官网 [iris-web](https://github.com/Tsubaki-01/iris-web) 直接读取 `docs/navigation.json` 与 `docs/getting-started/quickstart.md` 中的具名 `iris-web:*` 代码区域：增删或重命名文档页时必须同步更新 `docs/navigation.json`，并保留 `quickstart.md` 中的代码标记。

## 5. 分支与提交规范

按任务目的选择语义化分支前缀（如 `feat/...`、`fix/...`、`refactor/...`、`docs/...`）。提交信息使用 `subject + body`：

```text
「feat」(Harness): 支持从终态 Run 创建会话分支

- 新增 SessionHistory.fork() 与截点分页查询
- 在内存与 SQLite 存储实现原子历史复制
- 补充契约测试与会话管理指南
```

- `type` 与 `Scope` 使用英文，`Scope` 首字母大写；正文使用 `- ` 分点说明。
- 提 PR 时请勾选 [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) 中的检查项。
