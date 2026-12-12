# CLI 参考

`iris` 当前提供单一子命令 `chat`，作为基于 `AgentRunner` 与 `SessionManager` 的终端交互宿主。

## 1. 启动参数

```text
iris chat AGENT_CONFIG [--session-id ID] [--max-steps N]
                       [--env-file PATH] [--no-tools]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `AGENT_CONFIG` | 必填 | Agent YAML 文件路径（相对当前目录） |
| `--session-id` | `"cli"` | 会话 ID（是否跨进程保留取决于 `session.backend`） |
| `--max-steps` | `20` | 每轮 logical Run 的最大模型步骤数 |
| `--env-file` | 不加载 | 显式指定 dotenv 凭据文件 |
| `--no-tools` | `false` | 禁用向模型提供工具 |

`iris` 不包含 `init`、`status`、`events` 或 `recover` 子命令；模板生成使用 Python `scaffold_template()`，跨进程状态管理使用 Python SDK 或仓库 `examples/lifecycle/` 脚本。

## 2. 会话交互命令

| 输入 | 行为 |
| --- | --- |
| 普通文本（空闲时） | 在当前 Session 启动新 Run |
| 普通文本（Run 执行中） | 作为 `steer` 排队，在安全边界进入当前 Run |
| `/follow-up <文本>` | 排入下一轮队列，当前 Run 到达终态后执行 |
| `/todo` | 只读查看当前会话的 Todo 清单与文件路径 |
| `/help` | 显示交互命令帮助 |
| `/exit` / `/quit` | 退出 `iris chat` |
| `Ctrl-C` | 请求中断当前 Run 并退出 |

出现权限确认或提问提示后，下一行输入直接作为该 Interaction 的 typed response，不作为普通消息或 steer。

## 3. Goal 命令（需 `goal.enabled: true`）

| 命令 | 行为 |
| --- | --- |
| `/goal <目标正文>` | 创建持久目标并开启本进程自动推进（正文以保留词开头时用 `/goal -- <正文>`） |
| `/goal status` | 查看目标状态、已用轮数与当前 Run |
| `/goal edit <新正文>` | 修改目标并暂停推进（形似参数时用 `/goal edit -- <正文>`） |
| `/goal edit --max-rounds N` | 调整总轮数上限（正整数） |
| `/goal pause` / `resume` | 暂停 / 恢复自动推进 |
| `/goal complete` / `clear` | 声明目标完成 / 清除当前目标选择 |

## 4. 输出与功能边界

- 终端实时打印模型文本增量，完成后不重复输出；发生上下文压缩时提示状态，不打印摘要全文。
- 终端输出仅供人工阅读，不是稳定 JSON API；程序集成请使用 [Python SDK](sdk.md)。
- `iris chat` 不包含图片发送、录音或语音播放界面，对应能力见[媒体、流式与观测参考](media-and-streaming.md)。

源码入口：[cli/main.py](../../src/iris/cli/main.py)、[cli/chat.py](../../src/iris/cli/chat.py)。
