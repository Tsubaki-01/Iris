# 图片、语音、流式宿主与观测

本指南说明如何向 Agent 提交多模态图片、接入流式语音转录、将实时输出接入 Web/桌面界面，以及导出 OpenTelemetry trace。精确接口查[媒体、流式与观测参考](../reference/media-and-streaming.md)。

## 1. 提交图片输入（Python SDK）

`iris chat` 当前仅处理文本；图片输入通过 Python SDK 先导入缓存、再以 typed `ImageBlock` 提交（支持静态 PNG / JPEG / WebP，模型需支持所选协议的视觉输入）：

```python
import asyncio
from pathlib import Path

from iris import init_config
from iris.harness import AgentRunner
from iris.lifecycle import AgentRunRequest
from iris.message import TextBlock


async def main() -> None:
    init_config()
    runner = AgentRunner.from_config_path("agent.yaml")
    try:
        image = await runner.import_image(
            Path("photo.png").resolve(), session_id="image-demo", name="示例图片"
        )
        result = await runner.start(
            AgentRunRequest(
                session_id="image-demo",
                input=[TextBlock(text="描述图片中的主要信息。"), image],
            )
        )
        if result.assistant_message is not None:
            print(result.assistant_message.text)
    finally:
        await runner.aclose()


asyncio.run(main())
```

图片保存在 workspace 的 `.iris/image-cache/`，数据库仅保存引用；跨进程恢复或历史分支时须同时保留数据库与图片缓存。也可直接运行仓库示例 `uv run python -m examples.image.basic --image photo.png`。

## 2. 接入流式语音转录（ASR）

Iris 提供 Doubao ASR（`doubao_asr`）与 DashScope FunASR（`dashscope_funasr`）适配，输入为 16 kHz / 16-bit LE / 单声道原始 PCM 流，凭据与主模型 key 独立：

```powershell
$env:IRIS_PROVIDER_API_KEYS__DOUBAO_ASR = "替换为语音服务专属 key"
uv run python examples/audio/transcribe_stream.py --config examples/audio/doubao.yaml --audio sample.wav
# 追加 --submit 可在识别完成后自动将最终文本提交给 Agent
```

每个 `TranscriptionEvent(text, is_final)` 的 `text` 为当前整段全文，UI 应替换而非拼接；提前退出时使用 `contextlib.aclosing()` 关闭音频源与转录流。

## 3. 将运行过程接入流式宿主（Broker / Gateway / SSE / WebSocket）

自定义 Web 或桌面应用通过 `LiveStreamBroker` + `StreamingGateway` 统一消费实时增量与持久事件：

```python
import asyncio

from iris import init_config
from iris.harness import AgentRunner, SessionManager
from iris.streaming import (
    LiveEnvelope,
    LiveStreamBroker,
    StreamingGateway,
    SubmitAccepted,
    SubmitCommand,
    SubscribeCommand,
)


async def main() -> None:
    init_config()
    broker = LiveStreamBroker(replay_capacity_per_scope=256, subscription_capacity=256)
    runner = AgentRunner.from_config_path("agent.yaml", live_publisher=broker)
    manager = SessionManager(
        runner, "stream-demo", submission_publisher=broker, observation_mode="broker_only"
    )
    gateway = StreamingGateway(
        runner=runner, manager=manager, broker=broker, session_id="stream-demo", durable_page_size=64
    )
    sub = gateway.subscribe(
        SubscribeCommand(request_id="watch", scope="session_tree", scope_id="stream-demo")
    )
    try:
        receipt = await gateway.handle(SubmitCommand(request_id="req-1", input="介绍 Python 异步迭代器。"))
        assert isinstance(receipt, SubmitAccepted)
        run_id = receipt.receipt.run_id
        async for item in sub:
            if isinstance(item, LiveEnvelope) and item.run_id == run_id and item.kind == "run.terminal":
                break
        result = runner.get_result(run_id)
        if result and result.assistant_message:
            print(result.assistant_message.text)
    finally:
        await sub.aclose()
        await manager.close(cancel_run=True)
        await runner.aclose()
        broker.close()


asyncio.run(main())
```

- **界面渲染规则**：Broker 可能合并同通道的待交付 `model.block.delta`，前端须按 `(run_id, model_stream_id, block_id, channel)` 使用 payload 中的 **`snapshot`** 替换当前展示文本，切勿仅累加 `delta`。
- **观察子 Agent**：订阅 `scope="session_tree"` 可同时接收 root 与 child 实时事件（child 携带 `RunLineage`）。
- **传输适配与断线恢复**：SSE 使用 `SSEAdapter(heartbeat_interval_s=15).stream(sub)`，WebSocket 使用 `WebSocketAdapter(gateway=gateway).serve(receive, send)`。收到 `replay.gap` 后先按已知 `run_id` 与 `durable_sequence` 调用 `SyncCommand` / `SnapshotCommand` 补齐权威状态，再重新订阅 live 流。

## 4. 启用 OpenTelemetry 观测

安装可选导出依赖并配置 OTLP HTTP/protobuf endpoint：

```powershell
uv sync --extra observability
$env:IRIS_OBSERVABILITY__TRACES_ENDPOINT = "http://127.0.0.1:4318/v1/traces"
$env:IRIS_OBSERVABILITY__SERVICE_NAME = "iris-local"
```

在 `agent.yaml` 中开启采集（正文采集默认关闭）：

```yaml
observability:
  enabled: true
  capture_content: false
  max_content_chars: 65536
```

已有 OTel 基础设施的宿主可构造 `Observability.from_config(capture_config, export_config, tracer_provider=...)` 并传入 `AgentRunner.from_config*(..., observability=...)`。离线确定性演示见 [examples/observability/README.md](../../examples/observability/README.md)。
