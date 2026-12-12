# 消息、媒体、流式宿主与观测参考

本页集中维护消息模型、Provider 协议、图片/语音接口、流式 Broker/Gateway/传输适配以及 OpenTelemetry 观测的精确契约。使用示例见[媒体、流式与观测指南](../guides/media-streaming-observability.md)。

## 1. 消息与模型协议（`iris.message` / `iris.providers`）

### 消息与内容块

| 类型 | 核心字段 |
| --- | --- |
| `Msg` | `role: Role`（`SYSTEM/USER/ASSISTANT/TOOL`）、`content: str \| list[ContentBlock]`、`sender`、`timestamp`、`metadata`；工厂 `Msg.system/user/assistant/tool_result` |
| `TextBlock` / `ImageBlock` | `text` / `original: ImageFileRef`、`model: ImageFileRef`、`name`（构成 `DataBlock`） |
| `ToolUseBlock` / `ToolResultBlock` | `id/name/input` / `tool_use_id/content/is_error/name/metadata` |
| `LLMRequest` | `model`、`messages`、`tools: list[ToolSpec]`、`temperature`、`top_p`、`max_tokens`、`tool_choice`、`response_format`、`stream`、`timeout`、`provider_options`、`metadata` |
| `LLMResponse` | `provider`、`id`、`model`、`content`、`finish_reason`、token 用量、`reasoning`、`metadata` |

### Provider 工厂与流式事件

- 工厂：`parse_model_route(model)`、`create_provider_client(model, *, api_style="responses", api_key=None, base_url=None, timeout=None, headers=None) -> ProviderClient`。
- 协议方法：`estimate_input_tokens(request) -> int`、`await complete(request) -> LLMResponse`（要求 `stream=False`）、`stream(request) -> AsyncIterator[ModelStreamEvent]`（要求 `stream=True`）。
- **`ModelStreamEvent` 种类**：`response.started`、`block.started`、`block.delta`（channel 为 `text/thinking/tool_name/tool_arguments`，携带 `delta` 与 `snapshot`）、`block.completed`、`usage.updated`、`response.completed`、`response.failed`、`response.cancelled`。

## 2. 图片与语音转录（ASR）

- **图片导入**：`await runner.import_image(source: Path | bytes, *, session_id: str, name: str | None = None) -> ImageBlock`。支持静态 PNG/JPEG/WebP；保留原图并按最长边 2000px、3.75 MiB 上限准备模型副本，不满足时抛 `IrisImageError`。
- **语音转录（`iris.speech`）**：YAML `speech: { enabled: false, adapter: "doubao_asr" | "dashscope_funasr", endpoint, model }`；独立凭据 `IRIS_PROVIDER_API_KEYS__<ADAPTER>`。
- SDK：`create_speech_client(config, *, api_key=None) -> SpeechClient | None`、`SpeechClient(adapter).stream(audio: AsyncIterable[bytes]) -> AsyncIterator[TranscriptionEvent]`（输入 16 kHz / 16-bit LE / 单声道原始 PCM，2 字节对齐；输出 `TranscriptionEvent(text, is_final)`）。

## 3. 流式宿主（`iris.streaming`）

### `LiveStreamBroker` 与 `StreamingGateway`

- `LiveStreamBroker(*, replay_capacity_per_scope: int, subscription_capacity: int, max_replay_scopes: int = 256)`：单 event loop 进程内有界发布订阅，支持 `run`、`session`、`session_tree`（含 child 与 `RunLineage`）、`resource`（维护状态）四种 scope。
- `StreamingGateway(*, runner, manager, broker, session_id, durable_page_size: int, allow_thinking=False, allow_tool_arguments=False)`：绑定单会话，提供 `subscribe(SubscribeCommand)`、`await handle(GatewayCommand) -> CommandReceipt`、`durable_sync(cursors)`、`durable_snapshot(run_ids)`。

| Gateway 命令（`kind`） | 关键字段 | 成功回执 |
| --- | --- | --- |
| `subscribe` | `scope`、`scope_id`、`cursor`、`durable_cursors` | `SubscribeAccepted`（Python `subscribe()` 直接返回迭代器） |
| `submit` | 非空文本 `input`、`mode`、`options` | `SubmitAccepted(receipt)` |
| `resume` | `interaction_id`、typed `response` | `ResumeAccepted(receipt)` |
| `cancel` | `reason` | `CancelAccepted(run)` |
| `sync` / `snapshot` | `cursors` / `run_ids` | `SyncAccepted` / `SnapshotAccepted` |

- 常见 `LiveEnvelope.kind`：`model.response.started/completed/failed/cancelled`、`model.block.delta`（可合并/丢弃普通 partial，消费 `snapshot`）、`run.started/terminal`、`interaction.suspended/resolved`、`submission.pending/delivered/failed`、`goal.changed`、`session.control.changed`、`subagent.linked`、`configuration.applied`、`source.adopted`、`context.preparation`、`maintenance.changed`。
- 同步与缺口：`ReplayGap`（`replay.gap`）、`SubscriptionTerminal`（`subscription.terminal`）、`DurableSyncItem`（`sync.page`）。
- 传输适配：`SSEAdapter(*, heartbeat_interval_s).stream(subscription)`（`Last-Event-ID` 用 `encode_live_cursor` / `decode_live_cursor`）；`WebSocketAdapter(*, gateway).serve(receive, send)`（首帧须为 `subscribe/sync/snapshot`）。断线仅关闭订阅，不取消 Run。

## 4. 观测配置与 SDK（`iris.observability`）

- **Agent YAML `observability`**：`enabled=false`、`capture_content=false`、`max_content_chars=65536`。
- **进程 `Config.observability`**：`traces_endpoint`（OTLP HTTP/protobuf）、`headers={}`、`service_name="iris"`、`timeout_seconds=5.0`（环境变量 `IRIS_OBSERVABILITY__*`）。
- **SDK**：`Observability.from_config(capture_config, export_config, *, tracer_provider=None) -> Observability`、`await observability.aclose()`、`iris.observability.provider.observe_provider(provider, observability)`。
- 自建 SDK 随 Runner 关闭，借用 `tracer_provider` 由宿主负责关闭；模型 span 关联 `iris.context.preparation_id`、`iris.configuration.snapshot_id` 与 `iris.model_stream.id`。

源码入口：[message/message.py](../../src/iris/message/message.py)、[providers/protocols.py](../../src/iris/providers/protocols.py)、[speech/factory.py](../../src/iris/speech/factory.py)、[streaming/gateway.py](../../src/iris/streaming/gateway.py)、[observability/service.py](../../src/iris/observability/service.py)。
