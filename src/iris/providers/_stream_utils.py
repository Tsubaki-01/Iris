"""两种协议共用的分包事件、用量、终态和流关闭。"""
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from .. import exceptions as exc
from .. import message as msg
from ..exceptions import IrisProviderError, IrisProviderStreamProtocolError
from ..message import ModelResponseFailed, ModelStreamEvent, ModelStreamScope, ProviderStreamError
from ._usage import known_usage

type Payload = Mapping[str, Any]
type BlockKey = tuple[int, str, int]
@dataclass(slots=True)
class Block:
    """按首次出现顺序保存块标识和增量快照。"""
    ref: msg.ModelBlockRef
    snapshot: str = ""
    name: str = ""
    completed: bool = False

class StreamAccumulator(ABC):
    """逐包发布事件，失败时只结算已经对外可见的输出。"""
    def __init__(self, *, scope: ModelStreamScope, as_mapping: Callable[[Any], Payload]) -> None:
        self.scope = scope
        self.mapping = as_mapping
        self.response_id = f"{scope.model_stream_id}:response:{scope.attempt}"
        self.blocks: dict[BlockKey, Block] = {}
        self._sequence = 0
        self._semantic = self.terminal_emitted = False
        self._pending: list[ModelStreamEvent] = []
    def _emit(self, event: type[ModelStreamEvent], **fields: Any) -> None:
        self._pending.append(event(scope=self.scope, occurred_at=datetime.now(UTC),
                                   sequence=self._sequence + len(self._pending) + 1, **fields))
    def _publish(self) -> tuple[ModelStreamEvent, ...]:
        events, self._pending = tuple(self._pending), []
        self._sequence += len(events)
        self._semantic |= any(isinstance(e, msg.ModelBlockDelta) for e in events)
        return events
    def feed(self, raw: Any) -> tuple[ModelStreamEvent, ...]:
        """一包内的所有字段校验成功后才交付事件。"""
        if self.terminal_emitted:
            raise IrisProviderStreamProtocolError("provider terminal 后仍收到事件")
        self._consume(self.mapping(raw))
        return self._publish()
    @abstractmethod
    def _consume(self, event: Payload) -> None: ...
    def _start(self) -> None:
        if not self._sequence:
            self._emit(msg.ModelResponseStarted, response_id=self.response_id)
    def _block(self, key: BlockKey, kind: str, block_id: str, call_id: str | None = None) -> Block:
        if key not in self.blocks:
            ref = msg.ModelBlockRef(index=len(self.blocks), block_id=block_id,
                                    kind=kind, tool_call_id=call_id)
            self.blocks[key] = Block(ref)
            self._emit(msg.ModelBlockStarted, block=ref)
        return self.blocks[key]

    def _append(self, block: Block, channel: str, value: str) -> None:
        if not value:
            return
        if block.completed:
            raise IrisProviderStreamProtocolError("已完成内容块后仍收到增量")
        if channel == "tool_name":
            block.name += value
            snapshot = block.name
        else:
            block.snapshot += value
            snapshot = block.snapshot
        self._emit(msg.ModelBlockDelta, block=block.ref, channel=channel,
                   delta=value, snapshot=snapshot)
    def _close(self, block: Block) -> None:
        if not block.completed:
            block.completed = True
            self._emit(msg.ModelBlockCompleted, block=block.ref)
    def _complete(self, response: msg.LLMResponse) -> None:
        usage = msg.ModelUsageSnapshot(**known_usage(response), complete=True)
        self._emit(msg.ModelUsageUpdated, usage=usage)
        self._emit(msg.ModelResponseCompleted, response=response,
                   semantic_output_emitted=self._semantic)
        self.terminal_emitted = True
    @abstractmethod
    def finish(self) -> tuple[ModelStreamEvent, ...]:
        """按所选协议处理 EOF。"""
    def _failure_usage(self, error: IrisProviderError) -> msg.ModelUsageSnapshot | None:
        usage = error.context.get("usage")
        return msg.ModelUsageSnapshot(**usage, complete=True) if usage is not None else None
    def failure_events(self, error: IrisProviderError) -> tuple[ModelStreamEvent, ...]:
        """丢弃失败包，按序交付已知用量和唯一失败终态。"""
        self._pending.clear()
        if (usage := self._failure_usage(error)) is not None:
            self._emit(msg.ModelUsageUpdated, usage=usage)
        self._emit(ModelResponseFailed, error=safe_provider_error(error),
                   semantic_output_emitted=self._semantic)
        self.terminal_emitted = True
        return self._publish()

_logger = logging.getLogger(__name__)

async def close_raw_stream(raw_stream: AsyncIterator[Any]) -> None:
    """关闭支持 aclose 的底层流，不覆盖当前取消或原始失败。"""
    close = getattr(raw_stream, "aclose", None)
    if callable(close):
        try:
            await close()
        except Exception:
            _logger.warning("关闭 provider raw stream 失败", exc_info=True)

def safe_provider_error(error: IrisProviderError) -> ProviderStreamError:
    """将两种协议的失败原因与网络异常投影为统一公开错误。"""
    if isinstance(error, exc.IrisProviderStreamInterruptedError):
        message = "provider stream在合法终态前结束"
    elif isinstance(error, IrisProviderStreamProtocolError):
        message = "provider stream响应协议无效"
    elif error.context.get("status"):
        reason = error.context.get("reason") or error.message
        message = f"Provider {error.context['status']}: {reason}"
    else:
        message = "provider stream调用失败"
    retryable = isinstance(error, (exc.IrisAPIConnectionError, exc.IrisRateLimitExceededError))
    return ProviderStreamError(code=error.runtime_code, message=message, retryable=retryable)

def failed_before_start(*, scope: ModelStreamScope,
                        error: IrisProviderError) -> ModelResponseFailed:
    """在尚未收到协议事件时构造两种协议共用的失败终态。"""
    return ModelResponseFailed(scope=scope, sequence=1, occurred_at=datetime.now(UTC),
                               error=safe_provider_error(error), semantic_output_emitted=False)
