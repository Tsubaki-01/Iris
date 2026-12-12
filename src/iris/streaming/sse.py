"""SSE 事件编码、回放游标和空闲心跳。"""

import asyncio
import math
from collections.abc import AsyncIterator

from .gateway import GatewaySubscription
from .models import GatewayStreamItem, LiveCursor, LiveEnvelope


def encode_live_cursor(cursor: LiveCursor) -> str:
    """将实时游标编码为单行 JSON。"""
    return cursor.model_dump_json()

def decode_live_cursor(value: str) -> LiveCursor:
    """读取并校验请求头中的实时游标。"""
    if "\r" in value or "\n" in value:
        raise ValueError("live cursor 必须是 single-line JSON")
    return LiveCursor.model_validate_json(value)

def _encode_item(item: GatewayStreamItem) -> bytes:
    prefix = ""
    if isinstance(item, LiveEnvelope):
        cursor = LiveCursor.model_construct(
            stream_epoch=item.stream_epoch, scope=item.scope, scope_id=item.scope_id,
            after_live_sequence=item.live_sequence,
        )
        prefix = f"id: {encode_live_cursor(cursor)}\n"
    return f"{prefix}event: {item.kind}\ndata: {item.model_dump_json()}\n\n".encode()

class SSEAdapter:
    """将会话订阅转换为 SSE 字节流。"""

    def __init__(self, *, heartbeat_interval_s: float) -> None:
        interval = heartbeat_interval_s
        if (isinstance(interval, bool) or not isinstance(interval, (int, float))
                or not math.isfinite(interval) or interval <= 0):
            raise ValueError("heartbeat_interval_s 必须是有限正数")
        self._heartbeat_interval_s = float(interval)

    async def stream(self, subscription: GatewaySubscription) -> AsyncIterator[bytes]:
        """等待期间复用同一次读取，心跳不占用事件序号。"""
        pending = asyncio.create_task(anext(subscription, None))
        try:
            while True:
                done, _ = await asyncio.wait({pending}, timeout=self._heartbeat_interval_s)
                if not done:
                    yield b": heartbeat\n\n"
                    continue
                if (item := pending.result()) is None:
                    return
                pending = asyncio.create_task(anext(subscription, None))
                yield _encode_item(item)
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            await subscription.aclose()

__all__ = ["SSEAdapter", "decode_live_cursor", "encode_live_cursor"]
