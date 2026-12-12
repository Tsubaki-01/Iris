"""单连接 WebSocket 命令接收与串行发送。"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Annotated

from pydantic import Field, TypeAdapter, ValidationError

from ..exceptions import IrisError
from . import models as m
from .gateway import GatewaySubscription, StreamingGateway

logger = logging.getLogger(__name__)
type _Incoming = Annotated[m.SubscribeCommand | m.GatewayCommand, Field(discriminator="kind")]
_COMMAND = TypeAdapter(_Incoming)

class _Connection:
    """每个连接只持有一个订阅和一个待确认命令。"""

    def __init__(self, gateway: StreamingGateway) -> None:
        self.gateway, self.initial = gateway, True
        self.subscription: GatewaySubscription | None = None
        self.receipts: asyncio.Queue[m.CommandReceipt] = asyncio.Queue(maxsize=1)

    async def receive_loop(self, receive: Callable[[], Awaitable[str | bytes | None]]) -> None:
        """允许预读下一帧，直到前一回执发完才执行下一命令。"""
        while (frame := await receive()) is not None:
            await self.receipts.join()
            try:
                command = _COMMAND.validate_json(frame)
            except ValidationError:
                receipt = m.CommandRejected(code="INVALID_COMMAND",
                                            message="命令 JSON 或 schema 无效")
            else:
                receipt = await self._route(command)
            self.receipts.put_nowait(receipt)

    async def _route(self, command: _Incoming) -> m.CommandReceipt:
        def reject(code: str, message: str) -> m.CommandRejected:
            return m.CommandRejected(request_id=command.request_id, command_kind=command.kind,
                                     code=code, message=message)

        if isinstance(command, m.SubscribeCommand):
            if self.subscription is not None:
                return reject("ALREADY_SUBSCRIBED", "连接已建立 live subscription")
            try:
                sub = self.gateway.subscribe(command)
            except IrisError as exc:
                return reject(exc.runtime_code, exc.message)
            except Exception as exc:
                self.log_failure("websocket subscribe 失败", exc, command.request_id)
                return reject("INTERNAL_ERROR", "订阅处理失败")
            self.subscription = sub
            return m.SubscribeAccepted(request_id=command.request_id, stream_epoch=sub.stream_epoch,
                                       scope=sub.scope, scope_id=sub.scope_id)
        if self.subscription is None and command.kind not in ("sync", "snapshot"):
            if self.initial:
                return reject("FIRST_COMMAND_REQUIRED",
                              "首个有效命令必须是 subscribe、sync 或 snapshot")
            return reject("SUBSCRIPTION_REQUIRED", "执行该命令前必须先 subscribe")
        self.initial = False
        return await self.gateway.handle(command)

    async def send_loop(self, send: Callable[[str], Awaitable[None]]) -> None:
        """回执优先，订阅成功回执发出后才启动唯一的实时读取。"""
        async with asyncio.TaskGroup() as tasks:
            receipt = tasks.create_task(self.receipts.get())
            live: asyncio.Task[m.GatewayStreamItem | None] | None = None
            while True:
                pending = (receipt,) if live is None else (receipt, live)
                await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                if receipt.done():
                    ack = receipt.result()
                    await send(ack.model_dump_json())
                    self.receipts.task_done()
                    receipt = tasks.create_task(self.receipts.get())
                    if not isinstance(ack, m.SubscribeAccepted):
                        continue
                elif live is not None:
                    if (item := live.result()) is None:
                        live = None
                        continue
                    await send(item.model_dump_json())
                live = tasks.create_task(anext(self.subscription, None))

    def log_failure(self, message: str, exc: BaseException, request_id: str | None = None) -> None:
        """仅记录连接标识和异常类型。"""
        logger.warning(message, extra={
            "request_id": request_id, "session_id": self.gateway.session_id,
            "adapter": "WebSocketAdapter", "exception_type": type(exc).__qualname__,
        })

class WebSocketAdapter:
    """由宿主提供已授权的会话与读写回调。"""

    def __init__(self, *, gateway: StreamingGateway) -> None:
        self._gateway = gateway

    async def serve(
        self, receive: Callable[[], Awaitable[str | bytes | None]],
        send: Callable[[str], Awaitable[None]],
    ) -> None:
        """任一端断开时排空连接任务，只关闭观察订阅。"""
        connection = _Connection(self._gateway)
        reader = asyncio.create_task(connection.receive_loop(receive))
        writer = asyncio.create_task(connection.send_loop(send))
        try:
            done, _ = await asyncio.wait((reader, writer), return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if not task.cancelled() and (exc := task.exception()) is not None:
                    connection.log_failure("websocket adapter child 失败", exc)
        finally:
            reader.cancel()
            writer.cancel()
            await asyncio.gather(reader, writer, return_exceptions=True)
            if connection.subscription is not None:
                await connection.subscription.aclose()

__all__ = ["WebSocketAdapter"]
