"""将指定会话的运行控制、持久记录与实时订阅组合为宿主接口。"""

import logging
from collections.abc import AsyncIterator, Sequence
from typing import assert_never

from ..exceptions import IrisError, IrisRunConflictError, IrisRunStateError
from ..harness import AgentRunner, SessionManager
from ..lifecycle import RunResult, RunToolCallRecord
from ..message import ToolResultBlock, ToolUseBlock
from . import models as m
from .broker import LiveStreamBroker, LiveSubscription

logger = logging.getLogger(__name__)

class GatewaySubscription(AsyncIterator[m.GatewayStreamItem]):
    """先交付可选的持久事件页，再按会话策略过滤实时订阅。"""

    def __init__(
        self, *, subscription: LiveSubscription, stream_epoch: str, request: m.SubscribeCommand,
        initial_sync: m.DurableSync | None, allow_thinking: bool, allow_tool_arguments: bool,
    ) -> None:
        self._subscription, self._initial_sync = subscription, initial_sync
        self._allow_thinking, self._allow_tool_arguments = allow_thinking, allow_tool_arguments
        self._closed = False
        self.stream_epoch = stream_epoch
        self.scope, self.scope_id = request.scope, request.scope_id

    async def __anext__(self) -> m.GatewayStreamItem:
        """消费一条允许投递的事件，保留原始实时序号。"""
        if self._initial_sync is not None:
            sync, self._initial_sync = self._initial_sync, None
            return m.DurableSyncItem.model_construct(sync=sync)
        async for item in self._subscription:
            if not isinstance(item, m.LiveEnvelope):
                return item
            payload = item.payload
            channel = payload.get("channel")
            if not self._allow_thinking and "thinking" in (channel, payload.get("block_kind")):
                continue
            if not self._allow_tool_arguments:
                if channel in ("tool_name", "tool_arguments"):
                    continue
                if "tool_name" in payload:
                    public = {k: v for k, v in payload.items() if k != "tool_name"}
                    return item.model_copy(update={"payload": public})
            return item
        self._closed = True
        raise StopAsyncIteration

    async def aclose(self) -> None:
        """仅关闭观察，不取消运行。"""
        if not self._closed:
            self._closed = True
            self._initial_sync = None
            await self._subscription.aclose()

class StreamingGateway:
    """绑定特定会话、运行器和实时事件源的命令入口。"""

    def __init__(
        self, *, runner: AgentRunner, manager: SessionManager, broker: LiveStreamBroker,
        session_id: str, durable_page_size: int, allow_thinking: bool = False,
        allow_tool_arguments: bool = False,
    ) -> None:
        self._session_id = session_id.strip()
        if not self._session_id:
            raise IrisRunStateError("session_id 不能为空")
        if manager._session_id != self._session_id:
            raise IrisRunConflictError("SessionManager 不属于 gateway bound session")
        if (isinstance(durable_page_size, bool) or not isinstance(durable_page_size, int)
                or durable_page_size <= 0):
            raise IrisRunStateError("durable_page_size 必须是正整数")
        self._runner, self._manager, self._broker = runner, manager, broker
        self._durable_page_size = durable_page_size
        self._allow_thinking, self._allow_tool_arguments = allow_thinking, allow_tool_arguments

    @property
    def session_id(self) -> str:
        """宿主已授权的会话标识。"""
        return self._session_id

    def subscribe(self, request: m.SubscribeCommand) -> GatewaySubscription:
        """校验订阅范围和所有同步目标后建立实时订阅。"""
        if request.scope == "resource":
            raise IrisRunConflictError("resource 订阅应由宿主的资源绑定 broker 提供")
        if request.scope == "run":
            self._require_run(request.scope_id)
        elif request.scope_id != self.session_id:
            raise IrisRunConflictError("session scope 不属于 gateway bound session")
        sync = self.durable_sync(request.durable_cursors) if request.durable_cursors else None
        live = m.LiveSubscriptionRequest.model_construct(
            scope=request.scope, scope_id=request.scope_id, cursor=request.cursor
        )
        return GatewaySubscription(
            subscription=self._broker.subscribe(live), stream_epoch=self._broker.current_epoch(),
            request=request, initial_sync=sync, allow_thinking=self._allow_thinking,
            allow_tool_arguments=self._allow_tool_arguments,
        )

    async def handle(self, command: m.GatewayCommand) -> m.CommandReceipt:
        """路由已解析命令，拒绝时只返回错误码与公开消息。"""
        rid = command.request_id
        try:
            if isinstance(command, m.SubmitCommand):
                receipt = await self._manager.submit(
                    command.input, mode=command.mode, options=command.options
                )
                return m.SubmitAccepted(request_id=rid, receipt=receipt)
            if isinstance(command, m.ResumeCommand):
                resumed = await self._manager.admit_resume(
                    interaction_id=command.interaction_id, response=command.response
                )
                return m.ResumeAccepted(request_id=rid, receipt=resumed)
            if isinstance(command, m.CancelCommand):
                run = await self._manager.interrupt(reason=command.reason)
                return m.CancelAccepted(request_id=rid, run=run)
            if isinstance(command, m.SyncCommand):
                return m.SyncAccepted(request_id=rid, sync=self.durable_sync(command.cursors))
            if isinstance(command, m.SnapshotCommand):
                snapshot = self.durable_snapshot(command.run_ids)
                return m.SnapshotAccepted(request_id=rid, snapshot=snapshot)
            assert_never(command)
        except IrisError as exc:
            code, message = exc.runtime_code, exc.message
        except Exception as exc:
            logger.warning("streaming gateway command 处理失败", extra={
                "request_id": rid, "command_kind": command.kind,
                "session_id": self.session_id, "exception_type": type(exc).__qualname__,
            })
            code, message = "INTERNAL_ERROR", "命令处理失败"
        return m.CommandRejected(request_id=rid, command_kind=command.kind,
                                 code=code, message=message)

    def _require_run(self, run_id: str) -> None:
        if self._runner.get_run_control(run_id).session_id != self.session_id:
            lineage = self._runner.get_run_lineage(run_id)
            if lineage is None or lineage.root_session_id != self.session_id:
                raise IrisRunConflictError("run scope 不属于 gateway bound session tree")

    def durable_sync(self, cursors: Sequence[m.DurableRunCursor]) -> m.DurableSync:
        """按调用方指定顺序读取事件页，多读一条判断是否有下一页。"""
        for cursor in cursors:
            self._require_run(cursor.run_id)
        pages = []
        size = self._durable_page_size
        for cursor in cursors:
            run = cursor.run_id
            events = self._runner.list_events(run, cursor.after_sequence, limit=size + 1)
            next_cursor = m.DurableRunCursor.model_construct(
                run_id=run, after_sequence=events[size - 1].sequence
            ) if len(events) > size else None
            pages.append(m.DurableRunPage.model_construct(
                run_id=run, events=tuple(events[:size]), next_cursor=next_cursor
            ))
        return m.DurableSync.model_construct(session_id=self.session_id, runs=tuple(pages))

    def durable_snapshot(self, run_ids: Sequence[str]) -> m.DurableSnapshot:
        """按需返回经过过滤的运行状态、结果与工具记录。"""
        runs = [self._runner.get_run(run_id) for run_id in run_ids]
        for run in runs:
            self._require_run(run.run_id)
        snapshots = tuple(m.DurableRunSnapshot.model_construct(
            run=run, result=self._filter_result(self._runner.get_result(run.run_id)),
            tool_calls=tuple(map(self._filter_call, self._runner.list_tool_calls(run.run_id))),
        ) for run in runs)
        return m.DurableSnapshot.model_construct(session_id=self.session_id, runs=snapshots)

    def _filter_call(self, call: RunToolCallRecord) -> RunToolCallRecord:
        updates: dict[str, object] = {} if self._allow_tool_arguments else {"arguments": {}}
        if (result := call.result) is not None:
            error = result.error.model_copy(update={"details": {}}) if result.error else None
            updates["result"] = result.model_copy(update={
                "error": error, "data": {}, "artifact": None, "stats": {}, "metadata": {},
            })
        return call.model_copy(update=updates) if updates else call

    def _filter_result(self, result: RunResult | None) -> RunResult | None:
        if result is None:
            return None
        updates: dict[str, object] = {}
        if (assistant := result.assistant_message) is not None:
            content = assistant.content
            if not isinstance(content, str):
                content = [
                    block.model_copy(update={"input": {}})
                    if isinstance(block, ToolUseBlock) and not self._allow_tool_arguments
                    else block.model_copy(update={"metadata": {}})
                    if isinstance(block, ToolResultBlock) else block
                    for block in content
                ]
            updates["assistant_message"] = assistant.model_copy(
                update={"content": content, "metadata": {}}
            )
        if (interaction := result.pending_interaction) is not None:
            fields: dict[str, object] = {"workspace_root": "<redacted>"}
            if not self._allow_tool_arguments:
                fields["arguments"] = {}
            call = interaction.request.tool_call.model_copy(update=fields)
            request = interaction.request.model_copy(update={"tool_call": call})
            updates["pending_interaction"] = interaction.model_copy(update={"request": request})
        if result.error is not None:
            updates["error"] = result.error.model_copy(update={"details": {}})
        return result.model_copy(update=updates) if updates else result

__all__ = ["GatewaySubscription", "StreamingGateway"]
