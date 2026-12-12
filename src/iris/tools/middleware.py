"""工具调用的单次包装扩展点。"""

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..exceptions import IrisCancellationRequestedError, IrisToolExecutionError
from ._execution_control import CONTROL_ERRORS, ToolExecutionControlSlot
from .base import CancellationSignal, ToolResult

logger = logging.getLogger(__name__)

@dataclass(frozen=True, slots=True)
class ToolCall:
    """只读调用视图；arguments 是与真实执行参数隔离的独立快照。"""
    tool_use_id: str
    tool_name: str
    arguments: dict[str, Any]
    agent_id: str
    session_id: str
    run_id: str | None
    activation_id: str | None
    workspace_root: Path

type ToolNext = Callable[[], Awaitable[ToolResult]]

class ToolMiddleware(ABC):
    """包装一次工具调用；首个注册项最外层，下游最多执行一次。"""

    @abstractmethod
    async def wrap_tool_call(self, call: ToolCall, call_next: ToolNext) -> ToolResult:
        """返回替代结果或调用一次下游；下游结果只读，修改须返回新结果。"""
        raise NotImplementedError

async def _drain_operation(
    task: asyncio.Task[Any], control: ToolExecutionControlSlot, *,
    signal: CancellationSignal | None = None, cancel: bool = False,
) -> None:
    """向下游转发一次取消，随后等待清理。外层还需监听协作式取消。"""
    sent = False
    while True:
        if signal is not None and signal.requested:
            control.record(IrisCancellationRequestedError("工具调用响应 activation 取消"))
            cancel = True
        if task.done():
            return
        if cancel and not sent:
            task.cancel()
            sent = True
        try:
            await asyncio.wait({task}, timeout=0.01 if signal is not None and not sent else None)
        except asyncio.CancelledError as error:
            control.record(error)
            cancel = True

async def _run_middleware_chain(
    middleware: Sequence[ToolMiddleware], call: ToolCall, leaf: ToolNext, *,
    control: ToolExecutionControlSlot,
    remember_result: Callable[[ToolResult], None],
    middleware_error: Callable[[Exception], ToolResult],
) -> ToolResult:
    """依次包装工具调用，并收回包装器已经启动而未等待的下游。"""

    async def invoke(index: int) -> ToolResult:
        """执行一层，控制异常始终优先于包装器给出的恢复结果。"""
        if index == len(middleware):
            return await leaf()
        active = True
        operation: asyncio.Task[ToolResult] | None = None
        waiter: asyncio.Task[Any] | None = None
        failure: Exception | None = None

        async def call_next() -> ToolResult:
            """每层中间件只可在返回前启动一次下游。"""
            nonlocal operation, waiter, failure
            if not active or operation is not None:
                failure = IrisToolExecutionError("call_next 只能在当前包装器内调用一次")
                raise failure
            waiter = asyncio.current_task()
            operation = asyncio.create_task(invoke(index + 1))
            try:
                return await asyncio.shield(operation)
            except asyncio.CancelledError as error:
                control.record(error)
                await _drain_operation(operation, control, cancel=True)
                raise
            except CONTROL_ERRORS as error:
                control.record(error)
                raise

        try:
            result = await middleware[index].wrap_tool_call(call, call_next)
        except CONTROL_ERRORS as error:
            control.record(error)
        except Exception as error:
            failure = error
        finally:
            active = False

        early = operation is not None and not operation.done()
        if early:
            await _drain_operation(operation, control, cancel=control.control is not None)
        # 单独 create_task(call_next()) 的 waiter 也必须结束，并取回其异常。
        if waiter is not None and waiter is not asyncio.current_task():
            await _drain_operation(waiter, control)
            if not waiter.cancelled():
                waiter.exception()

        # 已启动的下游必须取回异常，即使包装器选择恢复或提前返回。
        if operation is not None and not operation.cancelled():
            exc = operation.exception()
            if isinstance(exc, CONTROL_ERRORS):
                control.record(exc)
        if control.control is not None:
            raise control.control.error
        if early or failure is not None:
            if operation is None:
                assert failure is not None
                return middleware_error(failure)
            downstream = operation.result()
            logger.warning("工具 Middleware 后置失败，保留下游结果：%s", failure or "提前返回")
            return downstream
        remember_result(result)
        return result

    return await invoke(0)
