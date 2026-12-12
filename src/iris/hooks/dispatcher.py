"""有序 Hooks 派发与单次处理器取消收口；不拥有 durable 状态。"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

from .. import exceptions as errors
from . import _dispatch_types as dispatch
from . import models as hooks
from ._dispatch_types import CommandHookRegistration, HookControl, HookInvocationOutcome

if TYPE_CHECKING:
    from ..tools.base import CancellationSignal

logger = logging.getLogger(__name__)

type _Registration = hooks.HookRegistration | CommandHookRegistration

class HookDispatcher:
    """按注册顺序派发一个事件；每次派发拥有独立反馈和控制状态。"""
    def __init__(self, registrations: Sequence[_Registration] = ()) -> None:
        self.registrations = tuple(registrations)

    async def dispatch(self, event: hooks.HookEvent, *,
                       cancellation: CancellationSignal | None = None) -> dispatch.DispatchOutcome:
        """派发匹配项；普通失败按事件处理，控制连同已有反馈交还 owner。"""
        feedback: list[str] = []
        for registration in self.registrations:
            if not _matches(registration, event):
                continue
            if (isinstance(registration, CommandHookRegistration)
                and isinstance(event, hooks.RunFinishedEvent)
                and event.result.run.stop_reason != "completed"):
                logger.info("跳过非 completed Run 的命令 Hook：%s", registration.name)
                continue
            try:
                # 每个处理器获得独立原输入，不能修改 engine 或后续处理器的视图。
                outcome = await _invoke(registration, deepcopy(event), cancellation)
            except Exception as error:
                code = error.runtime_code if isinstance(error, errors.IrisError) else "HOOK_ERROR"
                reason = f"Hook {registration.name} 执行失败：{error}"
                logger.warning("%s [%s] event=%s", reason, code, event.event)
                if isinstance(event, hooks.ToolBeforeEvent):
                    rejection = dispatch.HookRejection("HOOK_ERROR", reason)
                    return dispatch.DispatchOutcome(rejection=rejection)
                continue
            if outcome.control is not None:
                return dispatch.DispatchOutcome(feedback=tuple(feedback), control=outcome.control)
            if isinstance(outcome.result, hooks.ToolBeforeResult):
                denial = dispatch.HookRejection("HOOK_REJECTED", outcome.result.deny_reason)
                return dispatch.DispatchOutcome(rejection=denial)
            if isinstance(outcome.result, hooks.ToolAfterResult):
                feedback.append(outcome.result.feedback)
        return dispatch.DispatchOutcome(feedback=tuple(feedback))

def _matches(registration: _Registration, event: hooks.HookEvent) -> bool:
    return registration.event == event.event and (
        registration.tool_names is None
        or isinstance(event, (hooks.ToolBeforeEvent, hooks.ToolAfterEvent))
        and event.tool_name in registration.tool_names
    )

async def _invoke(registration: _Registration, event: hooks.HookEvent,
                  cancellation: CancellationSignal | None) -> HookInvocationOutcome:
    """唯一 invocation owner，区分 Python 自身期限与外部取消并等待必要清理。"""
    budget: asyncio.Timeout | None = None

    async def execute() -> HookInvocationOutcome:
        """Python 期限放在处理器 task 内；命令 adapter 使用后端自己的期限。"""
        nonlocal budget
        if isinstance(registration, CommandHookRegistration):
            command: CommandHookRegistration = registration
            return await command.handler(event, cancellation=cancellation)
        budget = asyncio.timeout(registration.timeout_seconds)
        try:
            async with budget:
                result = await registration.handler(event)
        except TimeoutError as error:
            if budget.expired():
                raise errors.IrisHookError(f"Hook {registration.name} 超时") from error
            raise
        if budget.expired():
            raise errors.IrisHookError(f"Hook {registration.name} 超时，丢弃迟到结果")
        if result is not None and not isinstance(result, hooks.TOOL_RESULTS.get(event.event, ())):
            raise errors.IrisHookProtocolError(f"{event.event} 不允许返回 {type(result).__name__}")
        return HookInvocationOutcome(result=result)
    task = asyncio.create_task(execute())
    control: HookControl | None = None
    while not task.done():
        try:
            if control is not None or cancellation is None or not cancellation.requested:
                poll = cancellation is not None and control is None
                await asyncio.wait({task}, timeout=0.01 if poll else None)
                continue
            control = dispatch.run_cancelled()
        except asyncio.CancelledError as error:
            if control is not None:
                continue
            control = dispatch.control_from_error(error)
        # 只中断一次，保留处理器自行超时后的清理过程。
        if not task.done() and (budget is None or not budget.expired()):
            if budget is not None:
                budget.reschedule(None)
            task.cancel()
    if control is None and cancellation is not None and cancellation.requested:
        control = dispatch.run_cancelled()
    try:
        outcome = task.result()
    except dispatch.CONTROL_ERRORS as error:
        outcome = HookInvocationOutcome(control=dispatch.control_from_error(error))
    except Exception:
        if control is None:
            raise
        return HookInvocationOutcome(control=control)
    if control is None:
        return outcome
    return HookInvocationOutcome(control=_merge_control(control, outcome.control))

def _merge_control(first: HookControl, incoming: HookControl | None) -> HookControl:
    """保持先观察到的取消来源，同时交接收口期间产生的 unknown/cleanup。"""
    if incoming is None:
        return first
    return replace(first, stop_slot=first.stop_slot or incoming.stop_slot,
                   call_id=first.call_id or incoming.call_id,
                   unknown_error=first.unknown_error or incoming.unknown_error)
