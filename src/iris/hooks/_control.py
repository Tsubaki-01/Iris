"""Hook 派发与命令执行共用的控制异常分类。"""

import asyncio

from ..command.models import CommandStopSlot
from ..exceptions import (
    IrisCancellationRequestedError,
    IrisCommandCleanupError,
    IrisToolOutcomeUnknownError,
)
from ._dispatch_types import HookControl

CONTROL_ERRORS = (
    asyncio.CancelledError,
    IrisCancellationRequestedError,
    IrisToolOutcomeUnknownError,
    IrisCommandCleanupError,
)


def control_from_error(
    error: BaseException, slot: CommandStopSlot | None = None, call_id: str | None = None
) -> HookControl:
    """沿用命令已有的停止槽，保留未知结果和清理失败的原始事实。"""
    if isinstance(error, IrisToolOutcomeUnknownError):
        slot = slot or CommandStopSlot()
        slot.record(receipt=error.stop_receipt)
        return HookControl("unknown", error, slot, call_id, unknown_error=error)
    if isinstance(error, IrisCommandCleanupError):
        slot = slot or CommandStopSlot()
        slot.record(cleanup_error=error)
        if error.command_outcome is not None:
            slot.record(
                status=error.command_outcome.status, receipt=error.command_outcome.stop_receipt
            )
        return HookControl("cleanup", error, slot, call_id)
    if isinstance(error, IrisCancellationRequestedError):
        return HookControl("run_cancelled", error, slot, call_id)
    return HookControl("task_cancelled", error, slot, call_id)
