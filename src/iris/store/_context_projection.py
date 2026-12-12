"""窗口投影提交的共享状态约束与正文增量合并。"""

from ..exceptions import IrisRunConflictError, IrisRunStateError
from ..lifecycle.models import (
    CheckpointResumability,
    RunCheckpoint,
    RunRecord,
    SessionContextWindow,
    SessionToolResultProjection,
)


def validate_context_commit(
    run: RunRecord, current: RunCheckpoint, replacement: RunCheckpoint
) -> None:
    """窗口改变只能发生在已有 reservation 的 SAFE before_model 边界。"""
    if run.cancellation_requested_at is not None:
        raise IrisRunStateError("已取消 run 不能提交上下文投影", run_id=run.run_id)
    if (
        current.resumability is not CheckpointResumability.SAFE
        or current.engine_cursor.get("position") != "before_model"
    ):
        raise IrisRunStateError("上下文投影要求 SAFE before_model checkpoint")
    if run.usage.model_steps_reserved != run.usage.model_steps_committed + 1:
        raise IrisRunStateError("上下文投影要求一个 pending model-step reservation")
    if replacement.engine_cursor != current.engine_cursor:
        raise IrisRunConflictError("上下文投影不能改变 engine cursor")
    if replacement.resumability is not current.resumability:
        raise IrisRunConflictError("上下文投影不能改变 checkpoint resumability")


def append_result_projections(
    window: SessionContextWindow, additions: tuple[SessionToolResultProjection, ...]
) -> SessionContextWindow:
    """只检查本次增量的地址冲突，保留已采用文字及 memory 背景。"""
    addresses = {(item.message_index, item.block_index) for item in window.result_projections}
    for item in additions:
        address = (item.message_index, item.block_index)
        if address in addresses:
            raise IrisRunStateError("正文投影不能覆盖已采用地址", address=address)
        addresses.add(address)
    return window.model_copy(
        update={
            "result_projections": tuple(
                sorted(
                    (*window.result_projections, *additions),
                    key=lambda item: (item.message_index, item.block_index),
                )
            )
        }
    )
