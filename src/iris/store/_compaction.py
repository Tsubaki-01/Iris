"""两种 store 共用的摘要投影增量检查与独立用量累加。"""

from ..exceptions import IrisRunStateError
from ..lifecycle.models import (
    RunCheckpoint,
    RunRecord,
    RunUsage,
    SessionCompaction,
    TokenUsage,
)
from ..lifecycle.store import CommitCompaction
from ._context_projection import validate_context_commit


def add_compaction_usage(usage: RunUsage, increment: TokenUsage) -> RunUsage:
    """在可信用量对象中只累计摘要调用三项 token 数。"""
    current = usage.compaction
    return usage.model_copy(
        update={
            "compaction": TokenUsage.model_construct(
                input_tokens=current.input_tokens + increment.input_tokens,
                output_tokens=current.output_tokens + increment.output_tokens,
                total_tokens=current.total_tokens + increment.total_tokens,
            ),
        }
    )


def validate_compaction_commit(
    run: RunRecord,
    current_checkpoint: RunCheckpoint,
    command: CommitCompaction,
    *,
    session_message_count: int,
    previous_compaction: SessionCompaction | None,
) -> None:
    """检查投影提交影响的执行位置、覆盖范围和取消事实。"""
    validate_context_commit(run, current_checkpoint, command.checkpoint)
    previous_count = 0 if previous_compaction is None else previous_compaction.covered_message_count
    if not previous_count < command.compaction.covered_message_count <= session_message_count:
        raise IrisRunStateError("摘要覆盖必须前移且不能超过原文消息数")
