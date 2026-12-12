"""构造 terminal tool-call history closer。"""

from __future__ import annotations

from datetime import datetime

from ..exceptions import IrisRunConflictError, IrisRunStateError
from ..lifecycle.models import (
    RunEvent,
    RunEventKind,
    RunPhase,
    RunRecord,
    RunStopReason,
    RunToolCallRecord,
    SessionCompaction,
    ToolCallPhase,
)
from ..lifecycle.store import FinishRun, RequestCancellation
from ..lifecycle.transitions import (
    add_model_failure_usage,
    mark_tool_call_outcome_unknown,
    replace_run,
)
from ..message.message import Msg
from ..tools.base import ToolErrorInfo, ToolResult
from ._transitions import make_event

_OUTCOME_UNKNOWN_MESSAGE = (
    "工具调用已被 claim，但 run 终止时无法证明执行结果。不要盲目重试；"
    "仅当工具只读或幂等时重试，否则先核实外部状态或询问用户。"
)
_NOT_STARTED_MESSAGE = "工具调用在 run 终止前未开始，未产生工具副作用；如仍需要可以重试。"


def build_terminal_tool_closure(
    record: RunToolCallRecord,
    *,
    now: datetime,
) -> tuple[RunToolCallRecord, Msg]:
    """按 durable claim phase 构造 terminal tool fact 与模型可见 closer。"""
    if record.phase is ToolCallPhase.CLAIMED:
        updated = mark_tool_call_outcome_unknown(record, now=now)
        error = ToolErrorInfo(
            code="TOOL_OUTCOME_UNKNOWN",
            message=_OUTCOME_UNKNOWN_MESSAGE,
            retryable=False,
        )
    elif record.phase is ToolCallPhase.PREPARED:
        updated = record.model_copy(deep=True)
        error = ToolErrorInfo(
            code="TOOL_NOT_STARTED",
            message=_NOT_STARTED_MESSAGE,
            retryable=True,
        )
    else:
        raise IrisRunStateError(
            "terminal tool closure 只接受 prepared 或 claimed call",
            tool_call_id=record.tool_call_id,
            phase=record.phase.value,
        )

    result = ToolResult(
        tool_use_id=record.tool_call_id,
        tool_name=record.tool_name,
        is_error=True,
        error=error,
    )
    return updated, result.to_msg()


def validate_fence(run: RunRecord, activation_id: str | None) -> None:
    """取消或结算时核对活动运行的激活身份。"""
    if run.phase is RunPhase.ACTIVE:
        if activation_id != run.current_activation_id:
            raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)
    elif activation_id is not None:
        raise IrisRunConflictError("waiting run 不应携带 activation fence")


def build_cancellation(run: RunRecord, command: RequestCancellation) -> tuple[RunRecord, RunEvent]:
    """记录首次取消意图和事件，不结算运行。"""
    sequence = run.last_event_sequence + 1
    event = make_event(
        run,
        RunEventKind.CANCELLATION_REQUESTED,
        command.now,
        sequence=sequence,
        activation_id=command.activation_id,
        payload={"reason": command.reason},
    )
    updated = replace_run(
        run,
        revision=run.revision + 1,
        cancellation_requested_at=command.now,
        cancellation_reason=command.reason,
        last_event_sequence=sequence,
        updated_at=command.now,
    )
    return updated, event


def validate_finish(run: RunRecord, command: FinishRun) -> None:
    """检查结算的激活身份和终止原因约束。"""
    validate_fence(run, command.activation_id)
    if (
        command.stop_reason in {RunStopReason.FAILED, RunStopReason.OUTCOME_UNKNOWN}
        and command.error is None
    ):
        raise IrisRunStateError("failed/outcome_unknown finish 必须包含 error")
    if command.stop_reason is RunStopReason.COMPLETED and command.error is not None:
        raise IrisRunStateError("completed finish 不能包含 error")


def build_finish(
    run: RunRecord,
    command: FinishRun,
    unknown_calls: list[RunToolCallRecord],
    message_count: int,
    compaction: SessionCompaction | None,
) -> tuple[RunRecord, tuple[RunEvent, ...]]:
    """按工具顺序写入未知结果事件，最后固定终态历史截点。"""
    sequence = run.last_event_sequence + len(unknown_calls) + 1
    updated = replace_run(
        run,
        phase=RunPhase.TERMINAL,
        stop_reason=command.stop_reason,
        terminal_session_message_count=message_count,
        terminal_compaction=compaction,
        revision=run.revision + 1,
        usage=add_model_failure_usage(run.usage, command.model_failure_usage),
        current_activation_id=None,
        pending_interaction_id=None,
        assistant_message=command.assistant_message,
        error=command.error,
        last_event_sequence=sequence,
        updated_at=command.now,
        finished_at=command.now,
    )
    unknown_events = tuple(
        make_event(
            updated,
            RunEventKind.TOOL_CALL_OUTCOME_UNKNOWN,
            command.now,
            sequence=run.last_event_sequence + index,
            activation_id=record.claim_activation_id,
            step_index=record.step_index,
            correlation_id=record.tool_call_id,
        )
        for index, record in enumerate(unknown_calls, start=1)
    )
    terminal_event = make_event(
        updated,
        RunEventKind.RUN_TERMINAL,
        command.now,
        sequence=sequence,
        activation_id=command.activation_id,
        payload={"stop_reason": command.stop_reason.value},
    )
    return updated, (*unknown_events, terminal_event)
