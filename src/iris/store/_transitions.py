"""生命周期存储共享的状态约束与运行事实构造。"""

from datetime import datetime
from typing import Any, Protocol, cast

from ..exceptions import IrisRunConflictError, IrisRunStateError
from ..hitl.models import HumanInteraction, InteractionStatus
from ..lifecycle.models import (
    ActivationKind,
    ActivationOutcome,
    ActivationRecord,
    ActivationStatus,
    RunCheckpoint,
    RunEvent,
    RunEventKind,
    RunPhase,
    RunRecord,
    RunStopReason,
    RunUsage,
)
from ..lifecycle.store import (
    CommitModelStep,
    CreateRun,
    ReserveModelStep,
    ResolveInteraction,
    ResumeWaitingRun,
)
from ..lifecycle.transitions import replace_run, reserve_model_step


class _ActiveCommand(Protocol):
    """Active mutation 共用的 CAS 与 activation fence 输入。"""

    run_id: str
    expected_run_revision: int
    activation_id: str


def require_revision(run: RunRecord, expected: int) -> None:
    """校验 run revision CAS。"""
    if run.revision != expected:
        raise IrisRunConflictError(
            "run revision 已变化",
            run_id=run.run_id,
            expected=expected,
            actual=run.revision,
        )


def validate_active(run: RunRecord, command: _ActiveCommand) -> None:
    """按原顺序检查运行版本、阶段和激活身份。"""
    require_revision(run, command.expected_run_revision)
    if run.phase is RunPhase.TERMINAL:
        raise IrisRunStateError("terminal run 不接受进一步 mutation", run_id=run.run_id)
    if run.phase is not RunPhase.ACTIVE:
        raise IrisRunStateError("command 要求 active run", run_id=run.run_id)
    if run.current_activation_id != command.activation_id:
        raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)


def validate_session_revision(session_id: str, actual: int, expected: int) -> None:
    """检查本次操作读取的会话版本。"""
    if actual != expected:
        raise IrisRunConflictError(
            "session revision 已变化",
            session_id=session_id,
            expected=expected,
            actual=actual,
        )


def make_event(
    run: RunRecord,
    kind: RunEventKind,
    occurred_at: datetime,
    *,
    sequence: int,
    activation_id: str | None = None,
    step_index: int | None = None,
    correlation_id: str | None = None,
    payload: dict[str, Any] | None = None,
) -> RunEvent:
    """构造与 lifecycle mutation 同事务追加的 event。"""
    return RunEvent(
        run_id=run.run_id,
        session_id=run.session_id,
        sequence=sequence,
        kind=kind,
        occurred_at=occurred_at,
        activation_id=activation_id,
        step_index=step_index,
        correlation_id=correlation_id,
        payload={} if payload is None else payload,
    )


def validate_checkpoint_replacement(
    run: RunRecord,
    current: RunCheckpoint,
    replacement: RunCheckpoint,
    activation_id: str,
    session_revision: int,
    usage: RunUsage,
) -> None:
    """保持 checkpoint identity、sequence 与计数器替换约束。"""
    if replacement.run_id != run.run_id:
        raise IrisRunConflictError("checkpoint run identity 不匹配")
    if replacement.sequence != current.sequence + 1:
        raise IrisRunConflictError("checkpoint sequence 必须恰好推进一次")
    if replacement.activation_id != activation_id:
        raise IrisRunConflictError("checkpoint activation fence 不匹配")
    if replacement.session_revision != session_revision:
        raise IrisRunConflictError("checkpoint session revision 不匹配")
    if replacement.model_steps_reserved != usage.model_steps_reserved:
        raise IrisRunConflictError("checkpoint reserved counter 不匹配")
    if replacement.model_steps_committed != usage.model_steps_committed:
        raise IrisRunConflictError("checkpoint committed counter 不匹配")


def validate_pending_interaction(run: RunRecord, interaction: HumanInteraction) -> None:
    """校验 suspend command 的 pending interaction identity。"""
    if interaction.run_id != run.run_id or interaction.session_id != run.session_id:
        raise IrisRunConflictError("interaction run/session identity 不匹配")
    if interaction.status is not InteractionStatus.PENDING:
        raise IrisRunStateError("suspend command 必须包含 pending interaction")
    if interaction.response is not None:
        raise IrisRunStateError("pending interaction 不能包含 response")


def closed_interaction(
    interaction: HumanInteraction,
    now: datetime,
    reason: str,
) -> HumanInteraction:
    """构造当前 open interaction 的 closed replacement。"""
    if interaction.status not in {InteractionStatus.PENDING, InteractionStatus.RESOLVED}:
        raise IrisRunStateError("run 当前 interaction 已关闭")
    return interaction.model_copy(
        deep=True,
        update={
            "status": InteractionStatus.CLOSED,
            "version": interaction.version + 1,
            "closed_at": now,
            "close_reason": reason,
        },
    )


def activation_outcome(stop_reason: RunStopReason) -> ActivationOutcome:
    """把 terminal stop reason 映射为 activation settlement outcome。"""
    return {
        RunStopReason.COMPLETED: ActivationOutcome.COMPLETED,
        RunStopReason.CANCELLED: ActivationOutcome.CANCELLED,
        RunStopReason.OUTCOME_UNKNOWN: ActivationOutcome.OUTCOME_UNKNOWN,
    }.get(stop_reason, ActivationOutcome.FAILED)


def build_initial_run(
    command: CreateRun, revision: int, message_count: int
) -> tuple[RunRecord, ActivationRecord, tuple[RunEvent, ...]]:
    """核对初始会话版本并构建首次激活和两个起始事件。"""
    run_id = cast(str, command.request.run_id)
    if command.initial_checkpoint.session_revision != revision:
        raise IrisRunConflictError(
            "initial checkpoint session revision 不匹配",
            expected=revision,
            actual=command.initial_checkpoint.session_revision,
        )

    activation = ActivationRecord(
        activation_id=command.start_activation_id,
        run_id=run_id,
        ordinal=1,
        kind=ActivationKind.START,
        status=ActivationStatus.ACTIVE,
        started_at=command.now,
    )
    run = RunRecord(
        run_id=run_id,
        session_id=command.request.session_id,
        agent_id=command.agent_id,
        request=command.request,
        options=command.options,
        initial_session_message_count=message_count,
        phase=RunPhase.ACTIVE,
        revision=1,
        current_activation_id=command.start_activation_id,
        usage=RunUsage(),
        checkpoint_sequence=1,
        last_event_sequence=2,
        created_at=command.now,
        started_at=command.now,
        updated_at=command.now,
    )
    events = (
        make_event(run, RunEventKind.RUN_STARTED, command.now, sequence=1),
        make_event(
            run,
            RunEventKind.ACTIVATION_STARTED,
            command.now,
            sequence=2,
            activation_id=activation.activation_id,
        ),
    )
    return run, activation, events


def build_resume(
    run: RunRecord,
    checkpoint: RunCheckpoint,
    interaction: HumanInteraction,
    command: ResumeWaitingRun,
    ordinal: int,
) -> tuple[RunRecord, ActivationRecord, RunCheckpoint, HumanInteraction, RunEvent]:
    """构建新激活并将原等待绑定到新的检查点。"""
    activation = ActivationRecord(
        activation_id=command.new_activation_id,
        run_id=run.run_id,
        ordinal=ordinal,
        kind=command.kind,
        status=ActivationStatus.ACTIVE,
        started_at=command.now,
    )
    rebound = checkpoint.model_copy(
        update={
            "sequence": checkpoint.sequence + 1,
            "activation_id": activation.activation_id,
        }
    )
    closed = closed_interaction(interaction, command.now, "resumed")
    event_sequence = run.last_event_sequence + 1
    updated = replace_run(
        run,
        phase=RunPhase.ACTIVE,
        revision=run.revision + 1,
        current_activation_id=activation.activation_id,
        pending_interaction_id=None,
        checkpoint_sequence=rebound.sequence,
        last_event_sequence=event_sequence,
        updated_at=command.now,
    )
    event = make_event(
        updated,
        RunEventKind.ACTIVATION_STARTED,
        command.now,
        sequence=event_sequence,
        activation_id=activation.activation_id,
    )
    return updated, activation, rebound, closed, event


def build_reservation(
    run: RunRecord, checkpoint: RunCheckpoint, command: ReserveModelStep
) -> tuple[RunRecord, RunCheckpoint, RunEvent]:
    """同步推进预留计数与检查点，保留原执行位置。"""
    usage = reserve_model_step(run.usage)
    updated_checkpoint = checkpoint.model_copy(
        update={"model_steps_reserved": usage.model_steps_reserved}
    )
    sequence = run.last_event_sequence + 1
    updated = replace_run(
        run,
        revision=run.revision + 1,
        usage=usage,
        last_event_sequence=sequence,
        updated_at=command.now,
    )
    event = make_event(
        updated,
        RunEventKind.MODEL_STEP_RESERVED,
        command.now,
        sequence=sequence,
        activation_id=command.activation_id,
        step_index=usage.model_steps_reserved - 1,
    )
    return updated, updated_checkpoint, event


def validate_step_usage(run: RunRecord, usage: RunUsage) -> None:
    """确认模型步只提交一次且没有新增预留。"""
    if usage.model_steps_reserved != run.usage.model_steps_reserved:
        raise IrisRunConflictError("model-step reserved counter 已变化", run_id=run.run_id)
    if usage.model_steps_committed != run.usage.model_steps_committed + 1:
        raise IrisRunStateError("model-step commit 必须恰好推进一个 committed counter")


def build_model_step(run: RunRecord, command: CommitModelStep) -> tuple[RunRecord, RunEvent]:
    """构造已提交的模型步和对应事件。"""
    sequence = run.last_event_sequence + 1
    updated = replace_run(
        run,
        revision=run.revision + 1,
        usage=command.usage,
        assistant_message=command.assistant_message,
        checkpoint_sequence=command.checkpoint.sequence,
        last_event_sequence=sequence,
        updated_at=command.now,
    )
    event = make_event(
        updated,
        RunEventKind.MODEL_STEP_COMMITTED,
        command.now,
        sequence=sequence,
        activation_id=command.activation_id,
        step_index=command.usage.model_steps_committed - 1,
    )
    return updated, event


def validate_resolution(
    run: RunRecord, interaction: HumanInteraction, command: ResolveInteraction
) -> None:
    """在判定重试之前核对当前等待和响应种类。"""
    if run.pending_interaction_id != interaction.interaction_id:
        raise IrisRunConflictError("interaction 已不再属于 run 当前等待")
    if interaction.request.prompt.kind != command.response.kind:
        raise IrisRunConflictError("interaction response kind 不匹配")


def build_resolution(
    run: RunRecord, interaction: HumanInteraction, command: ResolveInteraction
) -> tuple[RunRecord, HumanInteraction, RunEvent]:
    """对首次响应执行版本和期限检查，再构造已回答事实。"""
    require_revision(run, command.expected_run_revision)
    if interaction.version != command.expected_interaction_version:
        raise IrisRunConflictError("interaction version 已变化")
    if interaction.status is not InteractionStatus.PENDING:
        raise IrisRunStateError("只有 pending interaction 可以 resolve")
    if interaction.expires_at is not None and command.now >= interaction.expires_at:
        raise IrisRunStateError(
            "interaction 已过期",
            interaction_id=interaction.interaction_id,
        )
    resolved = interaction.model_copy(
        deep=True,
        update={
            "status": InteractionStatus.RESOLVED,
            "response": command.response,
            "version": interaction.version + 1,
            "resolved_at": command.now,
        },
    )
    sequence = run.last_event_sequence + 1
    updated = replace_run(
        run,
        revision=run.revision + 1,
        last_event_sequence=sequence,
        updated_at=command.now,
    )
    event = make_event(
        updated,
        RunEventKind.INTERACTION_RESOLVED,
        command.now,
        sequence=sequence,
        correlation_id=interaction.interaction_id,
    )
    return updated, resolved, event
