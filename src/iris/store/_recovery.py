"""运行恢复时共用的激活交接和终态构造。"""

from ..exceptions import IrisRunConflictError, IrisRunRecoveryError, IrisRunStateError
from ..lifecycle.models import (
    ActivationKind,
    ActivationOutcome,
    ActivationRecord,
    ActivationStatus,
    CheckpointResumability,
    RecoveryDisposition,
    RunCheckpoint,
    RunEvent,
    RunEventKind,
    RunPhase,
    RunRecord,
    RunStopReason,
    SessionCompaction,
)
from ..lifecycle.store import RecoverActiveRun
from ..lifecycle.transitions import abandon_activation, replace_run
from ._transitions import make_event, require_revision


def validate_recovery(run: RunRecord, command: RecoverActiveRun) -> None:
    """核对待接管运行的版本和当前激活。"""
    require_revision(run, command.expected_run_revision)
    if run.phase is not RunPhase.ACTIVE:
        raise IrisRunStateError("只有 active run 可以执行 active recovery")
    if run.current_activation_id != command.expected_activation_id:
        raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)


def build_abandonment(
    run: RunRecord, activation: ActivationRecord, command: RecoverActiveRun, claimed: bool
) -> tuple[ActivationRecord, RunEvent]:
    """核对未结算调用并构造原激活的放弃事件。"""
    if command.recovery_disposition is RecoveryDisposition.RESUME and claimed:
        raise IrisRunRecoveryError(
            "safe recovery 不能重放 unresolved durable claim",
            run_id=run.run_id,
        )
    if command.recovery_disposition is RecoveryDisposition.OUTCOME_UNKNOWN and not claimed:
        raise IrisRunRecoveryError(
            "outcome_unknown recovery 缺少 unresolved durable claim", run_id=run.run_id
        )
    abandoned_outcome = (
        ActivationOutcome.OUTCOME_UNKNOWN
        if command.recovery_disposition is RecoveryDisposition.OUTCOME_UNKNOWN
        else ActivationOutcome.RECOVERED
    )
    abandoned = abandon_activation(
        activation,
        outcome=abandoned_outcome,
        ended_at=command.now,
    )
    first_sequence = run.last_event_sequence + 1
    abandoned_event = make_event(
        run,
        RunEventKind.ACTIVATION_ABANDONED,
        command.now,
        sequence=first_sequence,
        activation_id=activation.activation_id,
    )
    return abandoned, abandoned_event


def finalize_recovery(
    run: RunRecord,
    checkpoint: RunCheckpoint,
    command: RecoverActiveRun,
    claimed: bool,
    terminal_session_message_count: int,
    terminal_compaction: SessionCompaction | None,
) -> tuple[RunRecord, RunEvent]:
    """仅在结果已就绪且没有未决调用时完成恢复。"""
    if claimed:
        raise IrisRunRecoveryError(
            "outcome-ready recovery 不能忽略 unresolved durable claim",
            run_id=run.run_id,
        )
    if checkpoint.resumability is not CheckpointResumability.OUTCOME_READY:
        raise IrisRunRecoveryError(
            "finalize recovery 需要 outcome-ready checkpoint",
            run_id=run.run_id,
        )
    terminal_sequence = run.last_event_sequence + 2
    updated = replace_run(
        run,
        phase=RunPhase.TERMINAL,
        stop_reason=RunStopReason.COMPLETED,
        revision=run.revision + 1,
        current_activation_id=None,
        last_event_sequence=terminal_sequence,
        updated_at=command.now,
        finished_at=command.now,
        terminal_session_message_count=terminal_session_message_count,
        terminal_compaction=terminal_compaction,
    )
    terminal_event = make_event(
        updated,
        RunEventKind.RUN_TERMINAL,
        command.now,
        sequence=terminal_sequence,
        payload={"stop_reason": RunStopReason.COMPLETED.value},
    )
    return updated, terminal_event


def restart_recovery(
    run: RunRecord,
    checkpoint: RunCheckpoint,
    command: RecoverActiveRun,
    new_activation_id: str,
    ordinal: int,
) -> tuple[RunRecord, ActivationRecord, RunCheckpoint, RunEvent]:
    """创建恢复激活，将检查点绑定到新身份并保留未知结果状态。"""
    activation_next = ActivationRecord(
        activation_id=new_activation_id,
        run_id=run.run_id,
        ordinal=ordinal,
        kind=ActivationKind.RECOVER,
        status=ActivationStatus.ACTIVE,
        started_at=command.now,
    )
    rebound = checkpoint.model_copy(
        update={
            "sequence": checkpoint.sequence + 1,
            "activation_id": activation_next.activation_id,
            "resumability": (
                CheckpointResumability.BLOCKED_UNKNOWN
                if command.recovery_disposition is RecoveryDisposition.OUTCOME_UNKNOWN
                else CheckpointResumability.SAFE
            ),
        }
    )
    start_sequence = run.last_event_sequence + 2
    updated = replace_run(
        run,
        revision=run.revision + 1,
        current_activation_id=activation_next.activation_id,
        checkpoint_sequence=rebound.sequence,
        last_event_sequence=start_sequence,
        updated_at=command.now,
    )
    start_event = make_event(
        updated,
        RunEventKind.ACTIVATION_STARTED,
        command.now,
        sequence=start_sequence,
        activation_id=activation_next.activation_id,
    )
    return updated, activation_next, rebound, start_event
