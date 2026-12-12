"""运行、工具、人工交互与恢复的状态转换规则。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any, cast

from ..exceptions import IrisRunConflictError, IrisRunRecoveryError, IrisRunStateError
from ..hitl.models import (
    HumanInteraction,
    InteractionStatus,
    PermissionInteractionResponse,
    QuestionInteractionResponse,
    SubagentExpiryOwner,
)
from ..lifecycle import store as cmd
from ..lifecycle.history import ForkPoint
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
    RunToolCallRecord,
    RunUsage,
    SessionCompaction,
    SessionContextWindow,
    SessionToolResultProjection,
    SubagentRunLink,
    TokenUsage,
    ToolCallPhase,
)
from ..message import ImageBlock
from ..message.message import Msg, TextBlock, data_text
from ..tools.base import ToolErrorInfo, ToolResult


def advance(run: RunRecord, now: datetime, **changes: Any) -> RunRecord:
    """应用已由 store 验证的 run 状态增量。"""
    return run.model_copy(update={"revision": run.revision + 1, "updated_at": now, **changes})


def validate_run_input_transition(current: RunCheckpoint, replacement: RunCheckpoint) -> None:
    """输入归档只推进执行位置，保留步骤及其它 engine facts。"""
    if current.engine_cursor.get("position") != "before_input":
        raise IrisRunStateError("run input 只能从 before_input 提交")
    if replacement.engine_cursor != {**current.engine_cursor, "position": "before_model"}:
        raise IrisRunStateError("run input 只能推进到相同步骤的 before_model")


def commit_tool_usage(usage: RunUsage) -> RunUsage:
    """把已提交工具调用计数推进一次。"""
    return usage.model_copy(update={"tool_calls_committed": usage.tool_calls_committed + 1})


def add_model_failure_usage(usage: RunUsage, increment: TokenUsage | None) -> RunUsage:
    """终态事务结算未提交主模型响应的用量，不增加成功步骤数。"""
    if increment is None:
        return usage
    return usage.model_copy(update={"input_tokens": usage.input_tokens + increment.input_tokens,
                            "output_tokens": usage.output_tokens + increment.output_tokens,
                            "total_tokens": usage.total_tokens + increment.total_tokens})


def settle_activation(
    activation: ActivationRecord, *, outcome: ActivationOutcome, ended_at: datetime,
    status: ActivationStatus = ActivationStatus.SETTLED,
) -> ActivationRecord:
    """结算当前 active activation。"""
    return activation.model_copy(
        update={"status": status, "outcome": outcome, "ended_at": ended_at}
    )


def update_call(call: RunToolCallRecord, phase: ToolCallPhase,
                now: datetime, **changes: Any) -> RunToolCallRecord:
    """同步推进调用阶段、版本和更新时间。"""
    return call.model_copy(
        update={"phase": phase, "version": call.version + 1, "updated_at": now, **changes}
    )


def commit_tool_call(call: RunToolCallRecord, *, result: ToolResult,
                     now: datetime) -> RunToolCallRecord:
    """提交已获准的工具结果。"""
    return update_call(call, ToolCallPhase.COMMITTED, now, result=result, committed_at=now)


def require_revision(run: RunRecord, expected: int) -> None:
    """校验 run revision CAS。"""
    if run.revision != expected:
        raise IrisRunConflictError(
            "run revision 已变化", run_id=run.run_id, expected=expected, actual=run.revision
        )


def validate_active(run: RunRecord, command: cmd._ActiveCommand) -> None:
    """按原顺序检查运行版本、阶段和激活身份。"""
    require_revision(run, command.expected_run_revision)
    if run.phase is not RunPhase.ACTIVE:
        raise IrisRunStateError("command 要求 active run", run_id=run.run_id)
    validate_fence(run, command.activation_id)


def make_event(
    run: RunRecord, kind: RunEventKind, occurred_at: datetime, *, sequence: int,
    activation_id: str | None = None, step_index: int | None = None,
    correlation_id: str | None = None, payload: dict[str, Any] | None = None,
) -> RunEvent:
    """构造与 lifecycle mutation 同事务追加的 event。"""
    return RunEvent(run_id=run.run_id, session_id=run.session_id, sequence=sequence, kind=kind,
                    occurred_at=occurred_at, activation_id=activation_id, step_index=step_index,
                    correlation_id=correlation_id, payload={} if payload is None else payload)


def validate_checkpoint_replacement(
    run: RunRecord, current: RunCheckpoint, replacement: RunCheckpoint, activation_id: str,
    session_revision: int, usage: RunUsage,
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


def closed_interaction(interaction: HumanInteraction, now: datetime,
                       reason: str) -> HumanInteraction:
    """构造当前 open interaction 的 closed replacement。"""
    if interaction.status not in {InteractionStatus.PENDING, InteractionStatus.RESOLVED}:
        raise IrisRunStateError("run 当前 interaction 已关闭")
    return interaction.model_copy(
        update={"status": InteractionStatus.CLOSED, "version": interaction.version + 1,
                "closed_at": now, "close_reason": reason}
    )


def activation_outcome(stop_reason: RunStopReason) -> ActivationOutcome:
    """把 terminal stop reason 映射为 activation settlement outcome。"""
    return {
        RunStopReason.COMPLETED: ActivationOutcome.COMPLETED,
        RunStopReason.CANCELLED: ActivationOutcome.CANCELLED,
        RunStopReason.OUTCOME_UNKNOWN: ActivationOutcome.OUTCOME_UNKNOWN,
    }.get(stop_reason, ActivationOutcome.FAILED)


def build_initial_run(
    command: cmd.CreateRun, revision: int, message_count: int
) -> tuple[RunRecord, ActivationRecord, tuple[RunEvent, ...]]:
    """核对初始会话版本并构建首次激活和两个起始事件。"""
    run_id = cast(str, command.request.run_id)
    if command.initial_checkpoint.session_revision != revision:
        raise IrisRunConflictError("initial checkpoint session revision 不匹配", expected=revision,
                                   actual=command.initial_checkpoint.session_revision)

    activation = ActivationRecord(activation_id=command.start_activation_id, run_id=run_id,
                                  ordinal=1, kind=ActivationKind.START,
                                  status=ActivationStatus.ACTIVE, started_at=command.now)
    run = RunRecord(run_id=run_id, session_id=command.request.session_id, agent_id=command.agent_id,
                    request=command.request, options=command.options,
                    initial_session_message_count=message_count, phase=RunPhase.ACTIVE, revision=1,
                    current_activation_id=command.start_activation_id, usage=RunUsage(),
                    checkpoint_sequence=1, last_event_sequence=2, created_at=command.now,
                    started_at=command.now, updated_at=command.now)
    events = (
        make_event(run, RunEventKind.RUN_STARTED, command.now, sequence=1),
        make_event(run, RunEventKind.ACTIVATION_STARTED, command.now, sequence=2,
                   activation_id=activation.activation_id),
    )
    return run, activation, events


def build_resume(
    run: RunRecord, checkpoint: RunCheckpoint, interaction: HumanInteraction,
    command: cmd.ResumeWaitingRun, ordinal: int,
) -> tuple[RunRecord, ActivationRecord, RunCheckpoint, HumanInteraction, RunEvent]:
    """构建新激活并将原等待绑定到新的检查点。"""
    activation = ActivationRecord(activation_id=command.new_activation_id, run_id=run.run_id,
                                  ordinal=ordinal, kind=command.kind,
                                  status=ActivationStatus.ACTIVE, started_at=command.now)
    rebound = checkpoint.model_copy(
        update={"sequence": checkpoint.sequence + 1, "activation_id": activation.activation_id}
    )
    closed = closed_interaction(interaction, command.now, "resumed")
    event_sequence = run.last_event_sequence + 1
    updated = advance(run, command.now, phase=RunPhase.ACTIVE,
                      current_activation_id=activation.activation_id, pending_interaction_id=None,
                      checkpoint_sequence=rebound.sequence, last_event_sequence=event_sequence)
    event = make_event(updated, RunEventKind.ACTIVATION_STARTED, command.now,
                       sequence=event_sequence, activation_id=activation.activation_id)
    return updated, activation, rebound, closed, event


def build_reservation(run: RunRecord, checkpoint: RunCheckpoint,
                      command: cmd.ReserveModelStep) -> tuple[RunRecord, RunCheckpoint, RunEvent]:
    """同步推进预留计数与检查点，保留原执行位置。"""
    usage = run.usage.model_copy(
        update={"model_steps_reserved": run.usage.model_steps_reserved + 1}
    )
    updated_checkpoint = checkpoint.model_copy(
        update={"model_steps_reserved": usage.model_steps_reserved}
    )
    sequence = run.last_event_sequence + 1
    updated = advance(run, command.now, usage=usage, last_event_sequence=sequence)
    event = make_event(updated, RunEventKind.MODEL_STEP_RESERVED, command.now, sequence=sequence,
                       activation_id=command.activation_id,
                       step_index=usage.model_steps_reserved - 1)
    return updated, updated_checkpoint, event


def validate_step_usage(run: RunRecord, usage: RunUsage) -> None:
    """确认模型步只提交一次且没有新增预留。"""
    if usage.model_steps_reserved != run.usage.model_steps_reserved:
        raise IrisRunConflictError("model-step reserved counter 已变化", run_id=run.run_id)
    if usage.model_steps_committed != run.usage.model_steps_committed + 1:
        raise IrisRunStateError("model-step commit 必须恰好推进一个 committed counter")


def build_model_step(run: RunRecord, command: cmd.CommitModelStep) -> tuple[RunRecord, RunEvent]:
    """构造已提交的模型步和对应事件。"""
    sequence = run.last_event_sequence + 1
    updated = advance(run, command.now, usage=command.usage,
                      assistant_message=command.assistant_message,
                      checkpoint_sequence=command.checkpoint.sequence, last_event_sequence=sequence)
    event = make_event(updated, RunEventKind.MODEL_STEP_COMMITTED, command.now, sequence=sequence,
                       activation_id=command.activation_id,
                       step_index=command.usage.model_steps_committed - 1)
    return updated, event


def validate_resolution(run: RunRecord, interaction: HumanInteraction,
                        command: cmd.ResolveInteraction) -> None:
    """在判定重试之前核对当前等待和响应种类。"""
    if run.pending_interaction_id != interaction.interaction_id:
        raise IrisRunConflictError("interaction 已不再属于 run 当前等待")
    if interaction.request.prompt.kind != command.response.kind:
        raise IrisRunConflictError("interaction response kind 不匹配")


def build_resolution(
    run: RunRecord, interaction: HumanInteraction, command: cmd.ResolveInteraction
) -> tuple[RunRecord, HumanInteraction, RunEvent]:
    """对首次响应执行版本和期限检查，再构造已回答事实。"""
    require_revision(run, command.expected_run_revision)
    if interaction.version != command.expected_interaction_version:
        raise IrisRunConflictError("interaction version 已变化")
    if interaction.status is not InteractionStatus.PENDING:
        raise IrisRunStateError("只有 pending interaction 可以 resolve")
    if interaction.expires_at is not None and command.now >= interaction.expires_at:
        raise IrisRunStateError("interaction 已过期", interaction_id=interaction.interaction_id)
    resolved = interaction.model_copy(
        update={"status": InteractionStatus.RESOLVED, "response": command.response,
                "version": interaction.version + 1, "resolved_at": command.now}
    )
    sequence = run.last_event_sequence + 1
    updated = advance(run, command.now, last_event_sequence=sequence)
    event = make_event(updated, RunEventKind.INTERACTION_RESOLVED, command.now, sequence=sequence,
                       correlation_id=interaction.interaction_id)
    return updated, resolved, event


def validate_context_commit(run: RunRecord, current: RunCheckpoint,
                            replacement: RunCheckpoint) -> None:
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
    merged = sorted((*window.result_projections, *additions),
                    key=lambda item: (item.message_index, item.block_index))
    return window.model_copy(update={"result_projections": tuple(merged)})


def add_compaction_usage(usage: RunUsage, increment: TokenUsage) -> RunUsage:
    """在可信用量对象中只累计摘要调用三项 token 数。"""
    current = usage.compaction
    total = TokenUsage.model_construct(
        input_tokens=current.input_tokens + increment.input_tokens,
        output_tokens=current.output_tokens + increment.output_tokens,
        total_tokens=current.total_tokens + increment.total_tokens,
    )
    return usage.model_copy(update={"compaction": total})


def is_preflight_result(result: ToolResult) -> bool:
    """判断结果是否来自 executor 在 effect claim 前的明确短路。"""
    if not result.is_error or result.error is None:
        return False
    code = result.error.code
    return code in {
        "NOT_FOUND", "PERMISSION_ERROR", "TOOL_NOT_ALLOWED", "VALIDATION_ERROR", "CIRCUIT_OPEN"
    } or result.tool_name == "subagent" and code in {
        "SUBAGENT_CONFIG_ERROR", "SUBAGENT_WORKSPACE_DISJOINT", "SUBAGENT_PREPARE_ERROR"
    }


def validate_claim(run: RunRecord, call: RunToolCallRecord, command: cmd.ClaimToolCall) -> None:
    """先核对调用版本和指纹，再判断阶段和取消状态。"""
    if call.version != command.expected_tool_version:
        raise IrisRunConflictError("tool call version 已变化", tool_call_id=command.tool_call_id)
    if call.fingerprint != command.fingerprint:
        raise IrisRunConflictError(
            "tool call fingerprint 不匹配", tool_call_id=command.tool_call_id
        )
    if call.phase is not ToolCallPhase.PREPARED:
        raise IrisRunStateError("只有 prepared tool call 可以 claim")
    if run.cancellation_requested_at is not None:
        raise IrisRunStateError("已请求取消的 run 不接受新的 tool call claim")


def matches_tool_subject(interaction: HumanInteraction, tool: RunToolCallRecord) -> bool:
    """逐项核对交互工具身份、步骤和实际授权的调用内容。"""
    subject = interaction.request.tool_call
    return (
        interaction.tool_call_id == tool.tool_call_id
        and interaction.step_index == tool.step_index
        and subject.tool_call_id == tool.tool_call_id
        and subject.tool_name == tool.tool_name
        and subject.arguments == tool.arguments
        and subject.fingerprint == tool.fingerprint
    )


def _matches_interaction_result(interaction: HumanInteraction | None, tool_call: RunToolCallRecord,
                                result: ToolResult) -> bool:
    """只有已恢复的交互才能授权完全匹配的结果。"""
    if (
        interaction is None
        or interaction.status is not InteractionStatus.CLOSED
        or interaction.response is None
        or interaction.close_reason != "resumed"
    ):
        return False
    response = interaction.response
    if interaction.run_id != tool_call.run_id or not matches_tool_subject(interaction, tool_call):
        return False
    subject = interaction.request.tool_call
    if isinstance(response, QuestionInteractionResponse):
        expected = ToolResult(tool_use_id=subject.tool_call_id, tool_name=subject.tool_name,
                              content=[TextBlock(text=response.answer)],
                              data={"answer": response.answer})
        return result == expected
    if not isinstance(response, PermissionInteractionResponse) or response.decision != "reject":
        return False
    expected = ToolResult(tool_use_id=subject.tool_call_id, tool_name=subject.tool_name,
                          is_error=True,
                          error=ToolErrorInfo(code="USER_REJECTED", message="用户拒绝了工具调用"))
    return result == expected


def validate_tool_result(
    tool_call: RunToolCallRecord, command: cmd.CommitToolResult,
    lookup: Callable[[str], HumanInteraction | None],
) -> None:
    """检查结果身份，仅在需要交互授权时读取对应交互。"""
    if tool_call.version != command.expected_tool_version:
        raise IrisRunConflictError("tool call version 已变化", tool_call_id=command.tool_call_id)
    if command.result.tool_use_id != tool_call.tool_call_id:
        raise IrisRunConflictError("tool result identity 不匹配", tool_call_id=command.tool_call_id)
    if command.result.tool_name != tool_call.tool_name:
        raise IrisRunConflictError("tool result name 不匹配", tool_call_id=command.tool_call_id)
    if (
        tool_call.phase is ToolCallPhase.PREPARED
        and not is_preflight_result(command.result)
        and (
            tool_call.interaction_id is None
            or not _matches_interaction_result(
                lookup(tool_call.interaction_id), tool_call, command.result
            )
        )
    ):
        raise IrisRunStateError("可能包含副作用的工具结果必须先 claim")
    if tool_call.phase not in {ToolCallPhase.PREPARED, ToolCallPhase.CLAIMED}:
        raise IrisRunStateError("当前 tool call phase 不能提交 result")


def bind_interaction_tool(interaction: HumanInteraction,
                          interaction_tool: RunToolCallRecord | None) -> RunToolCallRecord:
    """核对完整工具主体并绑定当前交互。"""
    if interaction_tool is None or interaction_tool.phase is not ToolCallPhase.PREPARED:
        raise IrisRunConflictError("interaction 缺少对应 prepared tool call")
    if not matches_tool_subject(interaction, interaction_tool):
        raise IrisRunConflictError("interaction 与 prepared tool call subject 不匹配")
    if interaction_tool.interaction_id not in {None, interaction.interaction_id}:
        raise IrisRunConflictError("prepared tool call 已绑定其他 interaction")
    return interaction_tool.model_copy(update={"interaction_id": interaction.interaction_id})


def validate_parent_tool(
    run: RunRecord, tool: RunToolCallRecord, *, activation_id: str | None, tool_version: int,
    now: datetime,
) -> None:
    """检查本次 parent mutation 的 phase、fence 与受影响工具。"""
    expected_phase = RunPhase.WAITING if activation_id is None else RunPhase.ACTIVE
    if run.phase is not expected_phase:
        raise IrisRunStateError("Sub Agent parent phase 不匹配", run_id=run.run_id)
    validate_fence(run, activation_id)
    if run.cancellation_requested_at is not None:
        raise IrisRunStateError("parent 已请求取消", run_id=run.run_id)
    if run.options.limits.deadline_at is not None and now >= run.options.limits.deadline_at:
        raise IrisRunStateError("parent deadline 已到期", run_id=run.run_id)
    if tool.version != tool_version:
        raise IrisRunConflictError("tool call version 已变化", tool_call_id=tool.tool_call_id)
    if tool.phase is not ToolCallPhase.PREPARED or tool.tool_name != "subagent":
        raise IrisRunStateError("Sub Agent mutation 要求 prepared subagent tool")


def validate_proxy_binding(
    run: RunRecord, tool: RunToolCallRecord, link: SubagentRunLink, child: RunRecord,
    child_interaction: HumanInteraction, proxy: HumanInteraction,
) -> None:
    """核对新 proxy 与唯一 child 当前等待、父工具 subject 的关联。"""
    if child_interaction.status is not InteractionStatus.PENDING:
        raise IrisRunStateError("child 必须等待 pending interaction")
    origin = proxy.request.subagent_origin
    if (
        origin is None
        or origin.child_run_id != link.child_run_id
        or origin.child_interaction_id != child.pending_interaction_id
        or origin.child_interaction_id != child_interaction.interaction_id
    ):
        raise IrisRunConflictError("proxy origin 与 linked child interaction 不匹配")
    if (
        proxy.run_id != run.run_id
        or proxy.session_id != run.session_id
        or not matches_tool_subject(proxy, tool)
    ):
        raise IrisRunConflictError("proxy 与 parent prepared tool subject 不匹配")
    if proxy.status is not InteractionStatus.PENDING:
        raise IrisRunStateError("新 proxy 必须 pending")


def validate_current_proxy(
    run: RunRecord, tool: RunToolCallRecord, link: SubagentRunLink, proxy: HumanInteraction,
    expected_id: str | None,
) -> None:
    """核对当前 parent proxy 的 durable identity。"""
    origin = proxy.request.subagent_origin
    if (
        expected_id != run.pending_interaction_id
        or proxy.interaction_id != expected_id
        or tool.interaction_id != expected_id
        or origin is None
        or origin.child_run_id != link.child_run_id
    ):
        raise IrisRunConflictError("当前 subagent proxy identity 不匹配")


def validate_final_result(command: cmd.FinalizeSubagentResult, tool: RunToolCallRecord,
                          child: RunRecord) -> None:
    """Child terminal 是提交唯一 parent result 的前提。"""
    if child.phase is not RunPhase.TERMINAL:
        raise IrisRunStateError("child terminal 前不能提交 parent result")
    result = command.result
    if (result.tool_use_id, result.tool_name) != (tool.tool_call_id, tool.tool_name):
        raise IrisRunConflictError("subagent result identity 不匹配")
    if command.parent_activation_id is not None:
        if command.proxy_interaction_id is not None or command.resume_activation_id is not None:
            raise IrisRunStateError("ACTIVE finalize 不能包含 proxy/resume activation")
    elif command.resume_activation_id is None:
        raise IrisRunStateError("WAITING finalize 必须包含 fresh RESUME activation")


def validate_final_proxy(proxy: HumanInteraction, now: datetime) -> None:
    """回答完成或 child-owned 到期时允许关闭当前 proxy。"""
    if proxy.status is InteractionStatus.RESOLVED:
        return
    origin = proxy.request.subagent_origin
    if (
        proxy.status is InteractionStatus.PENDING
        and proxy.expires_at is not None
        and now >= proxy.expires_at
        and (
            origin.expiry_owner == SubagentExpiryOwner.CHILD_INTERACTION_EXPIRY
            or origin.expiry_owner == SubagentExpiryOwner.CHILD_EFFECTIVE_DEADLINE
            or origin.expiry_owner == SubagentExpiryOwner.OUTER_TOOL_TIMEOUT
        )
    ):
        return
    raise IrisRunStateError("proxy 尚未回答或未到 child-owned 期限")


def build_rebind(
    run: RunRecord, tool: RunToolCallRecord, checkpoint: RunCheckpoint,
    command: cmd.RebindSubagentProxy,
) -> tuple[RunRecord, RunCheckpoint, RunEvent]:
    """只推进等待身份和检查点序号，保留执行位置。"""
    proxy = command.pending_proxy
    rebound = checkpoint.model_copy(update={"sequence": checkpoint.sequence + 1})
    sequence = run.last_event_sequence + 1
    updated = advance(run, command.now, phase=RunPhase.WAITING, current_activation_id=None,
                      pending_interaction_id=proxy.interaction_id,
                      checkpoint_sequence=rebound.sequence, last_event_sequence=sequence)
    event = make_event(updated, RunEventKind.INTERACTION_SUSPENDED, command.now, sequence=sequence,
                       activation_id=command.parent_activation_id, step_index=tool.step_index,
                       correlation_id=proxy.interaction_id)
    return updated, rebound, event


def build_finalization(run: RunRecord, tool: RunToolCallRecord, command: cmd.FinalizeSubagentResult,
                       activation_id: str) -> tuple[RunRecord, RunToolCallRecord, list[RunEvent]]:
    """恢复等待中的父运行时先产生激活事件，再提交工具结果。"""
    events: list[RunEvent] = []
    if command.parent_activation_id is None:
        events.append(make_event(run, RunEventKind.ACTIVATION_STARTED, command.now,
                      sequence=run.last_event_sequence + 1, activation_id=activation_id))
    updated = advance(run, command.now, phase=RunPhase.ACTIVE, current_activation_id=activation_id,
                      pending_interaction_id=None, usage=commit_tool_usage(run.usage),
                      checkpoint_sequence=command.checkpoint.sequence,
                      last_event_sequence=run.last_event_sequence + len(events) + 1)
    events.append(make_event(updated, RunEventKind.TOOL_CALL_COMMITTED, command.now,
                  sequence=updated.last_event_sequence, activation_id=activation_id,
                  step_index=tool.step_index, correlation_id=tool.tool_call_id))
    committed = commit_tool_call(tool, result=command.result, now=command.now)
    return updated, committed, events


_OUTCOME_UNKNOWN_MESSAGE = (
    "工具调用已被 claim，但 run 终止时无法证明执行结果。不要盲目重试；"
    "仅当工具只读或幂等时重试，否则先核实外部状态或询问用户。"
)


_NOT_STARTED_MESSAGE = "工具调用在 run 终止前未开始，未产生工具副作用；如仍需要可以重试。"


def build_terminal_tool_closure(record: RunToolCallRecord, *,
                                now: datetime) -> tuple[RunToolCallRecord, Msg]:
    """按 durable claim phase 构造 terminal tool fact 与模型可见 closer。"""
    if record.phase is ToolCallPhase.CLAIMED:
        updated = update_call(record, ToolCallPhase.OUTCOME_UNKNOWN, now)
        error = ToolErrorInfo(
            code="TOOL_OUTCOME_UNKNOWN", message=_OUTCOME_UNKNOWN_MESSAGE, retryable=False
        )
    else:
        updated = record
        error = ToolErrorInfo(code="TOOL_NOT_STARTED", message=_NOT_STARTED_MESSAGE, retryable=True)
    result = ToolResult(
        tool_use_id=record.tool_call_id, tool_name=record.tool_name, is_error=True, error=error
    )
    return updated, result.to_msg()


def validate_fence(run: RunRecord, activation_id: str | None) -> None:
    """取消或结算时核对活动运行的激活身份。"""
    if activation_id != run.current_activation_id:
        raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)


def build_cancellation(run: RunRecord,
                       command: cmd.RequestCancellation) -> tuple[RunRecord, RunEvent]:
    """记录首次取消意图和事件，不结算运行。"""
    sequence = run.last_event_sequence + 1
    event = make_event(run, RunEventKind.CANCELLATION_REQUESTED, command.now, sequence=sequence,
                       activation_id=command.activation_id, payload={"reason": command.reason})
    updated = advance(run, command.now, cancellation_requested_at=command.now,
                      cancellation_reason=command.reason, last_event_sequence=sequence)
    return updated, event


def validate_finish(run: RunRecord, command: cmd.FinishRun) -> None:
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
    run: RunRecord, command: cmd.FinishRun, unknown_calls: list[RunToolCallRecord],
    message_count: int, compaction: SessionCompaction | None,
) -> tuple[RunRecord, tuple[RunEvent, ...]]:
    """按工具顺序写入未知结果事件，最后固定终态历史截点。"""
    sequence = run.last_event_sequence + len(unknown_calls) + 1
    updated = advance(run, command.now, phase=RunPhase.TERMINAL, stop_reason=command.stop_reason,
                      terminal_session_message_count=message_count, terminal_compaction=compaction,
                      usage=add_model_failure_usage(run.usage, command.model_failure_usage),
                      current_activation_id=None, pending_interaction_id=None,
                      assistant_message=command.assistant_message, error=command.error,
                      last_event_sequence=sequence, finished_at=command.now)
    unknown_events = tuple(
        make_event(updated, RunEventKind.TOOL_CALL_OUTCOME_UNKNOWN, command.now,
                   sequence=run.last_event_sequence + index,
                   activation_id=record.claim_activation_id, step_index=record.step_index,
                   correlation_id=record.tool_call_id)
        for index, record in enumerate(unknown_calls, start=1)
    )
    terminal_event = make_event(updated, RunEventKind.RUN_TERMINAL, command.now, sequence=sequence,
                                activation_id=command.activation_id,
                                payload={"stop_reason": command.stop_reason.value})
    return updated, (*unknown_events, terminal_event)


def validate_recovery(run: RunRecord, command: cmd.RecoverActiveRun) -> None:
    """核对待接管运行的版本和当前激活。"""
    require_revision(run, command.expected_run_revision)
    if run.phase is not RunPhase.ACTIVE:
        raise IrisRunStateError("只有 active run 可以执行 active recovery")
    validate_fence(run, command.expected_activation_id)


def build_abandonment(run: RunRecord, activation: ActivationRecord, command: cmd.RecoverActiveRun,
                      claimed: bool) -> tuple[ActivationRecord, RunEvent]:
    """核对未结算调用并构造原激活的放弃事件。"""
    if command.recovery_disposition is RecoveryDisposition.RESUME and claimed:
        raise IrisRunRecoveryError(
            "safe recovery 不能重放 unresolved durable claim", run_id=run.run_id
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
    abandoned = settle_activation(activation, status=ActivationStatus.ABANDONED,
                                  outcome=abandoned_outcome, ended_at=command.now)
    first_sequence = run.last_event_sequence + 1
    abandoned_event = make_event(run, RunEventKind.ACTIVATION_ABANDONED, command.now,
                                 sequence=first_sequence, activation_id=activation.activation_id)
    return abandoned, abandoned_event


def finalize_recovery(
    run: RunRecord, checkpoint: RunCheckpoint, command: cmd.RecoverActiveRun, claimed: bool,
    terminal_session_message_count: int, terminal_compaction: SessionCompaction | None,
) -> tuple[RunRecord, RunEvent]:
    """仅在结果已就绪且没有未决调用时完成恢复。"""
    if claimed:
        raise IrisRunRecoveryError(
            "outcome-ready recovery 不能忽略 unresolved durable claim", run_id=run.run_id
        )
    if checkpoint.resumability is not CheckpointResumability.OUTCOME_READY:
        raise IrisRunRecoveryError(
            "finalize recovery 需要 outcome-ready checkpoint", run_id=run.run_id
        )
    terminal_sequence = run.last_event_sequence + 2
    updated = advance(run, command.now, phase=RunPhase.TERMINAL,
                      stop_reason=RunStopReason.COMPLETED, current_activation_id=None,
                      last_event_sequence=terminal_sequence, finished_at=command.now,
                      terminal_session_message_count=terminal_session_message_count,
                      terminal_compaction=terminal_compaction)
    terminal_event = make_event(updated, RunEventKind.RUN_TERMINAL, command.now,
                                sequence=terminal_sequence,
                                payload={"stop_reason": RunStopReason.COMPLETED.value})
    return updated, terminal_event


def restart_recovery(
    run: RunRecord, checkpoint: RunCheckpoint, command: cmd.RecoverActiveRun,
    new_activation_id: str, ordinal: int,
) -> tuple[RunRecord, ActivationRecord, RunCheckpoint, RunEvent]:
    """创建恢复激活，将检查点绑定到新身份并保留未知结果状态。"""
    activation_next = ActivationRecord(activation_id=new_activation_id, run_id=run.run_id,
                                       ordinal=ordinal, kind=ActivationKind.RECOVER,
                                       status=ActivationStatus.ACTIVE, started_at=command.now)
    rebound = checkpoint.model_copy(
        update={
            "sequence": checkpoint.sequence + 1, "activation_id": activation_next.activation_id,
            "resumability": (
                CheckpointResumability.BLOCKED_UNKNOWN
                if command.recovery_disposition is RecoveryDisposition.OUTCOME_UNKNOWN
                else CheckpointResumability.SAFE
            ),
        }
    )
    start_sequence = run.last_event_sequence + 2
    updated = advance(run, command.now, current_activation_id=activation_next.activation_id,
                      checkpoint_sequence=rebound.sequence, last_event_sequence=start_sequence)
    start_event = make_event(updated, RunEventKind.ACTIVATION_STARTED, command.now,
                             sequence=start_sequence, activation_id=activation_next.activation_id)
    return updated, activation_next, rebound, start_event


def validate_context_window_initialization(current: SessionContextWindow | None,
                                           initial: SessionContextWindow | None) -> None:
    """首输入必须初始化窗口，后续输入只能复用已初始化窗口。"""
    if current is None:
        if initial is None:
            raise IrisRunStateError("首次输入必须提供 context window")
    elif initial is not None:
        raise IrisRunStateError("已有 context window 不能由后续输入替换")


def run_message_slice_bounds(run: RunRecord, *, session_message_count: int, after_count: int,
                             limit: int) -> tuple[int, int]:
    """在来源读取边界校验分页参数，并限定本 run 的半开消息区间。"""
    if limit <= 0:
        raise IrisRunStateError("limit 必须大于 0", limit=limit)
    end = (
        session_message_count
        if run.terminal_session_message_count is None
        else run.terminal_session_message_count
    )
    if not 0 <= after_count <= end:
        raise IrisRunStateError(
            "after_count 必须位于已提交消息范围内", run_id=run.run_id, after_count=after_count
        )
    start = max(after_count, run.initial_session_message_count)
    return start, min(start + limit, end)


def project_fork_point(run: RunRecord) -> ForkPoint:
    """将已通过来源筛选的 terminal run 投影为分支点。"""
    text = data_text(run.request.input)
    if not text.strip() and not isinstance(run.request.input, str):
        text = "\n".join(
            f"[image: {block.name or block.original.path.name}]"
            for block in run.request.input
            if isinstance(block, ImageBlock)
        )
    return ForkPoint(run_id=run.run_id, session_id=run.session_id, agent_id=run.agent_id,
                     input=text, stop_reason=cast(RunStopReason, run.stop_reason),
                     created_at=run.created_at, finished_at=cast(datetime, run.finished_at),
                     message_count=cast(int, run.terminal_session_message_count))


def validate_event_cursor(after_sequence: int, limit: int | None) -> None:
    """检查事件起点和可选的严格正整数页长。"""
    if after_sequence < 0:
        raise IrisRunStateError("after_sequence 不能小于 0", after_sequence=after_sequence)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise IrisRunStateError("limit 必须是正整数", limit=limit)
