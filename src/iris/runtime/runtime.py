"""从 durable cursor 推进一次 activation 的 low-level Agent engine。"""

# region imports
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from math import floor
from pathlib import Path
from typing import Any, cast

from opentelemetry import trace

from ..command.models import CommandStopReceipt, CommandStopSlot
from ..context import ContextBuildOutput, ContextBuildScope, ContextSnapshot
from ..context.source import render_context_snapshot
from ..context.working_memory import read_working_memory, render_working_memory
from ..exceptions import (
    HITLCheckpointInvalidError,
    IrisAPIConnectionError,
    IrisCancellationRequestedError,
    IrisCommandCleanupError,
    IrisContextCompactionError,
    IrisContextError,
    IrisError,
    IrisProviderError,
    IrisProviderStreamError,
    IrisProviderStreamInterruptedError,
    IrisRateLimitExceededError,
    IrisRunConflictError,
    IrisTodoError,
    IrisToolOutcomeUnknownError,
)
from ..hitl import (
    HumanInteractionRequest,
    PermissionPrompt,
    QuestionPrompt,
)
from ..lifecycle import (
    CheckpointResumability,
    RunErrorInfo,
    RuntimeExecutionOptions,
    SessionCompaction,
    SessionContextSnapshot,
    SessionContextWindow,
    TokenUsage,
    ToolErrorPolicy,
)
from ..message import (
    LLMRequest,
    LLMResponse,
    ModelResponseCancelled,
    ModelResponseCompleted,
    ModelResponseFailed,
    ModelUsageUpdated,
    Msg,
    ToolUseBlock,
)
from ..message.message import data_text
from ..observability.facts import bind_fact_step, record_source_adoption
from ..providers.protocols import streaming_provider_for
from ..todo import TodoSnapshot, TodoStatus
from ..todo.context import render_todo_context
from ..todo.document import read_todo
from ..tools import (
    CancellationSignal,
    PreparedToolCall,
    ReadFileState,
    ToolBatchPlan,
    ToolRegistryView,
    ToolResult,
)
from ..tools._execution_control import ToolExecutionControlSlot
from ..tools.base import ToolTimeoutOwner
from ..tools.subagent import ChildWaiting, SubagentParentCall, SubagentTool
from ..utils.sources import SourceDocument
from ._compaction_summary import (
    consume_summary_response,
    next_summary_batch,
    serialize_history,
)
from ._context_diagnostics import ContextPreparationRecorder
from ._context_projection import project_context_request, replay_context_request
from ._context_refs import with_context_refs
from ._prompts import render_prompt, snapshot_prompts
from ._request_measurement import MeasuredRequest, measure_request
from ._tool_context import ToolContextSelection, select_tool_context
from .commit import (
    CommitPortToolEffectGuard,
    RuntimeCommitPort,
    RuntimeCompactionCommit,
    RuntimeContextProjectionCommit,
    RuntimeModelStepCommit,
    RuntimeRunInputCommit,
    RuntimeSuspension,
    RuntimeSuspensionResult,
    RuntimeToolCall,
    RuntimeToolResultCommit,
    ToolCallClaim,
    build_runtime_tool_call,
)
from .compaction import project_history, select_compaction_end
from .diagnostics import ContextDecision
from .environment import RuntimeEnvironment
from .memory_context import load_context_windows, select_context_window
from .models import (
    RuntimeActivationInput,
    RuntimeActivationOutcome,
    RuntimeActivationResult,
    RuntimeApprovedToolCall,
    RuntimeCursor,
)
from .steering import RuntimeSteeringPort
from .streaming import (
    RuntimeEventSink,
    _LiveToolEffectGuard,
    _runtime_stream_event,
)
from .tool_bridge import ToolBridge

# endregion

_MAX_PARALLEL_TOOL_CALLS = 8
_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _ModelStepAdvance:
    """一次已提交模型步骤及其同进程工具计划。"""

    cursor: RuntimeCursor
    plan: ToolBatchPlan | None = None


@dataclass(frozen=True, slots=True)
class _ToolCompletion:
    """已确认工具结果及在收回结果前是否耗尽单次期限。"""

    result: ToolResult
    timed_out: bool


async def _execute_tool_with_timeout(
    operation: Awaitable[ToolResult], timeout: float | None, owner: ToolTimeoutOwner
) -> _ToolCompletion:
    """有限 IO 可能延后响应取消，但不能把已过期限的调用误判为正常完成。"""
    if owner is ToolTimeoutOwner.TOOL:
        return _ToolCompletion(await operation, False)
    budget = asyncio.timeout(timeout)
    async with budget:
        result = await operation
    return _ToolCompletion(result, budget.expired())


def _task_cancellation_pending() -> bool:
    """已收回的工具结果不清除当前执行任务尚未传播的取消意图。"""
    return cast(asyncio.Task[object], asyncio.current_task()).cancelling() > 0


class _RuntimeSinkEmissionError(Exception):
    """标记 model event sink error，使其绕过 provider error 归一化。"""

    def __init__(self, error: Exception) -> None:
        super().__init__(str(error))
        self.error = error


class AgentRuntime:
    """执行一次 activation inner loop；不拥有 logical-run lifecycle。"""

    def __init__(self, environment: RuntimeEnvironment) -> None:
        """创建绑定完整构造期环境的 Agent runtime。

        Args:
            environment (RuntimeEnvironment): 已装配且与 runtime 同生命周期的依赖环境。
        """
        self.environment = environment

    async def execute(
        self,
        activation: RuntimeActivationInput,
        *,
        commits: RuntimeCommitPort,
        cancellation: CancellationSignal,
        steering: RuntimeSteeringPort | None = None,
        stream_sink: RuntimeEventSink | None = None,
    ) -> RuntimeActivationResult:
        """按 durable cursor 分阶段推进唯一的 model/tool inner loop。

        阶段边界由 cursor 位置驱动，只有对应事实提交成功后才进入下一阶段。

        Args:
            activation (RuntimeActivationInput): 本次推进的可信 activation 输入。
            commits (RuntimeCommitPort): Required durable fact 提交端口。
            cancellation (CancellationSignal): Activation-scope 取消信号。
            steering (RuntimeSteeringPort | None): 可选瞬时输入端口。
            stream_sink (RuntimeEventSink | None): 可选同步 live event sink。

        Returns:
            RuntimeActivationResult: 当前 activation 的 engine outcome。
        """
        # --- 1. 恢复 activation 现场 ---
        # 从 checkpoint 还原工具共享状态，并保留本次 resume 的 HITL 投影。
        cursor = activation.cursor
        self.environment.tool_bridge.restore_read_state(
            activation.session_id,
            cursor.read_state,
        )
        interaction_projection = activation.interaction_projection
        plan: ToolBatchPlan | None = None

        while True:
            with (
                self.environment.observability.bind({"iris.step.index": cursor.step_index}),
                bind_fact_step(cursor.step_index),
            ):
                # --- 2. 收口 activation 状态 ---
                # 先兑现已提交的最终结果；未完成时再检查取消与截止时间。
                if cursor.position == "outcome_ready":
                    return RuntimeActivationResult(
                        outcome=RuntimeActivationOutcome.COMPLETED,
                        cursor=cursor,
                        assistant_message=cursor.assistant_message,
                    )
                if _activation_cancelled(commits, cancellation):
                    return RuntimeActivationResult(
                        outcome=RuntimeActivationOutcome.CANCELLED,
                        cursor=cursor,
                        assistant_message=cursor.assistant_message,
                    )
                if _deadline_expired(commits):
                    return RuntimeActivationResult(
                        outcome=RuntimeActivationOutcome.DEADLINE_EXCEEDED,
                        cursor=cursor,
                        assistant_message=cursor.assistant_message,
                    )

                # --- 3. 归档本轮输入 ---
                # 读取与渲染只发生在输入阶段；提交后的恢复直接沿历史继续。
                if cursor.position == "before_input":
                    input_outcome = await self._prepare_run_input(
                        activation=activation,
                        cursor=cursor,
                        commits=commits,
                        cancellation=cancellation,
                    )
                    if isinstance(input_outcome, RuntimeActivationResult):
                        return input_outcome
                    cursor = input_outcome
                    continue

                # --- 4. 执行模型阶段 ---
                # before_model 只推进一次模型调用，成功后转入工具批次或结果终态。
                if cursor.position == "before_model":
                    model_outcome = await self._execute_model_step(
                        activation=activation,
                        cursor=cursor,
                        commits=commits,
                        cancellation=cancellation,
                        steering=steering,
                        stream_sink=stream_sink,
                    )
                    if isinstance(model_outcome, RuntimeActivationResult):
                        return model_outcome
                    cursor = model_outcome.cursor
                    plan = model_outcome.plan
                    continue

                # --- 4. 预检工具批次 ---
                # 为当前 assistant 消息重建执行计划，并校验恢复投影与 cursor 是否一致。
                if plan is None:
                    _emit_tool_preparing(
                        stream_sink,
                        activation=activation,
                        cursor=cursor,
                        tool_calls=cursor.tool_calls[cursor.next_tool_index :],
                        start_ordinal=cursor.next_tool_index + 1,
                    )
                    plan = self._prepare_tool_plan(
                        assistant_message=cast(Msg, cursor.assistant_message),
                        commits=commits,
                        interaction_projection=interaction_projection,
                        session_id=activation.session_id,
                        run_id=activation.run_id,
                        agent_id=self.environment.agent_config.name,
                        workspace_root=self.environment.workspace_root,
                        permission_mode=self.environment.agent_config.permissions.writes,
                        metadata={"activation_id": activation.activation_id},
                        visible_tool_names=cursor.visible_tool_names,
                        cancellation=cancellation,
                    )
                if interaction_projection is not None:
                    prepared_subject = plan.calls[cursor.next_tool_index]
                    _validate_interaction_projection(
                        interaction_projection,
                        build_runtime_tool_call(
                            activation=activation,
                            cursor=cursor,
                            prepared=prepared_subject,
                            workspace_root=self.environment.workspace_root,
                        ),
                        prepared_subject.human_request,
                    )

                # --- 5. 执行安全并发窗口 ---
                # RETURN_TO_MODEL 仅并发连续安全调用，结果仍按模型原始顺序提交。
                if (
                    interaction_projection is None
                    and activation.options.tool_error_policy is ToolErrorPolicy.RETURN_TO_MODEL
                ):
                    window = _parallel_tool_window(
                        start=cursor.next_tool_index,
                        calls=plan.calls,
                        tool_bridge=self.environment.tool_bridge,
                    )
                    if window:
                        window_outcome = await self._execute_parallel_tool_window(
                            activation=activation,
                            cursor=cursor,
                            window=window,
                            commits=commits,
                            cancellation=cancellation,
                            steering=steering,
                            stream_sink=stream_sink,
                        )
                        if isinstance(window_outcome, RuntimeActivationResult):
                            return window_outcome
                        cursor = window_outcome
                        continue

                # --- 6. 处理当前工具交互 ---
                # 串行路径先消费 HITL 投影；缺少人工决定时在当前批次挂起。
                prepared = plan.calls[cursor.next_tool_index]
                approved_projection: RuntimeApprovedToolCall | None = None
                projected_result: ToolResult | None = None
                # projection 已绑定当前 durable subject；刷新后的 ALLOW/DENY 不再产生 gate。
                if isinstance(interaction_projection, ToolResult):
                    projected_result = interaction_projection
                    interaction_projection = None
                elif isinstance(interaction_projection, RuntimeApprovedToolCall):
                    approved_projection = interaction_projection
                    interaction_projection = None
                elif prepared.human_request is not None:
                    return self._suspend_existing_batch(
                        activation=activation,
                        cursor=cursor,
                        plan=plan.calls,
                        prepared=prepared,
                        commits=commits,
                    )

                # --- 7. 取得当前工具结果 ---
                # 优先复用投影或预检结果，否则在 effect guard 保护下执行真实工具。
                subagent_call: SubagentParentCall | None = None
                tool_timed_out = False
                execution_control = ToolExecutionControlSlot()
                if projected_result is not None:
                    result = projected_result
                    self._record_tool_decision(
                        prepared,
                        "interaction",
                        code=result.error.code if result.error is not None else None,
                    )
                    claim = None
                    tool_call = build_runtime_tool_call(
                        activation=activation,
                        cursor=cursor,
                        prepared=prepared,
                        workspace_root=self.environment.workspace_root,
                    )
                elif prepared.preflight_result is not None:
                    result = prepared.preflight_result
                    self._record_tool_decision(
                        prepared,
                        "preflight",
                        code=result.error.code if result.error is not None else None,
                    )
                    claim = None
                    tool_call = build_runtime_tool_call(
                        activation=activation,
                        cursor=cursor,
                        prepared=prepared,
                        workspace_root=self.environment.workspace_root,
                    )
                elif isinstance(prepared.tool, SubagentTool):
                    call = SubagentParentCall(activation.run_id, prepared.tool_use.id)
                    linked = commits.load_subagent_link(tool_call_id=prepared.tool_use.id)
                    if stream_sink is not None and linked is None:
                        stream_sink.emit(
                            _runtime_stream_event(
                                "tool.started",
                                run_id=activation.run_id,
                                session_id=activation.session_id,
                                activation_id=activation.activation_id,
                                step_index=cursor.step_index,
                                tool_call_id=prepared.tool_use.id,
                                tool_name=prepared.tool_use.name,
                                tool_ordinal=cursor.next_tool_index + 1,
                            )
                        )
                    outcome = await self.environment.tool_bridge.execute_subagent_prepared(
                        prepared,
                        session_id=activation.session_id,
                        run_id=activation.run_id,
                        agent_id=self.environment.agent_config.name,
                        workspace_root=self.environment.workspace_root,
                        permission_mode=self.environment.agent_config.permissions.writes,
                        metadata={"activation_id": activation.activation_id},
                        cancellation=cancellation,
                        approved_tool_call_id=prepared.tool_use.id
                        if approved_projection is not None
                        else None,
                        linked_continuation=linked is not None,
                    )
                    if _activation_cancelled(commits, cancellation):
                        return RuntimeActivationResult(
                            outcome=RuntimeActivationOutcome.CANCELLED,
                            cursor=cursor,
                            assistant_message=cursor.assistant_message,
                            stop_receipt=self._stop_receipt(
                                activation.run_id, prepared.tool_use.id
                            ),
                            stop_call_id=prepared.tool_use.id,
                        )
                    if _deadline_expired(commits):
                        return RuntimeActivationResult(
                            outcome=RuntimeActivationOutcome.DEADLINE_EXCEEDED,
                            cursor=cursor,
                            assistant_message=cursor.assistant_message,
                            stop_receipt=self._stop_receipt(
                                activation.run_id, prepared.tool_use.id
                            ),
                            stop_call_id=prepared.tool_use.id,
                        )
                    if isinstance(outcome, ChildWaiting):
                        self.environment.command_stop_slots.pop(
                            (activation.run_id, prepared.tool_use.id), None
                        )
                        suspended = commits.rebind_subagent_proxy(
                            call=call, waiting=outcome, cursor=cursor
                        )
                        return RuntimeActivationResult(
                            outcome=RuntimeActivationOutcome.SUSPENDED,
                            cursor=suspended.cursor,
                            assistant_message=cursor.assistant_message,
                            suspension=suspended.interaction,
                        )
                    result = outcome
                    claim = None
                    tool_call = build_runtime_tool_call(
                        activation=activation,
                        cursor=cursor,
                        prepared=prepared,
                        workspace_root=self.environment.workspace_root,
                    )
                    if commits.load_subagent_link(tool_call_id=prepared.tool_use.id) is not None:
                        subagent_call = call
                else:
                    if _activation_cancelled(commits, cancellation):
                        return RuntimeActivationResult(
                            outcome=RuntimeActivationOutcome.CANCELLED,
                            cursor=cursor,
                            assistant_message=cursor.assistant_message,
                        )
                    durable_guard = CommitPortToolEffectGuard(
                        activation=activation,
                        cursor=cursor,
                        commits=commits,
                        workspace_root=self.environment.workspace_root,
                        interaction_id=(
                            approved_projection.interaction_id
                            if approved_projection is not None
                            else None
                        ),
                    )
                    guard = (
                        _LiveToolEffectGuard(
                            guard=durable_guard,
                            sink=stream_sink,
                            activation=activation,
                            step_index=cursor.step_index,
                            tool_ordinal=cursor.next_tool_index + 1,
                        )
                        if stream_sink is not None
                        else durable_guard
                    )
                    timeout = _tool_timeout_seconds(activation, commits)
                    try:
                        operation = self.environment.tool_bridge.execute_prepared(
                            prepared,
                            session_id=activation.session_id,
                            run_id=activation.run_id,
                            agent_id=self.environment.agent_config.name,
                            workspace_root=self.environment.workspace_root,
                            permission_mode=self.environment.agent_config.permissions.writes,
                            metadata={"activation_id": activation.activation_id},
                            cancellation=cancellation,
                            effect_guard=guard,
                            approved_tool_call_id=(
                                prepared.tool_use.id if approved_projection is not None else None
                            ),
                            tool_timeout_seconds=activation.options.tool_timeout_seconds,
                            execution_control=execution_control,
                        )
                        completion = await _execute_tool_with_timeout(
                            operation, timeout, prepared.timeout_owner
                        )
                        result, tool_timed_out = completion.result, completion.timed_out
                    except IrisToolOutcomeUnknownError as error:
                        return _unknown_tool_outcome(
                            cursor,
                            prepared,
                            error.message,
                            stop_receipt=error.stop_receipt,
                            stop_slot=self.environment.command_stop_slots.get(
                                (activation.run_id, prepared.tool_use.id)
                            ),
                        )
                    except IrisCancellationRequestedError:
                        if guard.claim_for(prepared.tool_use.id) is not None:
                            return _unknown_tool_outcome(
                                cursor,
                                prepared,
                                "工具 claim 后收到取消",
                                stop_slot=self.environment.command_stop_slots.get(
                                    (activation.run_id, prepared.tool_use.id)
                                ),
                            )
                        return RuntimeActivationResult(
                            outcome=RuntimeActivationOutcome.CANCELLED,
                            cursor=cursor,
                            assistant_message=cursor.assistant_message,
                        )
                    except TimeoutError:
                        if guard.claim_for(prepared.tool_use.id) is not None:
                            return _unknown_tool_outcome(
                                cursor,
                                prepared,
                                "工具 claim 后执行超时",
                                stop_slot=self.environment.command_stop_slots.get(
                                    (activation.run_id, prepared.tool_use.id)
                                ),
                            )
                        if _deadline_expired(commits):
                            return RuntimeActivationResult(
                                outcome=RuntimeActivationOutcome.DEADLINE_EXCEEDED,
                                cursor=cursor,
                                assistant_message=cursor.assistant_message,
                            )
                        return RuntimeActivationResult(
                            outcome=RuntimeActivationOutcome.FAILED,
                            cursor=cursor,
                            assistant_message=cursor.assistant_message,
                            error=RunErrorInfo(
                                code="TOOL_TIMEOUT",
                                message="工具执行超时",
                                source="tool",
                            ),
                        )
                    claim = guard.claim_for(prepared.tool_use.id)
                    tool_call = guard.call_for(prepared.tool_use.id) or build_runtime_tool_call(
                        activation=activation,
                        cursor=cursor,
                        prepared=prepared,
                        workspace_root=self.environment.workspace_root,
                    )

                # --- 8. 提交工具结果并收口 ---
                # durable commit 成功后才推进 cursor，再处理取消或 STOP 失败策略。
                batch_assistant = cursor.assistant_message
                stop_slot = self.environment.command_stop_slots.get(
                    (activation.run_id, prepared.tool_use.id)
                )
                control_error = _tool_completion_control(
                    tool_timed_out, execution_control, stop_slot
                )
                cursor = await self._commit_tool_result(
                    activation=activation,
                    cursor=cursor,
                    commits=commits,
                    tool_call=tool_call,
                    claim=claim,
                    result=result,
                    cancellation=cancellation,
                    steering=None if control_error is not None else steering,
                    stream_sink=stream_sink,
                    subagent_call=subagent_call,
                )
                receipt = None if stop_slot is None else stop_slot.receipt
                cleanup_error = None if stop_slot is None else stop_slot.cleanup_error
                receipt_call_id = (
                    prepared.tool_use.id
                    if receipt is not None or cleanup_error is not None
                    else None
                )
                control_outcome = _post_tool_control_outcome(
                    cursor=cursor,
                    assistant_message=batch_assistant,
                    run_cancelled=_activation_cancelled(commits, cancellation),
                    deadline_expired=_deadline_expired(commits),
                    error=control_error,
                    stop_receipt=receipt,
                    stop_call_id=prepared.tool_use.id,
                    cleanup_error=cleanup_error,
                )
                if control_outcome is not None:
                    return control_outcome
                if _stops_on_tool_error(result, activation.options.tool_error_policy):
                    return RuntimeActivationResult(
                        outcome=RuntimeActivationOutcome.FAILED,
                        cursor=cursor,
                        assistant_message=batch_assistant,
                        error=_tool_run_error(result),
                        stop_receipt=receipt,
                        stop_call_id=receipt_call_id,
                    )
                self.environment.command_stop_slots.pop(
                    (activation.run_id, prepared.tool_use.id), None
                )

    def _stop_receipt(self, run_id: str, call_id: str) -> CommandStopReceipt | None:
        """只读取当前调用的进程内停止事实，不从历史结果推断。"""
        slot = self.environment.command_stop_slots.get((run_id, call_id))
        return None if slot is None else slot.receipt

    def _prepare_tool_plan(
        self,
        *,
        assistant_message: Msg,
        commits: RuntimeCommitPort,
        session_id: str,
        run_id: str,
        agent_id: str,
        workspace_root: Path,
        permission_mode: str,
        metadata: Mapping[str, Any] | None,
        visible_tool_names: tuple[str, ...],
        cancellation: CancellationSignal,
        interaction_projection: ToolResult | RuntimeApprovedToolCall | None = None,
    ) -> ToolBatchPlan:
        """在任何 outer permission 前识别 linked/已回答调用，保留原模型顺序。"""
        bridge = self.environment.tool_bridge
        allowed_names = bridge.callable_names(visible_tool_names)
        subagent_names = {
            name
            for tool in bridge.tool_view.available_tools
            if isinstance(tool, SubagentTool)
            for name in (tool.name, *tool.definition.aliases)
            if name in allowed_names
        }
        projected_id = (
            interaction_projection.tool_use_id
            if isinstance(interaction_projection, ToolResult)
            else interaction_projection.tool_call_id
            if interaction_projection is not None
            else None
        )
        continuations = {
            call.id
            for call in assistant_message.tool_calls
            if call.name in subagent_names
            and (
                commits.load_subagent_link(tool_call_id=call.id) is not None
                or call.id == projected_id
            )
        }
        context = dict(
            session_id=session_id,
            run_id=run_id,
            agent_id=agent_id,
            workspace_root=workspace_root,
            permission_mode=permission_mode,
            metadata=metadata,
            cancellation=cancellation,
        )
        if not continuations:
            return bridge.preflight_once(
                assistant_message=assistant_message,
                visible_tool_names=visible_tool_names,
                **context,
            )
        calls = []
        for call in assistant_message.tool_calls:
            if call.id in continuations:
                calls.append(bridge.prepare_subagent_continuation(call, **context))
            else:
                calls.extend(
                    bridge.preflight_once(
                        assistant_message=assistant_message.model_copy(update={"content": [call]}),
                        visible_tool_names=visible_tool_names,
                        **context,
                    ).calls
                )
        return ToolBatchPlan(calls=tuple(calls))

    async def _execute_parallel_tool_window(
        self,
        *,
        activation: RuntimeActivationInput,
        cursor: RuntimeCursor,
        window: Sequence[tuple[int, PreparedToolCall]],
        commits: RuntimeCommitPort,
        cancellation: CancellationSignal,
        steering: RuntimeSteeringPort | None,
        stream_sink: RuntimeEventSink | None,
    ) -> RuntimeCursor | RuntimeActivationResult:
        """执行一个有界安全窗口，并按模型 ordinal 提交结果。"""
        prepared_calls = [prepared for _, prepared in window]
        self.environment.tool_bridge._initialize_parallel_read_state(
            activation.session_id,
            prepared_calls,
        )
        durable_guards = [
            CommitPortToolEffectGuard(
                activation=activation,
                cursor=cursor,
                commits=commits,
                workspace_root=self.environment.workspace_root,
                tool_index=tool_index,
            )
            for tool_index, _ in window
        ]
        guards = [
            (
                _LiveToolEffectGuard(
                    guard=guard,
                    sink=stream_sink,
                    activation=activation,
                    step_index=cursor.step_index,
                    tool_ordinal=tool_index + 1,
                )
                if stream_sink is not None
                else guard
            )
            for (tool_index, _), guard in zip(window, durable_guards, strict=True)
        ]
        tasks: list[asyncio.Task[_ToolCompletion]] = []
        controls = [ToolExecutionControlSlot() for _ in window]
        runtime_cancelled_tasks: set[asyncio.Task[_ToolCompletion]] = set()
        timeout = _tool_timeout_seconds(activation, commits)
        for (_, prepared), guard, control in zip(window, guards, controls, strict=True):
            operation = self.environment.tool_bridge.execute_prepared(
                prepared,
                session_id=activation.session_id,
                run_id=activation.run_id,
                agent_id=self.environment.agent_config.name,
                workspace_root=self.environment.workspace_root,
                permission_mode=self.environment.agent_config.permissions.writes,
                metadata={"activation_id": activation.activation_id},
                cancellation=cancellation,
                effect_guard=guard,
                tool_timeout_seconds=activation.options.tool_timeout_seconds,
                execution_control=control,
            )
            tasks.append(
                asyncio.create_task(
                    _execute_tool_with_timeout(operation, timeout, prepared.timeout_owner)
                )
            )

        task_offsets = {task: offset for offset, task in enumerate(tasks)}
        pending = set(tasks)
        first_stop: tuple[int, BaseException] | None = None
        stop_run_cancelled = False
        stop_deadline_expired = False
        external_cancellation: asyncio.CancelledError | None = None
        try:
            while pending:
                done, remaining = await asyncio.wait(
                    pending,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if first_stop is None:
                    # 同一完成批次按 ordinal 锁定首因；后来取消 sibling 的异常不能覆盖它。
                    for task in sorted(done, key=task_offsets.__getitem__):
                        offset = task_offsets[task]
                        try:
                            completion = task.result()
                        except BaseException as error:
                            first_stop = (offset, error)
                            break
                        stop_slot = self.environment.command_stop_slots.get(
                            (activation.run_id, window[offset][1].tool_use.id)
                        )
                        control_error = _tool_completion_control(
                            completion.timed_out, controls[offset], stop_slot
                        )
                        if control_error is None and _activation_cancelled(commits, cancellation):
                            control_error = IrisCancellationRequestedError("工具窗口已取消")
                        if control_error is None and _deadline_expired(commits):
                            control_error = TimeoutError("run deadline")
                        if control_error is not None:
                            first_stop = (offset, control_error)
                            break
                    if first_stop is not None:
                        stop_run_cancelled = _activation_cancelled(commits, cancellation)
                        stop_deadline_expired = _deadline_expired(commits)
                if first_stop is not None:
                    newly_cancelled = remaining - runtime_cancelled_tasks
                    runtime_cancelled_tasks.update(remaining)
                    for task in newly_cancelled:
                        task.cancel()
                pending = remaining
        except asyncio.CancelledError as error:
            external_cancellation = error
            pending = {task for task in tasks if not task.done()}
            newly_cancelled = pending - runtime_cancelled_tasks
            runtime_cancelled_tasks.update(pending)
            for task in newly_cancelled:
                task.cancel()
            # 不重复向 child 转发取消；有限 IO 必须先收回，随后按 ordinal 提交已知前缀。
            while pending:
                try:
                    _, pending = await asyncio.wait(pending)
                except asyncio.CancelledError:
                    continue

        result_slots: list[_ToolCompletion | BaseException] = []
        for task in tasks:
            try:
                result_slots.append(task.result())
            except BaseException as error:
                result_slots.append(error)

        command_slots = [
            self.environment.command_stop_slots.get((activation.run_id, prepared.tool_use.id))
            for _, prepared in window
        ]
        cleanup_offset = next(
            (
                offset
                for offset, slot in enumerate(command_slots)
                if slot is not None and slot.cleanup_error is not None
            ),
            None,
        )
        stop_offset = (
            cleanup_offset
            if cleanup_offset is not None
            else (first_stop[0] if first_stop is not None else None)
        )
        stop_slot = None if stop_offset is None else command_slots[stop_offset]
        settlement_error = None if first_stop is None else first_stop[1]
        receipt = None if stop_slot is None else stop_slot.receipt
        cleanup_error = None if stop_slot is None else stop_slot.cleanup_error
        if isinstance(settlement_error, IrisToolOutcomeUnknownError):
            receipt = receipt or settlement_error.stop_receipt
        if isinstance(settlement_error, IrisCommandCleanupError):
            cleanup_error = cleanup_error or settlement_error
        stop_call_id = (
            window[stop_offset][1].tool_use.id
            if stop_offset is not None and (receipt is not None or cleanup_error is not None)
            else None
        )
        committed_cursor = cursor
        interrupted = False
        for offset, slot in enumerate(result_slots):
            if isinstance(slot, BaseException):
                interrupted = True
                break
            _, prepared = window[offset]
            guard = guards[offset]
            tool_call = guard.call_for(prepared.tool_use.id) or build_runtime_tool_call(
                activation=activation,
                cursor=cursor,
                prepared=prepared,
                workspace_root=self.environment.workspace_root,
                ordinal=window[offset][0] + 1,
            )
            committed_cursor = await self._commit_tool_result(
                activation=activation,
                cursor=committed_cursor,
                commits=commits,
                tool_call=tool_call,
                claim=guard.claim_for(prepared.tool_use.id),
                result=slot.result,
                cancellation=cancellation,
                steering=None
                if first_stop is not None or external_cancellation is not None
                else steering,
                stream_sink=stream_sink,
            )

        if external_cancellation is not None:
            raise external_cancellation
        if _task_cancellation_pending():
            raise asyncio.CancelledError
        if settlement_error is not None and not isinstance(
            settlement_error,
            (
                IrisCancellationRequestedError,
                IrisToolOutcomeUnknownError,
                IrisCommandCleanupError,
                TimeoutError,
            ),
        ):
            raise settlement_error

        if interrupted:
            committed_count = committed_cursor.next_tool_index - cursor.next_tool_index
            for offset in range(committed_count, len(window)):
                prepared = window[offset][1]
                if guards[offset].claim_for(prepared.tool_use.id) is not None:
                    unknown = _unknown_tool_outcome(
                        committed_cursor,
                        prepared,
                        "并发工具窗口存在未提交的 claimed 调用",
                        stop_receipt=receipt,
                    )
                    return unknown.model_copy(
                        update={"cleanup_error": cleanup_error, "stop_call_id": stop_call_id}
                    )

        control_outcome = _post_tool_control_outcome(
            cursor=committed_cursor,
            assistant_message=cursor.assistant_message,
            run_cancelled=(
                stop_run_cancelled
                if first_stop is not None
                else _activation_cancelled(commits, cancellation)
            ),
            deadline_expired=(
                stop_deadline_expired if first_stop is not None else _deadline_expired(commits)
            ),
            error=settlement_error,
            stop_receipt=receipt,
            stop_call_id=stop_call_id,
            cleanup_error=cleanup_error,
        )
        if control_outcome is not None:
            return control_outcome
        for _, prepared in window:
            self.environment.command_stop_slots.pop((activation.run_id, prepared.tool_use.id), None)
        return committed_cursor

    async def _commit_tool_result(
        self,
        *,
        activation: RuntimeActivationInput,
        cursor: RuntimeCursor,
        commits: RuntimeCommitPort,
        tool_call: RuntimeToolCall,
        claim: ToolCallClaim | None,
        result: ToolResult,
        cancellation: CancellationSignal,
        steering: RuntimeSteeringPort | None,
        stream_sink: RuntimeEventSink | None,
        subagent_call: SubagentParentCall | None = None,
    ) -> RuntimeCursor:
        """封装既有的单步 result commit 与 cursor 推进。"""
        next_index = cursor.next_tool_index + 1
        cursor_after = _project_tool_result_cursor(
            cursor,
            result,
            read_state=_read_state_snapshot(
                self.environment.tool_bridge.read_state(activation.session_id)
            ),
        )
        steering_claim = None
        if (
            steering is not None
            and subagent_call is None
            and next_index == len(cursor.tool_calls)
            and not _stops_on_tool_error(result, activation.options.tool_error_policy)
            and not _activation_cancelled(commits, cancellation)
            and not _deadline_expired(commits)
            and not _task_cancellation_pending()
        ):
            claimed_input = await steering.claim(
                activation.run_id,
                activation.activation_id,
            )
            if claimed_input is not None:
                steering_claim = (steering, claimed_input)
        message_delta = (result.to_msg(),)
        if steering_claim is not None:
            _, claimed_input = steering_claim
            message_delta = (*message_delta, claimed_input.message)
        try:
            if subagent_call is not None:
                committed_cursor = commits.finalize_subagent_result(
                    call=subagent_call,
                    result=result,
                    cursor_after=cursor_after,
                )
            else:
                committed_cursor = commits.commit_tool_result(
                    RuntimeToolResultCommit(
                        tool_call=tool_call,
                        claim=claim,
                        result=result,
                        message_delta=message_delta,
                        cursor_after=cursor_after,
                    )
                )
            if committed_cursor != cursor_after:
                raise IrisRunConflictError("tool-result commit 返回了意外 cursor")
        except Exception:
            if steering_claim is not None:
                claimed_steering, claimed_input = steering_claim
                _settle_steering_input(
                    claimed_steering,
                    activation=activation,
                    submission_id=claimed_input.submission_id,
                    reason="commit_failed",
                )
            raise
        if steering_claim is not None:
            claimed_steering, claimed_input = steering_claim
            _settle_steering_input(
                claimed_steering,
                activation=activation,
                submission_id=claimed_input.submission_id,
            )
        if stream_sink is not None:
            stream_sink.emit(
                _runtime_stream_event(
                    "tool.completed",
                    run_id=activation.run_id,
                    session_id=activation.session_id,
                    activation_id=activation.activation_id,
                    step_index=tool_call.step_index,
                    tool_call_id=tool_call.tool_call_id,
                    tool_name=tool_call.tool_name,
                    tool_ordinal=tool_call.ordinal,
                    tool_result=result,
                )
            )
        return committed_cursor

    async def _prepare_run_input(
        self,
        *,
        activation: RuntimeActivationInput,
        cursor: RuntimeCursor,
        commits: RuntimeCommitPort,
        cancellation: CancellationSignal,
    ) -> RuntimeCursor | RuntimeActivationResult:
        """准备首次窗口、BCI 和用户输入，在任何模型调用前原子提交。"""
        header = commits.load_session_header()
        if header.session_id != activation.session_id:
            raise IrisRunConflictError("commit port 返回了跨 session history")
        try:
            before_current_input = self.environment.context_builder.build_before_current_input(
                self.environment.context_input.before_current_input
            )
            messages = self.environment.assembler.build_turn_messages(
                before_current_input=before_current_input,
                current_input=Msg.user(activation.run_input),
            )
            initial_window = None
            if header.context_window is None:
                if self.environment.memory_service is None:
                    initial_window = SessionContextWindow()
                else:
                    snapshot = commits.load_model_context(
                        include_tool_discovery=self._include_tool_discovery(activation.options)
                    )
                    history = [
                        *project_history(self._context_messages(snapshot), snapshot.compaction),
                        *messages,
                    ]
                    initial_window, _ = await self._adopt_context_window(
                        history=history,
                        options=activation.options,
                        input_budget_tokens=self.environment.agent_config.compaction.input_budget_tokens,
                        tool_selection=self._select_tools(snapshot, activation.options),
                    )
        except Exception as exc:
            return _failed_activation(cursor, exc)

        if _activation_cancelled(commits, cancellation):
            return RuntimeActivationResult(
                outcome=RuntimeActivationOutcome.CANCELLED, cursor=cursor
            )
        if _deadline_expired(commits):
            return RuntimeActivationResult(
                outcome=RuntimeActivationOutcome.DEADLINE_EXCEEDED, cursor=cursor
            )
        committed = commits.commit_run_input(
            RuntimeRunInputCommit(
                cursor_before=cursor,
                message_delta=tuple(messages),
                cursor_after=cursor.model_copy(update={"position": "before_model"}),
                initial_context_window=initial_window,
            )
        )
        if initial_window is not None:
            _record_window_adoption(initial_window, "session_first_input")
        return committed

    def _context_messages(self, snapshot: SessionContextSnapshot) -> SessionContextSnapshot:
        """保留原文位置，为启用策略的模型视图附加回读引用。"""
        return (
            with_context_refs(snapshot)
            if self.environment.agent_config.context_policy.enabled
            else snapshot
        )

    def _include_tool_discovery(self, options: RuntimeExecutionOptions) -> bool:
        """只在本步按需披露生效时读取持久发现投影。"""
        config = self.environment.agent_config
        return (
            config.context_policy.deferred_tools
            and options.include_tools
            and options.request_options.get("tool_choice", config.model.tool_choice) != "none"
        )

    def _select_tools(
        self, snapshot: SessionContextSnapshot, options: RuntimeExecutionOptions
    ) -> ToolContextSelection:
        """从当前配置和同一快照的发现事实选择完整的逻辑工具定义。"""
        return select_tool_context(
            self.environment.tool_bridge.tool_view,
            snapshot.tool_discovery,
            include_tools=options.include_tools,
            tool_choice=options.request_options.get(
                "tool_choice", self.environment.agent_config.model.tool_choice
            ),
        )

    def _build_model_request(
        self,
        *,
        history: list[Msg],
        options: RuntimeExecutionOptions,
        context_window: SessionContextWindow,
        tool_selection: ToolContextSelection,
    ) -> tuple[LLMRequest, ContextBuildOutput]:
        """按同一窗口组装完整消息、模型选项和逻辑工具定义。"""
        context_input = self.environment.context_input.model_copy(
            update={"before_current_input": None}
        )
        context_output = self.environment.context_builder.build(
            context_input,
            system_addendum=self._system_addendum(context_window),
        )
        request = self.environment.assembler.build_request(
            agent_config=self.environment.agent_config,
            context_output=context_output,
            history=history,
            current_input=None,
        )
        request = _apply_request_options(request, options.request_options)
        request = _apply_tool_specs(
            request,
            tool_view=self.environment.tool_bridge.tool_view,
            selection=tool_selection,
        )
        return request, context_output

    def _system_addendum(self, context_window: SessionContextWindow) -> str:
        """每次从同源环境事实重建 system 附加段，再追加已采用的记忆概览。"""
        lines = ["<runtime_environment>", f"host_os: {self.environment.host_os}"]
        command = self.environment.command_environment
        if command is not None:
            lines.extend(
                [
                    f"command_mode: {command.mode.value}",
                    f"command_os: {command.command_os}",
                    f"command_shell: {command.command_shell}",
                    "编写命令时，以 command_os 和 command_shell 为准。",
                ]
            )
        lines.append("</runtime_environment>")
        environment = "\n".join(lines)
        if self.environment.memory_service is not None and context_window.memory_overview:
            return environment + "\n\n" + context_window.memory_overview
        return environment

    def _measure_model_request(
        self, request: LLMRequest, context_snapshot: ContextSnapshot | None
    ) -> MeasuredRequest:
        """追加本步动态快照一次，再计量完整待投影请求。"""
        if context_snapshot is not None:
            request = request.model_copy(
                update={"messages": [*request.messages, render_context_snapshot(context_snapshot)]}
            )
        return measure_request(request, self.environment.provider.estimate_input_tokens)

    async def _adopt_context_window(
        self,
        *,
        history: list[Msg],
        options: RuntimeExecutionOptions,
        input_budget_tokens: int,
        context_snapshot: ContextSnapshot | None = None,
        tool_selection: ToolContextSelection,
    ) -> tuple[SessionContextWindow, MeasuredRequest]:
        """只在窗口采用时读取发布物并应用memory专用额度。"""
        config = self.environment.agent_config
        candidates = await load_context_windows(
            prompt_snapshot=self.environment.prompt_snapshot,
            memory_service=self.environment.memory_service,
            namespaces=config.memory.read_namespaces,
            tool_names=(
                [tool.name for tool in self.environment.tool_bridge.tool_view.active_tools]
                if options.include_tools
                else []
            ),
        )

        def build_request(window: SessionContextWindow) -> MeasuredRequest:
            request = self._build_model_request(
                history=history,
                options=options,
                context_window=window,
                tool_selection=tool_selection,
            )[0]
            return self._measure_model_request(request, context_snapshot)

        return select_context_window(
            candidates=candidates,
            build_request=build_request,
            memory_budget_tokens=floor(
                config.compaction.input_budget_tokens * config.memory.overview.system_budget_ratio
            ),
            input_budget_tokens=input_budget_tokens,
        )

    async def _execute_model_step(
        self,
        *,
        activation: RuntimeActivationInput,
        cursor: RuntimeCursor,
        commits: RuntimeCommitPort,
        cancellation: CancellationSignal,
        steering: RuntimeSteeringPort | None,
        stream_sink: RuntimeEventSink | None,
    ) -> _ModelStepAdvance | RuntimeActivationResult:
        """执行并 required commit 一次 provider step。"""
        if _activation_cancelled(commits, cancellation):
            return RuntimeActivationResult(
                outcome=RuntimeActivationOutcome.CANCELLED,
                cursor=cursor,
            )
        reservation = commits.reserve_model_step(cursor)
        if not reservation.granted:
            return RuntimeActivationResult(
                outcome=RuntimeActivationOutcome.BUDGET_EXHAUSTED,
                cursor=cursor,
            )
        if reservation.cursor != cursor or reservation.step_index != cursor.step_index:
            raise IrisRunConflictError("model-step reservation 与当前 cursor 不匹配")
        remaining = reservation.remaining_deadline_seconds
        if remaining is not None and remaining <= 0:
            return RuntimeActivationResult(
                outcome=RuntimeActivationOutcome.DEADLINE_EXCEEDED,
                cursor=cursor,
            )
        if _activation_cancelled(commits, cancellation):
            return RuntimeActivationResult(
                outcome=RuntimeActivationOutcome.CANCELLED,
                cursor=cursor,
            )

        preparation = ContextPreparationRecorder(
            configuration_snapshot_id=self.environment.configuration_snapshot_id,
            session_id=activation.session_id,
            run_id=activation.run_id,
            activation_id=activation.activation_id,
            step_index=cursor.step_index,
            input_budget_tokens=self.environment.agent_config.compaction.input_budget_tokens,
            trigger_tokens=self.environment.agent_config.compaction.trigger_tokens,
            publish=stream_sink.emit if stream_sink is not None else None,
        )
        with (
            self.environment.observability.bind(
                {
                    "iris.context.preparation_id": preparation.value.preparation_id,
                    "iris.configuration.snapshot_id": self.environment.configuration_snapshot_id,
                }
            ),
            self.environment.observability.scope("iris.context.prepare") as prepare_span,
            preparation,
            bind_fact_step(cursor.step_index, preparation.value.preparation_id),
        ):
            context_snapshot = None
            todo_snapshot: TodoSnapshot | None = None
            source = self.environment.context_source
            todo_enabled = self.environment.agent_config.todo.enabled
            working_memory_enabled = self.environment.agent_config.context_policy.working_memory
            if source is not None or todo_enabled or working_memory_enabled:
                budget = asyncio.timeout(remaining)
                try:
                    async with budget:
                        context_snapshot = ContextSnapshot()
                        if source is not None:
                            context_snapshot = await source.collect(
                                ContextBuildScope(
                                    session_id=activation.session_id,
                                    run_id=activation.run_id,
                                    step_index=cursor.step_index,
                                    workspace_root=self.environment.workspace_root,
                                    run_input=data_text(activation.run_input),
                                )
                            )
                        if working_memory_enabled:
                            if any(
                                item.key == "iris.working_memory"
                                for item in context_snapshot.contributions
                            ):
                                raise IrisContextError(
                                    "context_source 占用了保留 key iris.working_memory"
                                )
                            memory = await asyncio.to_thread(
                                read_working_memory,
                                self.environment.workspace_root,
                                activation.session_id,
                            )
                            context_snapshot = ContextSnapshot(
                                (
                                    *context_snapshot.contributions,
                                    render_working_memory(memory, self.environment.prompt_snapshot),
                                )
                            )
                        if todo_enabled:
                            if any(
                                item.key == "iris.todo" for item in context_snapshot.contributions
                            ):
                                raise IrisContextError("context_source 占用了保留 key iris.todo")
                            todo_snapshot = await read_todo(
                                self.environment.workspace_root, activation.session_id
                            )
                            context_snapshot = ContextSnapshot(
                                contributions=(
                                    *context_snapshot.contributions,
                                    render_todo_context(
                                        todo_snapshot,
                                        prompt_snapshot=self.environment.prompt_snapshot,
                                        remind=cursor.step_index == cursor.todo_reminder_step,
                                    ),
                                )
                            )
                except IrisCancellationRequestedError:
                    return preparation.stop(
                        RuntimeActivationResult(
                            outcome=RuntimeActivationOutcome.CANCELLED, cursor=cursor
                        )
                    )
                except Exception as exc:
                    if budget.expired():
                        return preparation.stop(
                            RuntimeActivationResult(
                                outcome=RuntimeActivationOutcome.DEADLINE_EXCEEDED, cursor=cursor
                            )
                        )
                    self.environment.observability.error(prepare_span, exc)
                    if isinstance(exc, IrisTodoError):
                        return preparation.stop(_failed_activation(cursor, exc))
                    return preparation.stop(
                        _failed_activation(
                            cursor, IrisContextError(f"context_source 采集失败：{exc}")
                        )
                    )
            if _activation_cancelled(commits, cancellation):
                return preparation.stop(
                    RuntimeActivationResult(
                        outcome=RuntimeActivationOutcome.CANCELLED, cursor=cursor
                    )
                )
            if _deadline_expired(commits):
                return preparation.stop(
                    RuntimeActivationResult(
                        outcome=RuntimeActivationOutcome.DEADLINE_EXCEEDED, cursor=cursor
                    )
                )

            snapshot = commits.load_model_context(
                include_tool_discovery=self._include_tool_discovery(activation.options)
            )
            if snapshot.header.session_id != activation.session_id:
                raise IrisRunConflictError("commit port 返回了跨 session history")
            try:
                model_snapshot = self._context_messages(snapshot)
                start = snapshot.compaction.covered_message_count if snapshot.compaction else 0
                source_indices = {
                    id(message): index
                    for index, message in enumerate(model_snapshot.raw_tail, start=start)
                }
                source_indices.update(
                    (id(message), index)
                    for index, message in model_snapshot.protected_prefix_messages
                )
                tool_selection = self._select_tools(snapshot, activation.options)
                current_window = cast(SessionContextWindow, snapshot.header.context_window)
                request, context_output = self._build_model_request(
                    history=project_history(model_snapshot, snapshot.compaction),
                    options=activation.options,
                    context_window=current_window,
                    tool_selection=tool_selection,
                )

                def replay_request(candidate: MeasuredRequest) -> MeasuredRequest:
                    return replay_context_request(
                        candidate,
                        source_indices=source_indices,
                        projections=current_window.result_projections,
                        estimate_input_tokens=self.environment.provider.estimate_input_tokens,
                    )

                def build_request(history: list[Msg]) -> MeasuredRequest:
                    messages = self.environment.assembler.build_conversation(
                        context_output=context_output,
                        history=history,
                        current_input=None,
                    ).messages
                    return replay_request(
                        self._measure_model_request(
                            request.model_copy(update={"messages": messages}), context_snapshot
                        ),
                    )

                initial = self._measure_model_request(request, context_snapshot)
                required = (
                    tuple(
                        ContextDecision("contribution", item.key, "retained", "required_context")
                        for item in context_snapshot.contributions
                        if item.required
                    )
                    if context_snapshot is not None
                    else ()
                )
                required += tuple(
                    ContextDecision("tool", tool.name, "retained", "required_tool")
                    for tool in initial.request.tools
                    if tool.name not in tool_selection.optional_names
                )
                preparation.protect(
                    (
                        *(f"message:{index}" for index in model_snapshot.protected_indices),
                        *(f"{item.subject_kind}:{item.subject_ref}" for item in required),
                    )
                )
                preparation.record("assemble", None, initial.input_tokens, decisions=required)
                projection = project_context_request(
                    initial,
                    source_indices=source_indices,
                    config=self.environment.agent_config.context_policy,
                    trigger_tokens=self.environment.agent_config.compaction.trigger_tokens,
                    target_tokens=self.environment.agent_config.compaction.prune_target_tokens,
                    projections=current_window.result_projections,
                    estimate_input_tokens=self.environment.provider.estimate_input_tokens,
                    snapshot=context_snapshot,
                    select_optional=True,
                    optional_tool_names=tool_selection.optional_names,
                    diagnostics=preparation,
                )
                measured, context_snapshot = projection.measured, projection.snapshot
                request = measured.request
                tool_selection = ToolContextSelection(
                    tuple(tool.name for tool in request.tools),
                    (),
                    request.tool_choice,
                )
            except Exception as exc:
                self.environment.observability.error(prepare_span, exc)
                return preparation.stop(_failed_activation(cursor, exc))

            try:
                compacted = await self._compact_request(
                    measured=measured,
                    build_request=build_request,
                    project_request=replay_request,
                    model_snapshot=model_snapshot,
                    context_snapshot=context_snapshot,
                    tool_selection=tool_selection,
                    snapshot=snapshot,
                    activation=activation,
                    cursor=cursor,
                    commits=commits,
                    cancellation=cancellation,
                    stream_sink=stream_sink,
                    diagnostics=preparation,
                )
            except Exception as exc:
                self.environment.observability.error(prepare_span, exc)
                return preparation.stop(_failed_activation(cursor, exc))
            if isinstance(compacted, RuntimeActivationResult):
                if compacted.error is not None:
                    self.environment.observability.error(prepare_span, compacted.error.message)
                return preparation.stop(compacted)
            request = compacted.request
            visible_tool_names = tool_selection.names
            # 摘要与重试已消耗原 run 的绝对 deadline，不沿用 reservation 的旧剩余额度。
            remaining = commits.remaining_deadline_seconds()
            if remaining is not None and remaining <= 0:
                return preparation.stop(
                    RuntimeActivationResult(
                        outcome=RuntimeActivationOutcome.DEADLINE_EXCEEDED, cursor=cursor
                    )
                )
            if _activation_cancelled(commits, cancellation):
                return preparation.stop(
                    RuntimeActivationResult(
                        outcome=RuntimeActivationOutcome.CANCELLED, cursor=cursor
                    )
                )

            if projection.additions:
                try:
                    commits.commit_context_projection(
                        RuntimeContextProjectionCommit(
                            cursor_before=cursor,
                            expected_session_revision=snapshot.header.revision,
                            additions=projection.additions,
                        )
                    )
                except Exception as exc:
                    self.environment.observability.error(prepare_span, exc)
                    return preparation.stop(_failed_activation(cursor, exc))
                preparation.record(
                    "projection_commit",
                    compacted.input_tokens,
                    compacted.input_tokens,
                    decisions=tuple(
                        ContextDecision(
                            "observation",
                            f"result:{item.message_index}:{item.block_index}",
                            "replaced",
                            "projection_adopted",
                        )
                        for item in projection.additions
                    ),
                )
            preparation.ready(
                compacted,
                tuple(item.key for item in context_snapshot.contributions)
                if context_snapshot is not None
                else (),
            )

        if stream_sink is not None:
            stream_sink.emit(
                _runtime_stream_event(
                    "model.step.started",
                    run_id=activation.run_id,
                    session_id=activation.session_id,
                    activation_id=activation.activation_id,
                    step_index=cursor.step_index,
                )
            )

        try:
            operation = self._execute_provider_request(
                request=request,
                activation=activation,
                cursor=cursor,
                stream_sink=stream_sink,
                preparation_id=preparation.value.preparation_id,
            )
            provider_outcome = (
                await asyncio.wait_for(operation, timeout=remaining)
                if remaining is not None
                else await operation
            )
            if isinstance(provider_outcome, RuntimeActivationResult):
                return provider_outcome
            response = provider_outcome
            assistant = response.to_msg()
        except _RuntimeSinkEmissionError as exc:
            raise exc.error from exc
        except TimeoutError as exc:
            if remaining is not None and _deadline_expired(commits):
                return RuntimeActivationResult(
                    outcome=RuntimeActivationOutcome.DEADLINE_EXCEEDED,
                    cursor=cursor,
                )
            return RuntimeActivationResult(
                outcome=RuntimeActivationOutcome.FAILED,
                cursor=cursor,
                error=RunErrorInfo(
                    code="PROVIDER_TIMEOUT",
                    message=str(exc) or "Provider operation timeout",
                    source="provider",
                ),
            )
        except IrisProviderError as exc:
            return _failed_activation(cursor, exc, model_failure_usage=_provider_error_usage(exc))
        except Exception as exc:
            return _failed_activation(cursor, exc)

        if _activation_cancelled(commits, cancellation):
            return RuntimeActivationResult(
                outcome=RuntimeActivationOutcome.CANCELLED,
                cursor=cursor,
            )
        message_delta = (assistant,)
        read_state = _read_state_snapshot(
            self.environment.tool_bridge.read_state(activation.session_id)
        )
        if not assistant.tool_calls:
            steering_claim = None
            if steering is not None:
                if _activation_cancelled(commits, cancellation):
                    return RuntimeActivationResult(
                        outcome=RuntimeActivationOutcome.CANCELLED,
                        cursor=cursor,
                    )
                if _deadline_expired(commits):
                    return RuntimeActivationResult(
                        outcome=RuntimeActivationOutcome.DEADLINE_EXCEEDED,
                        cursor=cursor,
                    )
                claimed_input = await steering.claim(
                    activation.run_id,
                    activation.activation_id,
                )
                if claimed_input is not None:
                    steering_claim = (steering, claimed_input)
            if steering_claim is not None:
                claimed_steering, claimed_input = steering_claim
                cursor_after = RuntimeCursor(
                    position="before_model",
                    visible_tool_names=(),
                    todo_reminder_step=cursor.todo_reminder_step,
                    step_index=cursor.step_index + 1,
                    read_state=read_state,
                )
                try:
                    committed = commits.commit_model_step(
                        RuntimeModelStepCommit(
                            cursor_before=cursor,
                            message_delta=(*message_delta, claimed_input.message),
                            assistant_message=assistant,
                            input_tokens=response.input_tokens,
                            output_tokens=response.output_tokens,
                            total_tokens=response.total_tokens,
                            cursor_after=cursor_after,
                        )
                    )
                    if committed != cursor_after:
                        raise IrisRunConflictError("model-step commit 返回了意外 cursor")
                except Exception:
                    _settle_steering_input(
                        claimed_steering,
                        activation=activation,
                        submission_id=claimed_input.submission_id,
                        reason="commit_failed",
                    )
                    raise
                _settle_steering_input(
                    claimed_steering,
                    activation=activation,
                    submission_id=claimed_input.submission_id,
                )
                return _ModelStepAdvance(cursor=committed)

            remind = (
                todo_snapshot is not None
                and cursor.todo_reminder_step is None
                and (
                    todo_snapshot.error is not None
                    or any(item.status is not TodoStatus.COMPLETED for item in todo_snapshot.items)
                )
                and reservation.remaining_model_steps > 0
                and not _deadline_expired(commits)
            )
            if remind:
                cursor_after = RuntimeCursor(
                    position="before_model",
                    visible_tool_names=(),
                    step_index=cursor.step_index + 1,
                    todo_reminder_step=cursor.step_index + 1,
                    read_state=read_state,
                )
            else:
                cursor_after = RuntimeCursor(
                    position="outcome_ready",
                    visible_tool_names=(),
                    step_index=cursor.step_index,
                    todo_reminder_step=cursor.todo_reminder_step,
                    assistant_message=assistant,
                    read_state=read_state,
                )
            committed = commits.commit_model_step(
                RuntimeModelStepCommit(
                    cursor_before=cursor,
                    message_delta=message_delta,
                    assistant_message=assistant,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    total_tokens=response.total_tokens,
                    cursor_after=cursor_after,
                    resumability=(
                        CheckpointResumability.SAFE
                        if remind
                        else CheckpointResumability.OUTCOME_READY
                    ),
                )
            )
            if committed != cursor_after:
                raise IrisRunConflictError("model-step commit 返回了意外 cursor")
            if remind:
                return _ModelStepAdvance(cursor=committed)
            return RuntimeActivationResult(
                outcome=RuntimeActivationOutcome.COMPLETED,
                cursor=committed,
                assistant_message=assistant,
            )

        _emit_tool_preparing(
            stream_sink,
            activation=activation,
            cursor=cursor,
            tool_calls=tuple(assistant.tool_calls),
            start_ordinal=1,
        )
        plan = self._prepare_tool_plan(
            assistant_message=assistant,
            commits=commits,
            session_id=activation.session_id,
            run_id=activation.run_id,
            agent_id=self.environment.agent_config.name,
            workspace_root=self.environment.workspace_root,
            permission_mode=self.environment.agent_config.permissions.writes,
            metadata={"activation_id": activation.activation_id},
            visible_tool_names=visible_tool_names,
            cancellation=cancellation,
        )
        cursor_after = RuntimeCursor(
            position="tool_batch",
            visible_tool_names=visible_tool_names,
            todo_reminder_step=cursor.todo_reminder_step,
            step_index=cursor.step_index,
            tool_calls=tuple(assistant.tool_calls),
            assistant_message=assistant,
            read_state=read_state,
        )
        prepared_facts = tuple(
            build_runtime_tool_call(
                activation=activation,
                cursor=cursor,
                prepared=prepared,
                workspace_root=self.environment.workspace_root,
                ordinal=index,
            )
            for index, prepared in enumerate(plan.calls, start=1)
        )
        committed = commits.commit_model_step(
            RuntimeModelStepCommit(
                cursor_before=cursor,
                message_delta=message_delta,
                assistant_message=assistant,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                total_tokens=response.total_tokens,
                prepared_tool_calls=prepared_facts,
                cursor_after=cursor_after,
            )
        )
        if committed != cursor_after:
            raise IrisRunConflictError("model-step commit 返回了意外 cursor")
        return _ModelStepAdvance(cursor=committed, plan=plan)

    async def _compact_request(
        self,
        *,
        measured: MeasuredRequest,
        build_request: Callable[[list[Msg]], MeasuredRequest],
        project_request: Callable[[MeasuredRequest], MeasuredRequest],
        model_snapshot: SessionContextSnapshot,
        context_snapshot: ContextSnapshot | None,
        tool_selection: ToolContextSelection,
        snapshot: SessionContextSnapshot,
        activation: RuntimeActivationInput,
        cursor: RuntimeCursor,
        commits: RuntimeCommitPort,
        cancellation: CancellationSignal,
        stream_sink: RuntimeEventSink | None,
        diagnostics: ContextPreparationRecorder,
    ) -> MeasuredRequest | RuntimeActivationResult:
        """在同一模型步 reservation 内生成并原子安装完整摘要投影。"""
        config = self.environment.agent_config.compaction
        provider = self.environment.provider
        before = measured.input_tokens
        if before < config.trigger_tokens:
            diagnostics.record(
                "compaction",
                before,
                before,
                outcome="skipped",
                decisions=(ContextDecision("request", "input", "unchanged", "below_pressure"),),
            )
            return measured
        end = select_compaction_end(
            snapshot=model_snapshot,
            config=config,
            build_request=build_request,
        )
        if end is None:
            if before <= config.input_budget_tokens:
                diagnostics.record(
                    "compaction",
                    before,
                    before,
                    outcome="skipped",
                    decisions=(
                        ContextDecision(
                            "history", "prefix", "unchanged", "no_compressible_history"
                        ),
                    ),
                )
                return measured
            raise IrisContextCompactionError(
                "输入超过预算且没有新增可压缩历史", code="CONTEXT_COMPACTION_UNAVAILABLE"
            )

        capture_port = self.environment.capture_port
        if capture_port is not None:
            capture_port.request_capture(activation.run_id, snapshot.header.message_count)
        loop = asyncio.get_running_loop()
        operation_deadline = loop.time() + config.timeout_seconds
        if stream_sink is not None:
            stream_sink.emit(
                _runtime_stream_event(
                    "context.compaction.started",
                    run_id=activation.run_id,
                    session_id=activation.session_id,
                    activation_id=activation.activation_id,
                    step_index=cursor.step_index,
                )
            )
        completed = False
        try:
            prompt_snapshot = snapshot_prompts(self.environment.prompt_source)
            record_source_adoption(
                owner_kind="runtime",
                source_kind="prompt_snapshot",
                boundary="compaction_operation",
                documents=prompt_snapshot.source_documents(),
            )
            system_prompt = render_prompt(
                prompt_snapshot,
                "compaction",
                {
                    "working_memory_enabled": (
                        self.environment.agent_config.context_policy.working_memory
                    )
                },
            ).strip()
            previous = snapshot.compaction
            summary = previous.summary if previous is not None else None
            start = previous.covered_message_count if previous is not None else 0
            records = serialize_history(list(snapshot.raw_tail[: end - start]), start)
            position = (0, 0)
            while position[0] < len(records):
                batch = next_summary_batch(
                    measured.request,
                    summary,
                    records,
                    position,
                    config,
                    provider.estimate_input_tokens,
                    system_prompt=system_prompt,
                    prompt_snapshot=prompt_snapshot,
                )
                for attempt in range(2):
                    stopped = _compaction_stop(cursor, commits, cancellation, operation_deadline)
                    if stopped is not None:
                        return stopped
                    timeout = operation_deadline - loop.time()
                    run_remaining = commits.remaining_deadline_seconds()
                    if run_remaining is not None:
                        timeout = min(timeout, run_remaining)
                    if batch.request.timeout is not None:
                        timeout = min(timeout, batch.request.timeout)
                    summary_request = batch.request.model_copy(update={"timeout": timeout})
                    try:
                        with self.environment.observability.bind(
                            {"iris.model.purpose": "compaction"}
                        ):
                            response = await asyncio.wait_for(
                                provider.complete(summary_request), timeout=timeout
                            )
                    except (IrisProviderError, TimeoutError) as exc:
                        if isinstance(exc, IrisProviderError):
                            usage = _provider_error_usage(exc)
                            if usage is not None:
                                commits.record_compaction_usage(usage)
                        if not isinstance(
                            exc, (IrisAPIConnectionError, IrisRateLimitExceededError, TimeoutError)
                        ):
                            raise
                        stopped = _compaction_stop(
                            cursor, commits, cancellation, operation_deadline
                        )
                        if stopped is not None:
                            return stopped
                        if attempt == 1:
                            raise
                        continue
                    break
                # 所有已返回响应（包括无效摘要）先计费；owner/fence 由提交端口裁决。
                commits.record_compaction_usage(
                    TokenUsage.model_construct(
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        total_tokens=response.total_tokens,
                    )
                )
                stopped = _compaction_stop(cursor, commits, cancellation, operation_deadline)
                if stopped is not None:
                    return stopped
                summary = consume_summary_response(response)
                diagnostics.record(
                    "summary",
                    None,
                    None,
                    outcome="candidate",
                    decisions=(
                        ContextDecision(
                            "summary_batch",
                            f"records:{position[0]}:{position[1]}.."
                            f"{batch.next_position[0]}:{batch.next_position[1]}",
                            "summarized",
                            "summary_batch_consumed",
                            related_ref=f"messages:{start}:{end}",
                        ),
                    ),
                    compaction_ref=response.id,
                )
                position = batch.next_position

            compaction = SessionCompaction.model_construct(
                summary=summary, covered_message_count=end
            )
            history = project_history(model_snapshot, compaction)
            current_window = cast(SessionContextWindow, snapshot.header.context_window)
            if self.environment.memory_service is None and not current_window.memory_overview:
                next_window = SessionContextWindow()
                candidate = build_request(history)
            else:
                next_window, candidate = await self._adopt_context_window(
                    history=history,
                    options=activation.options,
                    input_budget_tokens=config.trigger_tokens,
                    context_snapshot=context_snapshot,
                    tool_selection=tool_selection,
                )
                candidate = project_request(candidate)
            retained_projections = tuple(
                item for item in current_window.result_projections if item.message_index >= end
            )
            if retained_projections:
                next_window = next_window.model_copy(
                    update={"result_projections": retained_projections}
                )
            after = candidate.input_tokens
            stopped = _compaction_stop(cursor, commits, cancellation, operation_deadline)
            if stopped is not None:
                return stopped
            if after > config.trigger_tokens or after >= before:
                diagnostics.record(
                    "compaction",
                    before,
                    after,
                    outcome="rejected",
                    decisions=(
                        ContextDecision(
                            "history",
                            f"messages:{start}:{end}",
                            "unchanged",
                            "candidate_not_smaller" if after >= before else "candidate_over_budget",
                        ),
                    ),
                )
                raise IrisContextCompactionError(
                    "摘要后的完整请求未缩小或仍超过自动摘要额度",
                    code="CONTEXT_COMPACTION_FAILED",
                )
            commits.commit_compaction(
                RuntimeCompactionCommit(
                    cursor_before=cursor,
                    expected_session_revision=snapshot.header.revision,
                    compaction=compaction,
                    context_window=next_window,
                    before_input_tokens=before,
                    after_input_tokens=after,
                )
            )
            completed = True
            _record_window_adoption(next_window, "compaction_committed")
            diagnostics.record(
                "compaction",
                before,
                after,
                decisions=(
                    ContextDecision(
                        "history", f"messages:{start}:{end}", "summarized", "summary_coverage"
                    ),
                ),
            )
        except IrisCancellationRequestedError:
            return RuntimeActivationResult(
                outcome=RuntimeActivationOutcome.CANCELLED, cursor=cursor
            )
        except Exception as exc:
            error = (
                RunErrorInfo(
                    code="PROVIDER_TIMEOUT",
                    message=str(exc) or "摘要 provider 请求超时",
                    source="provider",
                )
                if isinstance(exc, TimeoutError)
                else _normalize_run_error(exc)
            )
            if error.source == "provider":
                error = error.model_copy(
                    update={"details": {**error.details, "operation": "compaction"}}
                )
            return RuntimeActivationResult(
                outcome=RuntimeActivationOutcome.FAILED, cursor=cursor, error=error
            )
        finally:
            if not completed and stream_sink is not None:
                stream_sink.emit(
                    _runtime_stream_event(
                        "context.compaction.failed",
                        run_id=activation.run_id,
                        session_id=activation.session_id,
                        activation_id=activation.activation_id,
                        step_index=cursor.step_index,
                    )
                )
        if stream_sink is not None:
            stream_sink.emit(
                _runtime_stream_event(
                    "context.compaction.completed",
                    run_id=activation.run_id,
                    session_id=activation.session_id,
                    activation_id=activation.activation_id,
                    step_index=cursor.step_index,
                )
            )
        return candidate

    async def _execute_provider_request(
        self,
        *,
        request: LLMRequest,
        activation: RuntimeActivationInput,
        cursor: RuntimeCursor,
        stream_sink: RuntimeEventSink | None,
        preparation_id: str,
    ) -> LLMResponse | RuntimeActivationResult:
        """执行 complete 或 direct-pull stream，并只返回完整响应。"""
        with self.environment.observability.bind(
            {
                "iris.model.purpose": "main",
                "iris.context.preparation_id": preparation_id,
                "iris.configuration.snapshot_id": self.environment.configuration_snapshot_id,
            }
        ):
            if stream_sink is None:
                return await self.environment.provider.complete(
                    request.model_copy(update={"stream": False})
                )

            provider = streaming_provider_for(self.environment.provider)
            if provider is None:
                return _failed_activation(
                    cursor,
                    IrisProviderStreamError(
                        "Provider 不支持 runtime streaming capability",
                        provider=self.environment.agent_config.model.provider,
                    ),
                )

            stream_request = request.model_copy(update={"stream": True})
            event_stream = provider.stream(stream_request)
            usage: TokenUsage | None = None
            try:
                async for model_event in event_stream:
                    if isinstance(model_event, ModelUsageUpdated):
                        usage = TokenUsage.model_construct(
                            input_tokens=model_event.usage.input_tokens,
                            output_tokens=model_event.usage.output_tokens,
                            total_tokens=model_event.usage.total_tokens,
                        )
                    try:
                        stream_sink.emit(
                            _runtime_stream_event(
                                "model.event",
                                run_id=activation.run_id,
                                session_id=activation.session_id,
                                activation_id=activation.activation_id,
                                step_index=cursor.step_index,
                                model_event=model_event,
                            )
                        )
                    except Exception as exc:
                        raise _RuntimeSinkEmissionError(exc) from exc
                    if isinstance(model_event, ModelResponseCompleted):
                        return model_event.response
                    if isinstance(model_event, (ModelResponseFailed, ModelResponseCancelled)):
                        return _provider_stream_failure(cursor, model_event, usage)
            finally:
                # Terminal 会提前结束 async for，仍需释放 provider iterator 及其底层连接。
                close = getattr(event_stream, "aclose", None)
                if close is not None:
                    try:
                        await close()
                    except Exception:
                        _logger.warning("关闭 provider typed stream 失败", exc_info=True)

            return _failed_activation(
                cursor,
                IrisProviderStreamInterruptedError(
                    "Provider stream 在合法终态前结束",
                    provider=self.environment.agent_config.model.provider,
                ),
                model_failure_usage=usage,
            )

    def _suspend_existing_batch(
        self,
        *,
        activation: RuntimeActivationInput,
        cursor: RuntimeCursor,
        plan: Sequence[PreparedToolCall],
        prepared: PreparedToolCall,
        commits: RuntimeCommitPort,
    ) -> RuntimeActivationResult:
        """在已提交 model step 的下一处 gate 原子暂停。"""
        if prepared.human_request is None or cursor.assistant_message is None:
            raise HITLCheckpointInvalidError("tool batch gate 缺少 interaction fact")
        prepared_facts = tuple(
            build_runtime_tool_call(
                activation=activation,
                cursor=cursor,
                prepared=item,
                workspace_root=self.environment.workspace_root,
                ordinal=index,
            )
            for index, item in enumerate(
                plan[cursor.next_tool_index :],
                start=cursor.next_tool_index + 1,
            )
        )
        suspended = commits.suspend(
            RuntimeSuspension(
                cursor_before=cursor,
                assistant_message=cursor.assistant_message,
                prepared_tool_calls=prepared_facts,
                cursor=cursor,
                interaction_request=prepared.human_request,
            )
        )
        _validate_suspension_projection(
            activation=activation,
            cursor=cursor,
            interaction_request=prepared.human_request,
            suspended=suspended,
        )
        self._record_tool_decision(
            prepared,
            "suspended",
            interaction_id=suspended.interaction.interaction_id,
            interaction_kind=prepared.human_request.prompt.kind.value,
        )
        return RuntimeActivationResult(
            outcome=RuntimeActivationOutcome.SUSPENDED,
            cursor=suspended.cursor,
            assistant_message=cursor.assistant_message,
            suspension=suspended.interaction,
        )

    def _record_tool_decision(
        self,
        prepared: PreparedToolCall,
        decision: str,
        *,
        code: str | None = None,
        interaction_id: str | None = None,
        interaction_kind: str | None = None,
    ) -> None:
        """记录未进入执行器的已知裁决，不创建虚假的工具区间。"""
        obs = self.environment.observability
        if not obs.enabled:
            return
        attributes = {
            "gen_ai.tool.call.id": prepared.tool_use.id,
            "gen_ai.tool.name": prepared.tool_use.name,
            "iris.tool.decision": decision,
        }
        if code is not None:
            attributes["iris.tool.code"] = code
        if interaction_id is not None:
            attributes["iris.interaction.id"] = interaction_id
        if interaction_kind is not None:
            attributes["iris.interaction.kind"] = interaction_kind
        obs.event(trace.get_current_span(), "iris.tool.decision", attributes)


def _project_tool_result_cursor(
    cursor: RuntimeCursor,
    result: ToolResult,
    *,
    read_state: dict[str, Any] | None,
) -> RuntimeCursor:
    """从 pre-tool cursor 投影唯一的结果前缀与下一位置。"""
    next_index = cursor.next_tool_index + 1
    if next_index == len(cursor.tool_calls):
        return RuntimeCursor(
            position="before_model",
            step_index=cursor.step_index + 1,
            todo_reminder_step=cursor.todo_reminder_step,
            read_state=read_state,
            visible_tool_names=(),
        )
    return cursor.model_copy(
        update={
            "next_tool_index": next_index,
            "tool_results": (*cursor.tool_results, result),
            "read_state": read_state,
        }
    )


def _parallel_tool_window(
    *,
    start: int,
    calls: Sequence[PreparedToolCall],
    tool_bridge: ToolBridge,
) -> tuple[tuple[int, PreparedToolCall], ...]:
    """返回从 start 开始、至多八条的连续并发候选。"""
    window: list[tuple[int, PreparedToolCall]] = []
    stop = min(len(calls), start + _MAX_PARALLEL_TOOL_CALLS)
    for index in range(start, stop):
        prepared = calls[index]
        if not tool_bridge._is_parallel_candidate(prepared):
            break
        window.append((index, prepared))
    return tuple(window) if len(window) >= 2 else ()


def _emit_tool_preparing(
    sink: RuntimeEventSink | None,
    *,
    activation: RuntimeActivationInput,
    cursor: RuntimeCursor,
    tool_calls: Sequence[ToolUseBlock],
    start_ordinal: int,
) -> None:
    """在完整 tool calls 进入 preflight 前发布 preparing facts。"""
    if sink is None:
        return
    for ordinal, tool_call in enumerate(tool_calls, start=start_ordinal):
        sink.emit(
            _runtime_stream_event(
                "tool.preparing",
                run_id=activation.run_id,
                session_id=activation.session_id,
                activation_id=activation.activation_id,
                step_index=cursor.step_index,
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                tool_ordinal=ordinal,
            )
        )


def _provider_stream_failure(
    cursor: RuntimeCursor,
    event: ModelResponseFailed | ModelResponseCancelled,
    usage: TokenUsage | None,
) -> RuntimeActivationResult:
    """把 provider stream terminal 映射为未提交的 activation failure。"""
    error = event.error
    return RuntimeActivationResult(
        outcome=RuntimeActivationOutcome.FAILED,
        cursor=cursor,
        assistant_message=cursor.assistant_message,
        model_failure_usage=usage,
        error=RunErrorInfo(
            code=error.code if error is not None else "PROVIDER_STREAM_ERROR",
            message=error.message if error is not None else "Provider stream cancelled",
            source="provider",
            details={
                "retryable": error.retryable if error is not None else False,
                "semantic_output_emitted": event.semantic_output_emitted,
                "model_stream_id": event.scope.model_stream_id,
            },
        ),
    )


def _settle_steering_input(
    steering: RuntimeSteeringPort,
    *,
    activation: RuntimeActivationInput,
    submission_id: str,
    reason: str | None = None,
) -> None:
    """隔离 steering settlement callback，不改变 durable commit 结果。"""
    try:
        if reason is None:
            steering.acknowledge(submission_id)
        else:
            steering.fail(submission_id, reason)
    except Exception:
        _logger.exception(
            "Steering settlement callback 失败",
            extra={
                "run_id": activation.run_id,
                "activation_id": activation.activation_id,
                "submission_id": submission_id,
            },
        )


def _validate_interaction_projection(
    projection: ToolResult | RuntimeApprovedToolCall,
    subject: RuntimeToolCall,
    request: HumanInteractionRequest | None,
) -> None:
    """把 response projection 绑定到 durable cursor 当前调用，允许动态裁决不再需要 gate。"""
    if isinstance(projection, RuntimeApprovedToolCall):
        if request is not None and not isinstance(request.prompt, PermissionPrompt):
            raise IrisRunConflictError("interaction projection 类型与 question gate 不匹配")
        if (
            projection.tool_call_id != subject.tool_call_id
            or projection.tool_name != subject.tool_name
            or projection.fingerprint != subject.fingerprint
        ):
            raise IrisRunConflictError("interaction projection 与 pending gate 不匹配")
        return
    if projection.tool_use_id != subject.tool_call_id or projection.tool_name != subject.tool_name:
        raise IrisRunConflictError("interaction projection 与 pending gate 不匹配")
    if request is not None and isinstance(request.prompt, QuestionPrompt):
        if projection.is_error:
            raise IrisRunConflictError("question interaction projection 必须是回答结果")
        return
    if (
        not projection.is_error
        or projection.error is None
        or projection.error.code != "USER_REJECTED"
    ):
        raise IrisRunConflictError("permission interaction projection 必须是批准或拒绝")


def _activation_cancelled(
    commits: RuntimeCommitPort,
    cancellation: CancellationSignal,
) -> bool:
    """合并 activation live signal 与 durable cancellation request。"""
    return cancellation.requested or commits.cancellation_requested()


def _deadline_expired(commits: RuntimeCommitPort) -> bool:
    """判断 lifecycle owner 提供的 deadline 是否已经耗尽。"""
    remaining = commits.remaining_deadline_seconds()
    return remaining is not None and remaining <= 0


def _compaction_stop(
    cursor: RuntimeCursor,
    commits: RuntimeCommitPort,
    cancellation: CancellationSignal,
    operation_deadline: float,
) -> RuntimeActivationResult | None:
    """在摘要副作用边界检查取消和共享截止时间，保留 run 控制流语义。"""
    if _activation_cancelled(commits, cancellation):
        return RuntimeActivationResult(outcome=RuntimeActivationOutcome.CANCELLED, cursor=cursor)
    if _deadline_expired(commits):
        return RuntimeActivationResult(
            outcome=RuntimeActivationOutcome.DEADLINE_EXCEEDED, cursor=cursor
        )
    if asyncio.get_running_loop().time() >= operation_deadline:
        return _failed_activation(
            cursor,
            IrisContextCompactionError("自动摘要操作超时", code="CONTEXT_COMPACTION_TIMEOUT"),
        )
    return None


def _tool_timeout_seconds(
    activation: RuntimeActivationInput,
    commits: RuntimeCommitPort,
) -> float | None:
    """用 run deadline 收紧单次工具 timeout。"""
    remaining = commits.remaining_deadline_seconds()
    configured = activation.options.tool_timeout_seconds
    if remaining is None:
        return configured
    if configured is None:
        return remaining
    return min(remaining, configured)


def _tool_completion_control(
    timed_out: bool,
    control: ToolExecutionControlSlot,
    stop_slot: CommandStopSlot | None,
) -> BaseException | None:
    """由期限 owner 消除 timeout 注入取消的歧义，其余保留原控制实例。"""
    if timed_out:
        return TimeoutError("工具执行超时")
    if control.control is not None:
        return control.control.error
    return None if stop_slot is None else stop_slot.cleanup_error


def _post_tool_control_outcome(
    *,
    cursor: RuntimeCursor,
    assistant_message: Msg | None,
    run_cancelled: bool,
    deadline_expired: bool,
    error: BaseException | None,
    stop_receipt: CommandStopReceipt | None,
    stop_call_id: str | None,
    cleanup_error: IrisCommandCleanupError | None,
) -> RuntimeActivationResult | None:
    """已知结果提交之后兑现控制；清理失败与原结算意图一起交给 harness。"""
    if _task_cancellation_pending():
        raise asyncio.CancelledError
    if isinstance(error, asyncio.CancelledError):
        raise error
    run_error = None
    if isinstance(error, IrisToolOutcomeUnknownError):
        outcome = RuntimeActivationOutcome.OUTCOME_UNKNOWN
        run_error = _normalize_run_error(error)
        stop_receipt = stop_receipt or error.stop_receipt
    elif deadline_expired:
        outcome = RuntimeActivationOutcome.DEADLINE_EXCEEDED
    elif run_cancelled or isinstance(error, IrisCancellationRequestedError):
        outcome = RuntimeActivationOutcome.CANCELLED
    elif isinstance(error, TimeoutError):
        outcome = RuntimeActivationOutcome.FAILED
        run_error = RunErrorInfo(code="TOOL_TIMEOUT", message="工具执行超时", source="tool")
    elif cleanup_error is not None or isinstance(error, IrisCommandCleanupError):
        cleanup_error = cleanup_error or cast(IrisCommandCleanupError, error)
        outcome = RuntimeActivationOutcome.FAILED
        run_error = _normalize_run_error(cleanup_error)
    elif error is not None:
        raise error
    else:
        return None
    return RuntimeActivationResult(
        outcome=outcome,
        cursor=cursor,
        assistant_message=assistant_message,
        error=run_error,
        stop_receipt=stop_receipt,
        stop_call_id=stop_call_id
        if stop_receipt is not None or cleanup_error is not None
        else None,
        cleanup_error=cleanup_error,
    )


def _read_state_snapshot(state: ReadFileState | None) -> dict[str, Any] | None:
    """把可信 read state 序列化到 cursor。"""
    return None if state is None else state.model_dump(mode="json")


def _normalize_run_error(error: Exception) -> RunErrorInfo:
    """将 runtime 异常归一化为 lifecycle error fact。"""
    if isinstance(error, IrisError):
        return RunErrorInfo(
            code=error.runtime_code,
            message=str(error),
            source=cast(Any, error.runtime_source),
            details=dict(error.context),
        )
    return RunErrorInfo(
        code="RUNTIME_ERROR",
        message=str(error),
        source="runtime",
    )


def _provider_error_usage(error: IrisProviderError) -> TokenUsage | None:
    """读取 provider 已规范化的失败响应用量。"""
    usage = error.context.get("usage")
    return TokenUsage.model_construct(**usage) if usage is not None else None


def _failed_activation(
    cursor: RuntimeCursor,
    error: Exception,
    *,
    model_failure_usage: TokenUsage | None = None,
) -> RuntimeActivationResult:
    """构造未产生 required durable fact 的 engine failure。"""
    return RuntimeActivationResult(
        outcome=RuntimeActivationOutcome.FAILED,
        cursor=cursor,
        assistant_message=cursor.assistant_message,
        error=_normalize_run_error(error),
        model_failure_usage=model_failure_usage,
    )


def _tool_run_error(result: ToolResult) -> RunErrorInfo:
    """从已提交的首个工具错误构造 engine failure。"""
    if result.error is None:
        return RunErrorInfo(
            code="TOOL_ERROR",
            message="工具执行失败",
            source="tool",
        )
    return RunErrorInfo(
        code=result.error.code,
        message=result.error.message,
        source="tool",
        details=result.error.details,
    )


def _stops_on_tool_error(result: ToolResult, policy: ToolErrorPolicy) -> bool:
    """Hook 拒绝仍反馈模型；串行停止和批末 steer 共用同一策略。"""
    return (
        result.is_error
        and policy is ToolErrorPolicy.STOP
        and (result.error is None or result.error.code not in {"HOOK_REJECTED", "HOOK_ERROR"})
    )


def _unknown_tool_outcome(
    cursor: RuntimeCursor,
    prepared: PreparedToolCall,
    message: str,
    *,
    stop_receipt: CommandStopReceipt | None = None,
    stop_slot: CommandStopSlot | None = None,
) -> RuntimeActivationResult:
    """构造 claim 已存在但缺少 durable result 的 unknown fact。"""
    cleanup_error = None if stop_slot is None else stop_slot.cleanup_error
    if stop_slot is not None:
        stop_receipt = stop_receipt or stop_slot.receipt
    return RuntimeActivationResult(
        outcome=RuntimeActivationOutcome.OUTCOME_UNKNOWN,
        cursor=cursor,
        assistant_message=cursor.assistant_message,
        stop_receipt=stop_receipt,
        stop_call_id=prepared.tool_use.id
        if stop_receipt is not None or cleanup_error is not None
        else None,
        cleanup_error=cleanup_error,
        error=RunErrorInfo(
            code="TOOL_OUTCOME_UNKNOWN",
            message=message,
            source="tool",
            details={"tool_call_id": prepared.tool_use.id},
        ),
    )


def _validate_suspension_projection(
    *,
    activation: RuntimeActivationInput,
    cursor: RuntimeCursor,
    interaction_request: HumanInteractionRequest,
    suspended: RuntimeSuspensionResult,
) -> None:
    """拒绝 commit port 返回的跨 identity waiting projection。"""
    interaction = suspended.interaction
    if (
        suspended.cursor != cursor
        or interaction.session_id != activation.session_id
        or interaction.run_id != activation.run_id
        or interaction.step_index != cursor.step_index
        or interaction.request != interaction_request
    ):
        raise IrisRunConflictError("suspension commit 返回了意外 projection")


def _apply_request_options(
    request: LLMRequest,
    request_options: Mapping[str, Any],
) -> LLMRequest:
    """应用本轮请求覆盖项。

    provider_options 字段采用合并策略，其余的进行补充或覆盖。
    """
    if not request_options:
        return request
    update = dict(request_options)
    if "provider_options" in update:
        update["provider_options"] = {
            **request.provider_options,
            **update["provider_options"],
        }
    return request.model_copy(update=update)


def _apply_tool_specs(
    request: LLMRequest,
    *,
    tool_view: ToolRegistryView,
    selection: ToolContextSelection,
) -> LLMRequest:
    """按当前活动工具视图挂载逻辑工具定义。"""
    return request.model_copy(
        update={
            "tools": tool_view.specs_for(selection.names),
            "tool_choice": selection.tool_choice,
        }
    )


def _record_window_adoption(window: SessionContextWindow, boundary: str) -> None:
    """只在窗口提交成功后记录实际选中正文，不标记未采用的候选。"""
    if not window.memory_overview:
        return
    record_source_adoption(
        owner_kind="runtime",
        source_kind="memory_overview",
        boundary=boundary,
        documents=(SourceDocument("memory_context_window", None, window.memory_overview),),
        source_versions=tuple(
            (
                source.path,
                str(source.source_revision) if source.source_revision is not None else None,
            )
            for source in window.sources
        ),
    )


__all__ = ["AgentRuntime"]
