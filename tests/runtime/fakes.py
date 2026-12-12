from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path

from iris.agents import AgentConfig
from iris.context import ContextBuilder, ContextBuildInput
from iris.exceptions import IrisProviderError, IrisRunConflictError, IrisRunPersistenceError
from iris.hitl import (
    HumanInteraction,
    PermissionPrompt,
    QuestionPrompt,
)
from iris.hitl.models import HumanInteractionRequest, SubagentProxyOrigin, ToolCallSnapshot
from iris.lifecycle import (
    CheckpointResumability,
    RuntimeExecutionOptions,
    SessionCompaction,
    SessionContextSnapshot,
    SessionContextWindow,
    SessionHeader,
    SessionReadState,
    TokenUsage,
)
from iris.lifecycle.models import SubagentRunLink
from iris.memory import MemoryService
from iris.message import LLMRequest, LLMResponse, ModelStreamEvent, Msg, ToolUseBlock
from iris.observability.provider import observe_provider
from iris.observability.service import Observability
from iris.prompts import PromptSource
from iris.providers.protocols import CompletionProvider
from iris.runtime import (
    AgentRuntime,
    ModelStepReservation,
    RuntimeActivationInput,
    RuntimeApprovedToolCall,
    RuntimeCompactionCommit,
    RuntimeContextProjectionCommit,
    RuntimeCursor,
    RuntimeEnvironment,
    RuntimeMessageAssembler,
    RuntimeModelStepCommit,
    RuntimeRunInputCommit,
    RuntimeSteeringPort,
    RuntimeSuspension,
    RuntimeSuspensionResult,
    RuntimeToolCall,
    RuntimeToolResultCommit,
    SteeringInput,
    ToolBridge,
    ToolCallClaim,
)
from iris.store._context_projection import append_result_projections
from iris.store._session_projection import advance_session_read_state, protected_run_indices
from iris.tools import (
    DefaultPermissionPolicy,
    PermissionPolicy,
    ToolExecutor,
    ToolRegistry,
    ToolRegistryView,
    ToolResult,
)
from iris.tools.subagent import ChildWaiting, SubagentParentCall


def history_snapshot(
    messages: Sequence[Msg],
    *,
    initial_count: int = 0,
    compaction: SessionCompaction | None = None,
) -> SessionContextSnapshot:
    """按新端口契约为纯投影测试构造带绝对位置的有效历史。"""
    port = FakeRuntimeCommitPort(
        start_activation(initial_session_message_count=initial_count), messages=messages
    )
    port.compaction = compaction
    return port.load_model_context(include_tool_discovery=True)


class MutableCancellationSignal:
    """测试用 activation-scope 取消信号。"""

    def __init__(self, *, requested: bool = False) -> None:
        self.requested = requested

    def raise_if_requested(self) -> None:
        """在 signal 已置位时抛出协作式取消异常。"""
        if self.requested:
            from iris.exceptions import IrisCancellationRequestedError

            raise IrisCancellationRequestedError("测试 activation 已取消")


class FakeRuntimeSteeringPort(RuntimeSteeringPort):
    """按顺序提供瞬时 input，并记录 claim 与 settlement。"""

    def __init__(
        self,
        inputs: Sequence[SteeringInput] = (),
        *,
        callback_error_at: str | None = None,
    ) -> None:
        self.inputs = list(inputs)
        self.events: list[tuple[str, str, str | None]] = []
        self.callback_error_at = callback_error_at

    async def claim(
        self,
        run_id: str,
        activation_id: str,
    ) -> SteeringInput | None:
        """记录 exact identity，并返回下一条可用 input。"""
        self.events.append(("claim", run_id, activation_id))
        return self.inputs.pop(0) if self.inputs else None

    def acknowledge(self, submission_id: str) -> None:
        """记录 durable commit 成功的 submission。"""
        self.events.append(("acknowledge", submission_id, None))
        if self.callback_error_at == "acknowledge":
            raise RuntimeError("模拟 acknowledge callback 失败")

    def fail(self, submission_id: str, reason: str) -> None:
        """记录 required commit 失败的 submission。"""
        self.events.append(("fail", submission_id, reason))
        if self.callback_error_at == "fail":
            raise RuntimeError("模拟 fail callback 失败")


class FakeRuntimeCommitPort:
    """严格记录 required commit 顺序的内存测试端口。"""

    def __init__(
        self,
        activation: RuntimeActivationInput,
        *,
        messages: Sequence[object] = (),
        max_model_steps: int = 20,
        remaining_deadline_seconds: float | None = None,
        cancellation_requested: bool = False,
        fail_at: str | None = None,
    ) -> None:
        self.activation = activation
        self.cursor = activation.cursor
        self.messages = [Msg.model_validate(message) for message in messages]
        self._read_state = advance_session_read_state(SessionReadState(), 0, self.messages)
        self.max_model_steps = max_model_steps
        self.deadline = remaining_deadline_seconds
        self.cancel_requested = cancellation_requested
        self.fail_at = fail_at
        self.events: list[str] = []
        self.model_commits: list[RuntimeModelStepCommit] = []
        self.input_commits: list[RuntimeRunInputCommit] = []
        self.compaction: SessionCompaction | None = None
        self.context_window: SessionContextWindow | None = (
            None if activation.cursor.position == "before_input" else SessionContextWindow()
        )
        self.compaction_usages: list[TokenUsage] = []
        self.compaction_commits: list[RuntimeCompactionCommit] = []
        self.projection_commits: list[RuntimeContextProjectionCommit] = []
        self.tool_commits: list[RuntimeToolResultCommit] = []
        self.suspensions: list[RuntimeSuspension] = []
        self.claims: dict[str, tuple[RuntimeToolCall, ToolCallClaim]] = {}
        self._reserved = 0
        self._revision = 0
        self._outstanding_reservation: RuntimeCursor | None = None
        self._prepared_calls: dict[str, RuntimeToolCall] = {}
        self._interaction_kinds: dict[str, str] = {}
        self.subagent_links: dict[str, SubagentRunLink] = {}
        self.subagent_rebinds: list[ChildWaiting] = []
        self.subagent_finalizations: list[ToolResult] = []

    def load_session_header(self) -> SessionHeader:
        """返回输入准备的窄快照。"""
        self._record("load_session_header")
        return SessionHeader(
            self.activation.session_id, self._revision, len(self.messages), self.context_window
        )

    def load_model_context(self, *, include_tool_discovery: bool) -> SessionContextSnapshot:
        """按真实 store 契约返回有效后缀、保护锚点和发现事实。"""
        self._record("load_model_context")
        count = len(self.messages)
        initial = self.activation.initial_session_message_count
        start = self.compaction.covered_message_count if self.compaction else 0
        protected = protected_run_indices(
            initial,
            count,
            self.messages[initial] if initial < count else None,
            self._read_state.last_ordinary_user_index,
        )
        return SessionContextSnapshot(
            header=SessionHeader(
                self.activation.session_id, self._revision, count, self.context_window
            ),
            compaction=self.compaction,
            raw_tail=tuple(self.messages[start:]),
            protected_indices=protected,
            protected_prefix_messages=tuple(
                (index, self.messages[index]) for index in protected if index < start
            ),
            tool_discovery=self._read_state.tool_discovery if include_tool_discovery else None,
        )

    def _append_messages(self, delta: Sequence[Msg]) -> None:
        """让测试端口的投影与提交消息同步推进。"""
        self._read_state = advance_session_read_state(self._read_state, len(self.messages), delta)
        self.messages.extend(delta)

    def commit_run_input(self, commit: RuntimeRunInputCommit) -> RuntimeCursor:
        """归档输入组，保持模型计数和 reservation 不变。"""
        self._record("commit_run_input")
        self._require_cursor(commit.cursor_before)
        if commit.cursor_before.position != "before_input":
            raise IrisRunConflictError("输入只能在 before_input 提交")
        self._append_messages(commit.message_delta)
        if commit.initial_context_window is not None:
            self.context_window = commit.initial_context_window
        self.cursor = commit.cursor_after
        self._revision += bool(commit.message_delta or commit.initial_context_window is not None)
        self.input_commits.append(commit)
        return self.cursor

    def reserve_model_step(self, cursor: RuntimeCursor) -> ModelStepReservation:
        """校验 cursor 并模拟预算预留。"""
        self._record("reserve_model_step")
        self._require_cursor(cursor)
        if self._outstanding_reservation is not None:
            raise IrisRunConflictError("fake port 不允许重叠 model reservation")
        granted = self._reserved < self.max_model_steps
        if granted:
            self._reserved += 1
            self._outstanding_reservation = cursor
        return ModelStepReservation(
            granted=granted,
            step_index=cursor.step_index,
            cursor=cursor,
            remaining_model_steps=self.max_model_steps - self._reserved if granted else 0,
            remaining_deadline_seconds=self.deadline,
        )

    def commit_model_step(self, commit: RuntimeModelStepCommit) -> RuntimeCursor:
        """提交模型消息与 cursor。"""
        self._record("commit_model_step")
        self._require_cursor(commit.cursor_before)
        self._consume_reservation(commit.cursor_before)
        self._require_model_transition(commit)
        self._remember_prepared_calls(commit.prepared_tool_calls)
        self._append_messages(commit.message_delta)
        self.cursor = commit.cursor_after
        self._revision += 1
        self.model_commits.append(commit)
        return self.cursor

    def record_compaction_usage(self, usage: TokenUsage) -> None:
        """记录每个摘要响应独立提交的用量。"""
        self._record("record_compaction_usage")
        self.compaction_usages.append(usage)

    def commit_context_projection(self, commit: RuntimeContextProjectionCommit) -> RuntimeCursor:
        """模拟发送前采用，保持模型 reservation。"""
        self._record("commit_context_projection")
        self._require_cursor(commit.cursor_before)
        if commit.expected_session_revision != self._revision:
            raise IrisRunConflictError("fake port 投影快照 revision 不匹配")
        assert self.context_window is not None
        self.context_window = append_result_projections(self.context_window, commit.additions)
        self._revision += 1
        self.projection_commits.append(commit)
        return self.cursor

    def commit_compaction(self, commit: RuntimeCompactionCommit) -> RuntimeCursor:
        """更新摘要与 session revision，保持 pending reservation。"""
        self._record("commit_compaction")
        self._require_cursor(commit.cursor_before)
        if commit.expected_session_revision != self._revision:
            raise IrisRunConflictError("fake port 摘要快照 revision 不匹配")
        self.compaction = commit.compaction
        self.context_window = commit.context_window
        self._revision += 1
        self.compaction_commits.append(commit)
        return self.cursor

    def claim_tool_call(self, call: RuntimeToolCall) -> ToolCallClaim:
        """对 exact tool subject 提交幂等 claim。"""
        self._record("claim_tool_call")
        existing = self.claims.get(call.tool_call_id)
        if existing is not None:
            if existing[0] != call:
                raise IrisRunConflictError("fake port tool claim identity 已变化")
            return existing[1]
        self._require_claimable_tool_call(call)
        claim = ToolCallClaim(
            run_id=call.run_id,
            activation_id=call.activation_id,
            tool_call_id=call.tool_call_id,
            tool_name=call.tool_name,
            fingerprint=call.fingerprint,
            tool_version=call.tool_version + 1,
        )
        self.claims[call.tool_call_id] = (call, claim)
        return claim

    def commit_tool_result(self, commit: RuntimeToolResultCommit) -> RuntimeCursor:
        """提交工具结果、消息与 cursor。"""
        self._record("commit_tool_result")
        self._require_current_tool_call(commit.tool_call)
        if commit.claim is not None:
            stored = self.claims.get(commit.tool_call.tool_call_id)
            if stored is None or stored != (commit.tool_call, commit.claim):
                raise IrisRunConflictError("fake port tool result claim 不匹配")
        elif not self._claimless_result_allowed(commit):
            raise IrisRunConflictError("fake port 普通 effect result 缺少 durable claim")
        self._require_single_step_cursor(commit)
        self._append_messages(commit.message_delta)
        self.cursor = commit.cursor_after
        self._revision += 1
        self.tool_commits.append(commit)
        return self.cursor

    def suspend(self, suspension: RuntimeSuspension) -> RuntimeSuspensionResult:
        """原子提交模型消息、cursor 与 pending interaction。"""
        self._record("suspend")
        self._require_cursor(suspension.cursor_before)
        if suspension.cursor_before.position == "before_model":
            self._consume_reservation(suspension.cursor_before)
        elif self._outstanding_reservation is not None:
            raise IrisRunConflictError("fake port tool-batch suspend 遇到未消费 reservation")
        self._require_suspension_transition(suspension)
        self._remember_prepared_calls(suspension.prepared_tool_calls)
        prompt = suspension.interaction_request.prompt
        if isinstance(prompt, QuestionPrompt):
            interaction_kind = "question"
        elif isinstance(prompt, PermissionPrompt):
            interaction_kind = "permission"
        else:
            raise IrisRunConflictError("fake port 收到未知 interaction prompt")
        self._interaction_kinds[suspension.interaction_request.tool_call.tool_call_id] = (
            interaction_kind
        )
        self._append_messages(suspension.message_delta)
        self.cursor = suspension.cursor
        self._revision += 1
        self.suspensions.append(suspension)
        interaction = HumanInteraction(
            session_id=self.activation.session_id,
            run_id=self.activation.run_id,
            step_index=suspension.cursor.step_index,
            tool_call_id=suspension.interaction_request.tool_call.tool_call_id,
            request=suspension.interaction_request,
            expires_at=suspension.expires_at,
        )
        return RuntimeSuspensionResult(cursor=self.cursor, interaction=interaction)

    def cancellation_requested(self) -> bool:
        """返回 durable cancellation request。"""
        self._record("cancellation_requested")
        return self.cancel_requested

    def load_subagent_link(self, *, tool_call_id: str) -> SubagentRunLink | None:
        """读取测试设置的 exact child link。"""
        return self.subagent_links.get(tool_call_id)

    def rebind_subagent_proxy(
        self,
        *,
        call: SubagentParentCall,
        waiting: ChildWaiting,
        cursor: RuntimeCursor,
    ) -> RuntimeSuspensionResult:
        """记录专用 rebind 并返回 parent proxy，不推进 cursor。"""
        self._record("rebind_subagent_proxy")
        self._require_cursor(cursor)
        tool = self._prepared_calls[call.parent_tool_call_id]
        self.subagent_rebinds.append(waiting)
        proxy = HumanInteraction(
            run_id=call.parent_run_id,
            session_id=self.activation.session_id,
            step_index=tool.step_index,
            tool_call_id=tool.tool_call_id,
            expires_at=waiting.proxy_expires_at,
            request=HumanInteractionRequest(
                tool_call=ToolCallSnapshot(
                    tool_call_id=tool.tool_call_id,
                    tool_name=tool.tool_name,
                    arguments=tool.arguments,
                    fingerprint=tool.fingerprint,
                    workspace_root="workspace",
                ),
                prompt=waiting.child_interaction.request.prompt,
                subagent_origin=SubagentProxyOrigin(
                    child_run_id=waiting.child_run_id,
                    child_interaction_id=waiting.child_interaction.interaction_id,
                    agent_selector=tool.arguments.get("agent") or "child",
                    expiry_owner=waiting.expiry_owner,
                ),
            ),
        )
        return RuntimeSuspensionResult(cursor=cursor, interaction=proxy)

    def finalize_subagent_result(
        self,
        *,
        call: SubagentParentCall,
        result: ToolResult,
        cursor_after: RuntimeCursor,
    ) -> RuntimeCursor:
        """记录 child final 并提交唯一 parent message。"""
        self._record("finalize_subagent_result")
        self.subagent_finalizations.append(result)
        self._append_messages((result.to_msg(),))
        self.cursor = cursor_after
        self._revision += 1
        return self.cursor

    def remaining_deadline_seconds(self) -> float | None:
        """返回测试配置的剩余 deadline。"""
        self._record("remaining_deadline_seconds")
        return self.deadline

    def _require_cursor(self, cursor: RuntimeCursor) -> None:
        if cursor != self.cursor:
            raise IrisRunConflictError("fake port cursor 已过期")

    def _consume_reservation(self, cursor: RuntimeCursor) -> None:
        if self._outstanding_reservation != cursor:
            raise IrisRunConflictError("fake port model commit/suspend 缺少对应 reservation")
        self._outstanding_reservation = None

    def _remember_prepared_calls(self, calls: Sequence[RuntimeToolCall]) -> None:
        self._prepared_calls = {call.tool_call_id: call for call in calls}

    def _require_model_transition(self, commit: RuntimeModelStepCommit) -> None:
        before = commit.cursor_before
        after = commit.cursor_after
        assistant = commit.assistant_message
        if before.position != "before_model":
            raise IrisRunConflictError("fake port model commit 必须从 before_model 开始")
        if not commit.message_delta:
            raise IrisRunConflictError("fake port model commit 缺少精确 assistant delta")
        calls = tuple(assistant.tool_calls)
        if calls:
            valid = (
                commit.message_delta[-1] == assistant
                and after.position == "tool_batch"
                and after.step_index == before.step_index
                and after.next_tool_index == 0
                and after.tool_calls == calls
                and not after.tool_results
                and after.assistant_message == assistant
                and after.todo_reminder_step == before.todo_reminder_step
                and self._prepared_match_calls(commit.prepared_tool_calls, calls)
            )
        else:
            outcome_ready = (
                commit.message_delta[-1] == assistant
                and after.position == "outcome_ready"
                and after.step_index == before.step_index
                and not after.tool_calls
                and not after.tool_results
                and after.assistant_message == assistant
                and after.todo_reminder_step == before.todo_reminder_step
                and not commit.prepared_tool_calls
                and commit.resumability is CheckpointResumability.OUTCOME_READY
            )
            steered = (
                len(commit.message_delta) >= 2
                and commit.message_delta[-2] == assistant
                and commit.message_delta[-1].role.value == "user"
                and after.position == "before_model"
                and after.step_index == before.step_index + 1
                and not after.tool_calls
                and not after.tool_results
                and after.assistant_message is None
                and after.todo_reminder_step == before.todo_reminder_step
                and not commit.prepared_tool_calls
                and commit.resumability is CheckpointResumability.SAFE
            )
            reminded = (
                commit.message_delta == (assistant,)
                and after.position == "before_model"
                and after.step_index == before.step_index + 1
                and before.todo_reminder_step is None
                and after.todo_reminder_step == after.step_index
                and not after.visible_tool_names
                and not after.tool_calls
                and not after.tool_results
                and after.next_tool_index == 0
                and after.assistant_message is None
                and not commit.prepared_tool_calls
                and commit.resumability is CheckpointResumability.SAFE
            )
            valid = outcome_ready or steered or reminded
        if not valid:
            raise IrisRunConflictError("fake port model commit cursor/message/prepared 转换无效")

    def _require_suspension_transition(self, suspension: RuntimeSuspension) -> None:
        before = suspension.cursor_before
        cursor = suspension.cursor
        assistant = suspension.assistant_message
        calls = tuple(assistant.tool_calls)
        if before.position == "before_model":
            valid = (
                bool(suspension.message_delta)
                and suspension.message_delta[-1] == assistant
                and cursor.position == "tool_batch"
                and cursor.step_index == before.step_index
                and cursor.next_tool_index == 0
                and cursor.tool_calls == calls
                and cursor.assistant_message == assistant
                and cursor.todo_reminder_step == before.todo_reminder_step
                and self._prepared_match_calls(suspension.prepared_tool_calls, calls)
            )
        else:
            remaining = before.tool_calls[before.next_tool_index :]
            valid = (
                not suspension.message_delta
                and cursor == before
                and assistant == before.assistant_message
                and self._prepared_match_calls(
                    suspension.prepared_tool_calls,
                    remaining,
                    start=before.next_tool_index + 1,
                )
                and bool(suspension.prepared_tool_calls)
                and suspension.interaction_request.tool_call.tool_call_id
                == suspension.prepared_tool_calls[0].tool_call_id
            )
        request_call = suspension.interaction_request.tool_call
        prepared_gate = next(
            (
                call
                for call in suspension.prepared_tool_calls
                if call.tool_call_id == request_call.tool_call_id
            ),
            None,
        )
        if (
            not valid
            or prepared_gate is None
            or prepared_gate.tool_name != request_call.tool_name
            or prepared_gate.arguments != request_call.arguments
            or prepared_gate.fingerprint != request_call.fingerprint
        ):
            raise IrisRunConflictError("fake port suspension cursor/message/gate 转换无效")

    @staticmethod
    def _prepared_match_calls(
        prepared: Sequence[RuntimeToolCall],
        calls: Sequence[ToolUseBlock],
        *,
        start: int = 1,
    ) -> bool:
        return len(prepared) == len(calls) and all(
            fact.ordinal == ordinal and fact.tool_call_id == call.id and fact.tool_name == call.name
            for ordinal, fact, call in zip(
                range(start, start + len(calls)),
                prepared,
                calls,
                strict=True,
            )
        )

    def _claimless_result_allowed(self, commit: RuntimeToolResultCommit) -> bool:
        result = commit.result
        kind = self._interaction_kinds.get(commit.tool_call.tool_call_id)
        if kind == "question":
            return not result.is_error
        if kind == "permission":
            return (
                result.is_error
                and result.error is not None
                and result.error.code == "USER_REJECTED"
            )
        return (
            result.is_error
            and result.error is not None
            and result.error.code
            in {
                "CIRCUIT_OPEN",
                "NOT_FOUND",
                "PERMISSION_ERROR",
                "TOOL_NOT_ALLOWED",
                "VALIDATION_ERROR",
            }
        )

    def _require_current_tool_call(self, call: RuntimeToolCall) -> None:
        self._require_claimable_tool_call(call)
        if call.ordinal != self.cursor.next_tool_index + 1:
            raise IrisRunConflictError("fake port tool fact 跳过或改变当前 cursor 调用")

    def _require_claimable_tool_call(self, call: RuntimeToolCall) -> None:
        if (
            call.run_id != self.activation.run_id
            or call.activation_id != self.activation.activation_id
        ):
            raise IrisRunConflictError("fake port 收到跨 run/activation tool fact")
        if self.cursor.position != "tool_batch":
            raise IrisRunConflictError("fake port 当前 cursor 不是 tool batch")
        index = call.ordinal - 1
        if index < self.cursor.next_tool_index or index >= len(self.cursor.tool_calls):
            raise IrisRunConflictError("fake port tool claim 不在未提交 batch 后缀中")
        expected = self.cursor.tool_calls[index]
        if (
            call.step_index != self.cursor.step_index
            or call.tool_call_id != expected.id
            or call.tool_name != expected.name
        ):
            raise IrisRunConflictError("fake port tool fact 改变 cursor exact subject")
        prepared = self._prepared_calls.get(call.tool_call_id)
        if prepared is not None and (
            call.step_index != prepared.step_index
            or call.ordinal != prepared.ordinal
            or call.tool_call_id != prepared.tool_call_id
            or call.tool_name != prepared.tool_name
            or call.arguments != prepared.arguments
            or call.fingerprint != prepared.fingerprint
        ):
            raise IrisRunConflictError("fake port tool fact 与 prepared subject 不匹配")

    def _require_single_step_cursor(self, commit: RuntimeToolResultCommit) -> None:
        before = self.cursor
        after = commit.cursor_after
        expected_results = (*before.tool_results, commit.result)
        is_last = before.next_tool_index + 1 == len(before.tool_calls)
        if is_last:
            valid = (
                after.position == "before_model"
                and after.step_index == before.step_index + 1
                and not after.tool_calls
                and not after.tool_results
                and after.todo_reminder_step == before.todo_reminder_step
            )
        else:
            valid = (
                after.position == "tool_batch"
                and after.step_index == before.step_index
                and after.next_tool_index == before.next_tool_index + 1
                and after.tool_calls == before.tool_calls
                and after.tool_results == expected_results
                and after.assistant_message == before.assistant_message
                and after.todo_reminder_step == before.todo_reminder_step
            )
        if not valid:
            raise IrisRunConflictError("fake port tool result 必须精确推进一个 cursor 调用")

    def _record(self, operation: str) -> None:
        self.events.append(operation)
        if self.fail_at == operation:
            raise IrisRunPersistenceError("模拟 required commit 失败", operation=operation)


def start_activation(
    *,
    input: str = "当前问题",
    run_id: str = "run-1",
    activation_id: str = "activation-1",
    session_id: str = "session-1",
    initial_session_message_count: int = 0,
    options: RuntimeExecutionOptions | None = None,
) -> RuntimeActivationInput:
    """构造从 step 0 开始的 start activation。"""
    return RuntimeActivationInput(
        run_id=run_id,
        activation_id=activation_id,
        session_id=session_id,
        kind="start",
        run_input=input,
        initial_session_message_count=initial_session_message_count,
        cursor=RuntimeCursor(
            todo_reminder_step=None, position="before_input", step_index=0, visible_tool_names=()
        ),
        options=options or RuntimeExecutionOptions(),
    )


def resume_activation(
    cursor: RuntimeCursor,
    *,
    run_id: str = "run-1",
    activation_id: str = "activation-2",
    session_id: str = "session-1",
    run_input: str = "当前问题",
    initial_session_message_count: int = 0,
    options: RuntimeExecutionOptions | None = None,
    kind: str = "resume",
    interaction_projection: ToolResult | RuntimeApprovedToolCall | None = None,
) -> RuntimeActivationInput:
    """构造绑定 durable cursor 的 resume/recover activation。"""
    return RuntimeActivationInput(
        run_id=run_id,
        activation_id=activation_id,
        session_id=session_id,
        kind=kind,
        run_input=run_input,
        initial_session_message_count=initial_session_message_count,
        cursor=cursor,
        options=options or RuntimeExecutionOptions(),
        interaction_projection=interaction_projection,
    )


class FakeProvider:
    """测试用 provider，只记录请求并按顺序返回预设响应。"""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self._requests: list[LLMRequest] = []

    @property
    def requests(self) -> list[LLMRequest]:
        """返回已捕获的请求快照。"""
        return list(self._requests)

    def estimate_input_tokens(self, request: LLMRequest) -> int:
        """为非计量测试返回固定输入估算。"""
        return 1

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """记录请求并返回下一条预设响应。"""
        self._requests.append(request)
        if not self._responses:
            raise IrisProviderError("FakeProvider 响应已耗尽", provider="fake")
        return self._responses.pop(0)


class FakeStreamingProvider(FakeProvider):
    """测试用 streaming provider，按请求顺序返回 typed event streams。"""

    def __init__(
        self,
        streams: Sequence[Sequence[ModelStreamEvent]],
        responses: Sequence[LLMResponse] = (),
    ) -> None:
        super().__init__(responses)
        self._streams = [list(events) for events in streams]
        self._stream_requests: list[LLMRequest] = []

    @property
    def stream_requests(self) -> list[LLMRequest]:
        """返回已捕获的流式请求快照。"""
        return list(self._stream_requests)

    async def stream(self, request: LLMRequest) -> AsyncIterator[ModelStreamEvent]:
        """记录请求并依次产出下一组 typed events。"""
        self._stream_requests.append(request)
        if not self._streams:
            raise IrisProviderError("FakeStreamingProvider 流已耗尽", provider="fake")
        for event in self._streams.pop(0):
            yield event


def build_runtime(
    *,
    agent_config: AgentConfig,
    context_input: ContextBuildInput,
    provider: CompletionProvider,
    context_builder: ContextBuilder | None = None,
    assembler: RuntimeMessageAssembler | None = None,
    tool_registry: ToolRegistry | None = None,
    tool_view: ToolRegistryView | None = None,
    tool_executor: ToolExecutor | None = None,
    workspace_root: Path,
    permission_policy: PermissionPolicy | None = None,
    memory_service: MemoryService | None = None,
    observability: Observability | None = None,
) -> AgentRuntime:
    """为测试构造包含一致依赖图的 runtime。"""
    registry = tool_registry or (tool_view.registry if tool_view is not None else ToolRegistry())
    resolved_tool_view = tool_view or registry.view()
    resolved_policy = permission_policy or DefaultPermissionPolicy()
    resolved_tool_executor = tool_executor or ToolExecutor(
        registry,
        permission_policy=resolved_policy,
    )
    prompt_source = PromptSource.initialize(workspace_root, agent_config.prompts.root)
    observability = observability if observability is not None else Observability()
    environment = RuntimeEnvironment(
        agent_config=agent_config,
        context_input=context_input,
        provider=observe_provider(provider, observability),
        prompt_source=prompt_source,
        prompt_snapshot=prompt_source.snapshot(),
        context_builder=context_builder or ContextBuilder(),
        assembler=assembler or RuntimeMessageAssembler(),
        tool_bridge=ToolBridge(
            tool_view=resolved_tool_view,
            tool_executor=resolved_tool_executor,
        ),
        workspace_root=workspace_root,
        memory_service=memory_service,
        observability=observability,
    )
    return AgentRuntime(environment)
