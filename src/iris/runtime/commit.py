"""Inner engine 所需的 required commit port 与事务 DTO。"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

from .. import lifecycle as lc
from ..exceptions import IrisRunConflictError, IrisRunStateError
from ..hitl import HumanInteraction, HumanInteractionRequest, make_call_fingerprint
from ..lifecycle.models import SubagentRunLink
from ..message import Msg
from ..tools import PreparedToolCall, ToolEffectGuard, ToolResult
from ..tools.subagent import ChildWaiting, SubagentParentCall
from .models import RuntimeActivationInput, RuntimeCursor


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelStepReservation:
    """Provider effect 前的 durable model-step reservation。"""
    granted: bool
    step_index: int
    cursor: RuntimeCursor
    remaining_model_steps: int
    remaining_deadline_seconds: float | None = None

@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeToolCall:
    """Runtime 提交给 port 的精确 prepared tool fact。"""
    run_id: str
    activation_id: str
    step_index: int
    ordinal: int
    tool_call_id: str
    tool_name: str
    arguments: dict[str, object]
    fingerprint: str
    interaction_id: str | None = None
    tool_version: int = 1

@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallClaim:
    """工具 effect 前由 commit port 返回的 durable claim。"""
    run_id: str
    activation_id: str
    tool_call_id: str
    tool_name: str
    fingerprint: str
    tool_version: int

@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeRunInputCommit:
    """首个模型请求前的完整历史输入组与首建窗口提交事实。"""
    cursor_before: RuntimeCursor
    message_delta: tuple[Msg, ...]
    cursor_after: RuntimeCursor
    initial_context_window: lc.SessionContextWindow | None = None

@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeContextProjectionCommit:
    """主请求发送前采用的正文增量，不改变 cursor 与模型 reservation。"""
    cursor_before: RuntimeCursor
    expected_session_revision: int
    additions: tuple[lc.SessionToolResultProjection, ...]

@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeCompactionCommit:
    """替换历史投影、上下文窗口并保持当前模型步 reservation 的提交事实。"""
    cursor_before: RuntimeCursor
    expected_session_revision: int
    compaction: lc.SessionCompaction
    context_window: lc.SessionContextWindow
    before_input_tokens: int
    after_input_tokens: int

@dataclass(frozen=True, slots=True, kw_only=True)
class _ModelFacts:
    """一次 provider response 的完整原子提交事实。"""
    cursor_before: RuntimeCursor
    message_delta: tuple[Msg, ...] = ()
    assistant_message: Msg
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    resumability: lc.CheckpointResumability = lc.CheckpointResumability.SAFE

@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeModelStepCommit(_ModelFacts):
    """提交模型响应和后继游标。"""
    prepared_tool_calls: tuple[RuntimeToolCall, ...] = ()
    cursor_after: RuntimeCursor

@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeToolResultCommit:
    """一次 claimed 或 preflight-only 工具结果的原子提交事实。"""
    tool_call: RuntimeToolCall
    claim: ToolCallClaim | None = None
    result: ToolResult
    message_delta: tuple[Msg, ...]
    cursor_after: RuntimeCursor

@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeSuspension(_ModelFacts):
    """将工具批次和交互原子挂起。"""
    prepared_tool_calls: tuple[RuntimeToolCall, ...]
    cursor: RuntimeCursor
    interaction_request: HumanInteractionRequest
    expires_at: datetime | None = None

@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeSuspensionResult:
    """等待事务成功后返回给 engine 的 durable projection。"""
    cursor: RuntimeCursor
    interaction: HumanInteraction

class RuntimeCommitPort(Protocol):
    """Runner-owned required commit boundary。"""
    def load_session_header(self) -> lc.SessionHeader:
        """只读输入准备所需的计数、上下文窗口与 revision。"""
    def load_model_context(self, *, include_tool_discovery: bool) -> lc.SessionContextSnapshot:
        """读取当前 run 的有效历史及同一版本的发现状态。"""
    def commit_run_input(self, commit: RuntimeRunInputCommit) -> RuntimeCursor:
        """原子归档输入组并进入 before_model，不消耗模型步。"""
    def reserve_model_step(self, cursor: RuntimeCursor) -> ModelStepReservation:
        """在 provider effect 前预留一个模型步。"""
    def commit_model_step(self, commit: RuntimeModelStepCommit) -> RuntimeCursor:
        """提交 provider response、history、tool intents 与 cursor。"""
    def record_compaction_usage(self, usage: lc.TokenUsage) -> None:
        """记录一份已返回的摘要响应用量。"""
    def commit_compaction(self, commit: RuntimeCompactionCommit) -> RuntimeCursor:
        """原子提交摘要投影，返回保持不变的执行 cursor。"""
    def commit_context_projection(self, commit: RuntimeContextProjectionCommit) -> RuntimeCursor:
        """原子采用正文增量，保持 pending reservation 与原始历史。"""
    def claim_tool_call(self, call: RuntimeToolCall) -> ToolCallClaim:
        """在工具 effect 前 durable claim 精确调用。"""
    def commit_tool_result(self, commit: RuntimeToolResultCommit) -> RuntimeCursor:
        """提交工具结果、history 与更新后的 cursor。"""
    def suspend(self, suspension: RuntimeSuspension) -> RuntimeSuspensionResult:
        """原子提交模型事实并结束当前 activation 为 waiting。"""
    def load_subagent_link(self, *, tool_call_id: str) -> SubagentRunLink | None:
        """按绑定 parent run 与工具 ID 点查 link。"""
    def rebind_subagent_proxy(
        self, *, call: SubagentParentCall, waiting: ChildWaiting, cursor: RuntimeCursor,
    ) -> RuntimeSuspensionResult:
        """保持当前工具未提交并原子挂起 parent。"""
    def finalize_subagent_result(
        self, *, call: SubagentParentCall, result: ToolResult, cursor_after: RuntimeCursor,
    ) -> RuntimeCursor:
        """Child terminal 后原子提交 parent 工具结果与 cursor。"""
    def cancellation_requested(self) -> bool:
        """读取 logical run 的 durable cancellation request。"""
    def remaining_deadline_seconds(self) -> float | None:
        """返回当前 run deadline 的剩余秒数。"""

def build_runtime_tool_call(
    *, activation: RuntimeActivationInput, cursor: RuntimeCursor, prepared: PreparedToolCall,
    workspace_root: Path, ordinal: int | None = None, interaction_id: str | None = None,
) -> RuntimeToolCall:
    """把一条 revalidated/preflight 调用转换为 durable tool fact。"""
    arguments: dict[str, object] = dict(
        prepared.arguments if prepared.validated_input is not None else prepared.tool_use.input
    )
    if prepared.human_request is not None:
        fingerprint = prepared.human_request.tool_call.fingerprint
    else:
        fingerprint = make_call_fingerprint(
            session_id=activation.session_id, run_id=activation.run_id,
            tool_call_id=prepared.tool_use.id, tool_name=prepared.tool_use.name,
            arguments=arguments, workspace_root=str(workspace_root.resolve()),
        )
    return RuntimeToolCall(
        run_id=activation.run_id, activation_id=activation.activation_id,
        step_index=cursor.step_index, ordinal=ordinal or cursor.next_tool_index + 1,
        tool_call_id=prepared.tool_use.id, tool_name=prepared.tool_use.name, arguments=arguments,
        fingerprint=fingerprint, interaction_id=interaction_id,
    )

@dataclass(slots=True, kw_only=True)
class CommitPortToolEffectGuard(ToolEffectGuard):
    """单次调用的认领凭据，同一工具重复进入时只认领一次。"""
    activation: RuntimeActivationInput
    cursor: RuntimeCursor
    commits: RuntimeCommitPort
    workspace_root: Path
    tool_index: int | None = None
    interaction_id: str | None = None
    ordinal: int = field(init=False)
    _call: RuntimeToolCall | None = field(init=False, default=None)
    _claim: ToolCallClaim | None = field(init=False, default=None)
    def __post_init__(self) -> None:
        index = self.cursor.next_tool_index if self.tool_index is None else self.tool_index
        if self.cursor.position != "tool_batch" or not (
            self.cursor.next_tool_index <= index < len(self.cursor.tool_calls)
        ):
            raise IrisRunStateError("effect guard tool 索引不在未提交 batch 后缀中")
        self.ordinal = index + 1
    def before_effect(self, prepared: PreparedToolCall) -> None:
        """刷新权限后的实际调用必须匹配预检身份及提交端口返回的版本。"""
        if prepared.tool_use != self.cursor.tool_calls[self.ordinal - 1]:
            raise IrisRunConflictError("revalidated tool call 与 cursor subject 不匹配")
        call = build_runtime_tool_call(
            activation=self.activation, cursor=self.cursor, prepared=prepared,
            workspace_root=self.workspace_root, ordinal=self.ordinal,
            interaction_id=self.interaction_id,
        )
        if self._call is not None:
            if self._call != call:
                raise IrisRunConflictError("相同 tool call ID 的 claim subject 已变化")
            return
        claim = self.commits.claim_tool_call(call)
        if claim != ToolCallClaim(
            run_id=call.run_id, activation_id=call.activation_id, tool_call_id=call.tool_call_id,
            tool_name=call.tool_name, fingerprint=call.fingerprint,
            tool_version=call.tool_version + 1,
        ):
            raise IrisRunConflictError("commit port 返回的 tool claim identity 不匹配")
        self._call, self._claim = call, claim
    def claim_for(self, tool_call_id: str) -> ToolCallClaim | None:
        """按调用 ID 读取已确认的凭据。"""
        return self._claim if self._claim and self._claim.tool_call_id == tool_call_id else None
    def call_for(self, tool_call_id: str) -> RuntimeToolCall | None:
        """按调用 ID 读取实际认领的工具调用。"""
        return self._call if self._call and self._call.tool_call_id == tool_call_id else None
