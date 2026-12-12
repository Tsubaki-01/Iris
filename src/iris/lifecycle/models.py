"""Logical run 生命周期的纯数据契约。

本模块只定义可持久化模型与投影函数，不拥有运行控制流或具体存储实现。

Example:
    request = AgentRunRequest(input="hello", run_id="run-1")
    options = AgentRunOptions()
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ..exceptions import IrisRunStateError
from ..hitl.models import HumanInteraction
from ..message.llm import ProviderOptions, ResponseFormat, ToolChoice
from ..message.message import DataBlock, ImageBlock, Msg
from ..tools.base import ToolResult

_REQUEST_OPTION_ADAPTERS = {
    "tool_choice": TypeAdapter(ToolChoice | None),
    "response_format": TypeAdapter(ResponseFormat | None),
    "provider_options": TypeAdapter(ProviderOptions),
}

RunErrorSource = Literal[
    "config", "context", "provider", "tool", "memory", "session", "runtime", "lifecycle",
    "persistence",
]


class RunPhase(StrEnum):
    """Logical run 的外部可见阶段。"""

    ACTIVE = "active"
    WAITING = "waiting"
    TERMINAL = "terminal"


class RunStopReason(StrEnum):
    """Terminal run 的稳定停止原因。"""

    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    INTERACTION_EXPIRED = "interaction_expired"
    BUDGET_EXHAUSTED = "budget_exhausted"
    OUTCOME_UNKNOWN = "outcome_unknown"


class ToolErrorPolicy(StrEnum):
    """工具错误进入下一模型步或立即停止的策略。"""

    RETURN_TO_MODEL = "return_to_model"
    STOP = "stop"


class ActivationKind(StrEnum):
    """Activation 的创建来源。"""

    START = "start"
    RESUME = "resume"
    RECOVER = "recover"


class ActivationStatus(StrEnum):
    """Activation 的 durable 状态。"""

    ACTIVE = "active"
    SETTLED = "settled"
    ABANDONED = "abandoned"


class ActivationOutcome(StrEnum):
    """已结束 activation 的事实结果。"""

    COMPLETED = "completed"
    SUSPENDED = "suspended"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RECOVERED = "recovered"
    OUTCOME_UNKNOWN = "outcome_unknown"


class CheckpointResumability(StrEnum):
    """Checkpoint 是否允许安全恢复。"""

    SAFE = "safe"
    OUTCOME_READY = "outcome_ready"
    BLOCKED_UNKNOWN = "blocked_unknown"


class ToolCallPhase(StrEnum):
    """工具调用的 durable effect 状态。"""

    PREPARED = "prepared"
    CLAIMED = "claimed"
    COMMITTED = "committed"
    OUTCOME_UNKNOWN = "outcome_unknown"


class RecoveryDisposition(StrEnum):
    """活跃 run 恢复时对旧 activation 的处置。"""

    RESUME = "resume"
    FINALIZE = "finalize"
    OUTCOME_UNKNOWN = "outcome_unknown"


class RunEventKind(StrEnum):
    """Lifecycle store 发布的 durable 事件类别。"""

    RUN_STARTED = "run.started"
    ACTIVATION_STARTED = "activation.started"
    MODEL_STEP_RESERVED = "model_step.reserved"
    MODEL_STEP_COMMITTED = "model_step.committed"
    CONTEXT_COMPACTED = "context.compacted"
    TOOL_CALL_CLAIMED = "tool_call.claimed"
    TOOL_CALL_COMMITTED = "tool_call.committed"
    TOOL_CALL_OUTCOME_UNKNOWN = "tool_call.outcome_unknown"
    INTERACTION_SUSPENDED = "interaction.suspended"
    INTERACTION_RESOLVED = "interaction.resolved"
    CANCELLATION_REQUESTED = "run.cancellation_requested"
    ACTIVATION_ABANDONED = "activation.abandoned"
    RUN_TERMINAL = "run.terminal"


def validate_json_safe(value: Any, field_name: str) -> Any:
    """验证值能以严格 JSON 形式持久化，并原样返回。"""
    try:
        json.dumps(value, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 必须是 JSON-safe 数据") from exc
    return value


def _json_object(value: dict[str, Any], info: ValidationInfo) -> dict[str, Any]:
    return validate_json_safe(value, field_name=str(info.field_name))


_JsonObject = Annotated[dict[str, Any], AfterValidator(_json_object)]


def _trim_required(value: str, *, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} 不能为空")
    return normalized


def _validate_text(value: str, info: ValidationInfo) -> str:
    return _trim_required(value, field_name=str(info.field_name))


_RequiredText = Annotated[str, AfterValidator(_validate_text)]


def normalize_run_input(value: str | list[DataBlock]) -> str | list[DataBlock]:
    """在 public admission 边界规范化文字，保留有效数据块的顺序和内容。"""
    if isinstance(value, str):
        return _trim_required(value, field_name="input")
    if not any(isinstance(block, ImageBlock) or block.text.strip() for block in value):
        raise ValueError("input 至少需要文字或图片")
    return value


def _aware_utc(value: datetime, info: ValidationInfo) -> datetime:
    if value.utcoffset() is None:
        raise ValueError(f"{info.field_name} 必须包含时区")
    return value.astimezone(UTC)


_AwareUTC = Annotated[datetime, AfterValidator(_aware_utc)]
_OptionalAwareUTC = _AwareUTC | None


class _FrozenModel(BaseModel):
    """Lifecycle 数据模型的统一不可变配置。"""

    model_config = ConfigDict(extra="forbid", frozen=True, use_enum_values=False)


class SubagentRunLink(_FrozenModel):
    """父工具调用到唯一 child run 的 durable locator。"""

    parent_run_id: _RequiredText
    parent_tool_call_id: _RequiredText
    child_run_id: _RequiredText
    agent_selector: _RequiredText


class RunLimits(_FrozenModel):
    """一次 logical run 的固定预算与截止约束。"""

    max_model_steps: int = Field(default=20, gt=0)
    deadline_at: _OptionalAwareUTC = None
    interaction_timeout_seconds: float | None = Field(default=None, gt=0)


class AgentRunRequest(_FrozenModel):
    """调用方提交的一次 logical run 请求。"""

    input: str | list[DataBlock]
    session_id: _RequiredText = "default"
    run_id: _RequiredText | None = None
    metadata: _JsonObject = Field(default_factory=dict)

    @field_validator("input")
    @classmethod
    def _validate_input(cls, value: str | list[DataBlock]) -> str | list[DataBlock]:
        return normalize_run_input(value)


class RuntimeExecutionOptions(_FrozenModel):
    """每次 activation 固定使用的 runtime 行为选项。"""

    include_tools: bool = True
    request_options: dict[str, Any] = Field(default_factory=dict)
    tool_timeout_seconds: float | None = Field(default=None, gt=0)
    tool_error_policy: ToolErrorPolicy = ToolErrorPolicy.RETURN_TO_MODEL

    @field_validator("request_options")
    @classmethod
    def _validate_request_options(cls, value: dict[str, Any]) -> dict[str, Any]:
        options = validate_json_safe(value, field_name="request_options")
        return {
            key: _REQUEST_OPTION_ADAPTERS[key].validate_python(item)
            if key in _REQUEST_OPTION_ADAPTERS
            else item
            for key, item in options.items()
        }


class AgentRunOptions(_FrozenModel):
    """Logical run 的完整固定选项。"""

    limits: RunLimits = Field(default_factory=RunLimits)
    runtime: RuntimeExecutionOptions = Field(default_factory=RuntimeExecutionOptions)


class TokenUsage(_FrozenModel):
    """Provider 返回的一组独立 token 计数。"""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class SessionCompaction(_FrozenModel):
    """覆盖原文前缀的完整摘要正文。"""

    summary: str = Field(pattern=r"\S")
    covered_message_count: int = Field(gt=0)


class MemoryOverviewSource(_FrozenModel):
    """已采用概览的来源快照，仅解释文本来源，不授予工具权限。"""

    namespace: str
    path: str
    source_revision: int | None = None


class SessionToolResultProjection(_FrozenModel):
    """当前窗口已采用的工具结果文字，以原始消息绝对位置定位。"""

    message_index: int = Field(ge=0)
    block_index: int = Field(ge=0)
    text: str


class SessionContextWindow(_FrozenModel):
    """Session 窗口采用的 memory 背景与稳定工具正文投影。"""

    memory_overview: str = ""
    mode: Literal["full", "navigation"] = "navigation"
    sources: tuple[MemoryOverviewSource, ...] = ()
    result_projections: tuple[SessionToolResultProjection, ...] = ()

    @field_validator("result_projections")
    @classmethod
    def _validate_projection_addresses(
        cls, value: tuple[SessionToolResultProjection, ...]
    ) -> tuple[SessionToolResultProjection, ...]:
        addresses = {(item.message_index, item.block_index) for item in value}
        if len(addresses) != len(value):
            raise ValueError("同一工具结果只能采用一份投影")
        return tuple(sorted(value, key=lambda item: (item.message_index, item.block_index)))


class RunUsage(_FrozenModel):
    """Logical run 已持久化的预算和 token 计数。"""

    model_steps_reserved: int = Field(default=0, ge=0)
    model_steps_committed: int = Field(default=0, ge=0)
    tool_calls_committed: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    compaction: TokenUsage = Field(default_factory=TokenUsage)

    @model_validator(mode="after")
    def _validate_counters(self) -> RunUsage:
        if self.model_steps_committed > self.model_steps_reserved:
            raise ValueError("committed model steps 不能超过 reserved model steps")
        if self.model_steps_reserved - self.model_steps_committed > 1:
            raise ValueError("single owner 不能存在多个未提交 model-step reservation")
        return self


class RunErrorInfo(_FrozenModel):
    """Logical run 对外返回的结构化错误。"""

    code: _RequiredText
    message: _RequiredText
    source: RunErrorSource
    details: _JsonObject = Field(default_factory=dict)


class _RunFacts(_FrozenModel):
    """持久记录与公开快照共有的运行事实。"""

    run_id: _RequiredText
    session_id: _RequiredText
    agent_id: _RequiredText
    phase: RunPhase
    stop_reason: RunStopReason | None = None
    revision: int = Field(ge=1)
    current_activation_id: _RequiredText | None = None
    pending_interaction_id: _RequiredText | None = None
    cancellation_requested_at: _OptionalAwareUTC = None
    cancellation_reason: _RequiredText | None = None
    checkpoint_sequence: int = Field(ge=0)
    last_event_sequence: int = Field(ge=1)
    created_at: _AwareUTC
    started_at: _AwareUTC
    updated_at: _AwareUTC
    finished_at: _OptionalAwareUTC = None

    def _check_state(self, limits: RunLimits, usage: RunUsage) -> None:
        terminal = self.phase is RunPhase.TERMINAL
        if (self.stop_reason is not None) != terminal or (self.finished_at is not None) != terminal:
            raise ValueError("仅终态运行必须同时包含 stop reason 和 finished time")
        if (self.current_activation_id is not None) != (self.phase is RunPhase.ACTIVE):
            raise ValueError("active phase 与 current activation 必须同时存在")
        if (self.pending_interaction_id is not None) != (self.phase is RunPhase.WAITING):
            raise ValueError("waiting phase 与 pending interaction 必须同时存在")
        if (self.cancellation_requested_at is None) != (self.cancellation_reason is None):
            raise ValueError("cancellation time 与 reason 必须同时存在")
        if usage.model_steps_reserved > limits.max_model_steps:
            raise ValueError("run usage 不能超过固定 model-step 预算")


class RunSnapshot(_RunFacts):
    """调用方可观察的 logical run 不可变快照。"""

    limits: RunLimits
    usage: RunUsage

    @model_validator(mode="after")
    def _validate_state(self) -> RunSnapshot:
        self._check_state(self.limits, self.usage)
        return self


class RunResult(_FrozenModel):
    """Waiting 或 terminal run 的 durable 对外结果。"""

    run: RunSnapshot
    assistant_message: Msg | None = None
    pending_interaction: HumanInteraction | None = None
    error: RunErrorInfo | None = None

    @model_validator(mode="after")
    def _validate_outcome(self) -> RunResult:
        if self.run.phase is RunPhase.ACTIVE:
            raise ValueError("active run 不产生 RunResult")
        if self.run.phase is RunPhase.WAITING:
            if self.pending_interaction is None or self.error is not None:
                raise ValueError("waiting result 必须且只能包含 pending interaction")
            if (
                self.pending_interaction.interaction_id != self.run.pending_interaction_id
                or self.pending_interaction.run_id != self.run.run_id
                or self.pending_interaction.session_id != self.run.session_id
            ):
                raise ValueError("waiting result 的 interaction identity 不匹配")
            return self
        if self.pending_interaction is not None:
            raise ValueError("terminal result 不能包含 pending interaction")
        if (
            self.run.stop_reason in {RunStopReason.FAILED, RunStopReason.OUTCOME_UNKNOWN}
            and self.error is None
        ):
            raise ValueError("failed/outcome_unknown result 必须包含 error")
        if self.run.stop_reason is RunStopReason.COMPLETED and self.error is not None:
            raise ValueError("completed result 不能包含 error")
        return self


class RunRecord(_RunFacts):
    """Store 内 logical run aggregate 的权威记录。"""

    request: AgentRunRequest
    options: AgentRunOptions
    initial_session_message_count: int = Field(ge=0)
    terminal_session_message_count: int | None = Field(default=None, ge=0)
    terminal_compaction: SessionCompaction | None = None
    usage: RunUsage = Field(default_factory=RunUsage)
    assistant_message: Msg | None = None
    error: RunErrorInfo | None = None

    @model_validator(mode="after")
    def _validate_state(self) -> RunRecord:
        if self.request.run_id != self.run_id or self.request.session_id != self.session_id:
            raise ValueError("stored request 必须绑定 record identity")
        self._check_state(self.options.limits, self.usage)
        if (self.phase is RunPhase.TERMINAL) != (self.terminal_session_message_count is not None):
            raise ValueError("terminal run 必须包含消息截点，非 terminal 必须为空")
        if self.terminal_compaction is not None and (
            self.terminal_session_message_count is None
            or self.terminal_compaction.covered_message_count > self.terminal_session_message_count
        ):
            raise ValueError("terminal 摘要覆盖范围不能超过终态消息截点")
        if self.phase is not RunPhase.TERMINAL and self.checkpoint_sequence < 1:
            raise ValueError("non-terminal run 必须包含 current checkpoint")
        return self


class RunControlSnapshot(_FrozenModel):
    """包含 session 归属与 activation/cancellation 事实的最小 run 投影。"""

    run_id: _RequiredText
    session_id: _RequiredText
    phase: RunPhase
    revision: int = Field(ge=1)
    current_activation_id: _RequiredText | None
    cancellation_requested_at: _OptionalAwareUTC
    cancellation_reason: _RequiredText | None
    last_event_sequence: int = Field(ge=1)
    updated_at: _AwareUTC

    @model_validator(mode="after")
    def _validate_control_facts(self) -> RunControlSnapshot:
        if (self.cancellation_requested_at is None) != (self.cancellation_reason is None):
            raise ValueError("cancellation time 与 reason 必须同时存在")
        if (self.phase is RunPhase.ACTIVE) != (self.current_activation_id is not None):
            raise ValueError("active phase 与 current activation 必须同时存在")
        return self


class SessionToolDiscovery(_FrozenModel):
    """由已提交原文增量折叠的会话工具发现事实。"""

    discovered_at: dict[str, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)
    used_at: dict[str, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)
    latest_search_names: tuple[str, ...] = ()
    protected_first_names: tuple[str, ...] = ()


class SessionReadState(_FrozenModel):
    """Store 与原文一起提交的派生读取状态。"""

    tool_discovery: SessionToolDiscovery = Field(default_factory=SessionToolDiscovery)
    last_ordinary_user_index: int | None = Field(default=None, ge=0)


class SessionSnapshot(_FrozenModel):
    """一个 session 的消息历史、固定上下文窗口与 CAS revision。"""

    session_id: _RequiredText
    revision: int = Field(default=0, ge=0)
    messages: list[Msg] = Field(default_factory=list)
    compaction: SessionCompaction | None = None
    context_window: SessionContextWindow | None = None
    forked_from_run_id: _RequiredText | None = None

    @model_validator(mode="after")
    def _validate_compaction(self) -> SessionSnapshot:
        if self.compaction is not None and self.compaction.covered_message_count > len(
            self.messages
        ):
            raise ValueError("摘要覆盖范围不能超过原文消息数")
        return self


class ActivationRecord(_FrozenModel):
    """一次 activation fence 的 durable 记录。"""

    activation_id: _RequiredText
    run_id: _RequiredText
    ordinal: int = Field(ge=1)
    kind: ActivationKind
    status: ActivationStatus
    outcome: ActivationOutcome | None = None
    started_at: _AwareUTC
    ended_at: _OptionalAwareUTC = None

    @model_validator(mode="after")
    def _validate_status(self) -> ActivationRecord:
        if self.status is ActivationStatus.ACTIVE:
            if self.outcome is not None or self.ended_at is not None:
                raise ValueError("active activation 不能包含结束事实")
        elif self.outcome is None or self.ended_at is None:
            raise ValueError("已结束 activation 必须包含 outcome 与 ended_at")
        return self


class RunCheckpoint(_FrozenModel):
    """Logical run 当前可恢复位置。"""

    checkpoint_version: Literal[4] = 4
    run_id: _RequiredText
    sequence: int = Field(ge=1)
    activation_id: _RequiredText
    engine_cursor: _JsonObject
    session_revision: int = Field(ge=0)
    model_steps_reserved: int = Field(ge=0)
    model_steps_committed: int = Field(ge=0)
    resumability: CheckpointResumability = CheckpointResumability.SAFE

    @model_validator(mode="after")
    def _validate_counters(self) -> RunCheckpoint:
        if self.model_steps_committed > self.model_steps_reserved:
            raise ValueError("checkpoint committed steps 不能超过 reserved steps")
        if self.model_steps_reserved - self.model_steps_committed > 1:
            raise ValueError("checkpoint 不能包含多个未提交 model-step reservation")
        return self


class RunToolCallRecord(_FrozenModel):
    """工具调用从 prepared 到 durable result 的状态记录。"""

    run_id: _RequiredText
    step_index: int = Field(ge=0)
    ordinal: int = Field(ge=1)
    tool_call_id: _RequiredText
    tool_name: _RequiredText
    arguments: _JsonObject
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    interaction_id: _RequiredText | None = None
    phase: ToolCallPhase
    claim_activation_id: _RequiredText | None = None
    result: ToolResult | None = None
    version: int = Field(ge=1)
    created_at: _AwareUTC
    updated_at: _AwareUTC
    claimed_at: _OptionalAwareUTC = None
    committed_at: _OptionalAwareUTC = None

    @model_validator(mode="after")
    def _validate_phase(self) -> RunToolCallRecord:
        if (self.claim_activation_id is None) != (self.claimed_at is None):
            raise ValueError("tool call claim identity 与时间必须同时存在")
        if self.phase is ToolCallPhase.PREPARED:
            if any(
                value is not None
                for value in (
                    self.claim_activation_id, self.result, self.claimed_at, self.committed_at,
                )
            ):
                raise ValueError("prepared tool call 包含了后续阶段事实")
        elif self.phase is ToolCallPhase.CLAIMED:
            if (
                self.claim_activation_id is None
                or self.claimed_at is None
                or self.result is not None
            ):
                raise ValueError("claimed tool call 的 phase facts 不一致")
        elif self.phase is ToolCallPhase.COMMITTED:
            if self.result is None or self.committed_at is None:
                raise ValueError("committed tool call 必须包含 result 与 committed_at")
        elif self.claim_activation_id is None or self.claimed_at is None:
            raise ValueError("outcome_unknown tool call 必须来自 durable claim")
        return self


class RunEvent(_FrozenModel):
    """与 aggregate mutation 同事务追加的 durable 事件。"""

    run_id: _RequiredText
    session_id: _RequiredText
    sequence: int = Field(ge=1)
    kind: RunEventKind
    occurred_at: _AwareUTC
    activation_id: _RequiredText | None = None
    step_index: int | None = Field(default=None, ge=0)
    correlation_id: _RequiredText | None = None
    payload: _JsonObject = Field(default_factory=dict)


def snapshot_run(record: RunRecord) -> RunSnapshot:
    """从权威 record 生成不可变 public snapshot。"""
    return RunSnapshot.model_construct(
        limits=record.options.limits,
        **{key: getattr(record, key) for key in RunSnapshot.model_fields if key != "limits"},
    )


def project_result(record: RunRecord, interaction: HumanInteraction | None = None) -> RunResult:
    """从 waiting/terminal record 投影 durable result。

    Raises:
        IrisRunStateError: 当 record 仍 active 或 interaction 与状态不一致时。
    """
    if record.phase is RunPhase.ACTIVE:
        raise IrisRunStateError("active run 不产生 RunResult", run_id=record.run_id)
    return RunResult.model_construct(run=snapshot_run(record),
                                     assistant_message=record.assistant_message,
                                     pending_interaction=interaction, error=record.error)


__all__ = ["ActivationKind", "ActivationOutcome", "ActivationRecord", "ActivationStatus",
           "AgentRunOptions", "AgentRunRequest", "CheckpointResumability", "MemoryOverviewSource",
           "RecoveryDisposition", "RunCheckpoint", "RunControlSnapshot", "RunErrorInfo",
           "RunErrorSource", "RunEvent", "RunEventKind", "RunLimits", "RunPhase", "RunRecord",
           "RunResult", "RunSnapshot", "RunStopReason", "RunToolCallRecord", "RunUsage",
           "RuntimeExecutionOptions", "SessionSnapshot", "SessionToolDiscovery", "SessionReadState",
           "SessionCompaction", "SessionContextWindow", "SessionToolResultProjection", "TokenUsage",
           "ToolCallPhase", "ToolErrorPolicy", "project_result", "snapshot_run",
           "validate_json_safe"]
