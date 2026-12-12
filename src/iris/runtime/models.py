"""Runtime 专属数据模型。"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from ..command.models import CommandStopReceipt
from ..exceptions import IrisCommandCleanupError
from ..hitl import ApprovedToolCall, HumanInteraction
from ..lifecycle.models import RunErrorInfo, RuntimeExecutionOptions, TokenUsage
from ..message import DataBlock, Msg, Role, ToolUseBlock
from ..tools import ToolResult


class _FrozenRuntimeModel(BaseModel):
    """不可变运行事实。"""
    model_config = ConfigDict(extra="forbid", frozen=True)

class RuntimeActivationOutcome(StrEnum):
    """一次 activation inner engine 的结束事实。"""
    COMPLETED = "completed"
    SUSPENDED = "suspended"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    FAILED = "failed"
    OUTCOME_UNKNOWN = "outcome_unknown"

_RequiredText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

class RuntimeCursor(_FrozenRuntimeModel):
    """可持久化的 inner engine 精确位置。"""
    position: Literal["before_input", "before_model", "tool_batch", "outcome_ready"]
    step_index: int = Field(ge=0)
    visible_tool_names: tuple[str, ...]
    todo_reminder_step: int | None
    next_tool_index: int = Field(default=0, ge=0)
    tool_calls: tuple[ToolUseBlock, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()
    assistant_message: Msg | None = None
    read_state: dict[str, Any] | None = None
    @model_validator(mode="after")
    def _validate_position(self) -> RuntimeCursor:
        if self.position != "tool_batch" and self.visible_tool_names:
            raise ValueError("只有 tool_batch cursor 可以保留 visible_tool_names")
        call_ids = [call.id for call in self.tool_calls]
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("同一 model step 的 tool call ID 不能重复")
        if self.next_tool_index > len(self.tool_calls):
            raise ValueError("next_tool_index 不能超过 tool batch 长度")
        if len(self.tool_results) != self.next_tool_index:
            raise ValueError("tool_results 必须精确覆盖已提交调用前缀")
        for i, result in enumerate(self.tool_results):
            call = self.tool_calls[i]
            if result.tool_use_id != call.id or result.tool_name != call.name:
                raise ValueError("tool result identity 与已提交调用前缀不匹配")

        if self.position in {"before_input", "before_model"}:
            if self.tool_calls or self.assistant_message is not None:
                raise ValueError("输入或模型准备阶段不能包含 model/tool 结果")
            if self.position == "before_input" and self.step_index != 0:
                raise ValueError("before_input cursor 必须处于 step 0")
        elif self.assistant_message is None:
            raise ValueError(f"{self.position} cursor 必须包含 assistant message")
        elif self.position == "tool_batch" and self.next_tool_index == len(self.tool_calls):
            raise ValueError("tool_batch cursor 必须保留至少一个未提交调用")
        elif self.position == "outcome_ready" and self.next_tool_index != len(self.tool_calls):
            raise ValueError("outcome_ready cursor 不能包含未提交工具调用")
        return self

class RuntimeApprovedToolCall(ApprovedToolCall):
    """生命周期层交给引擎的单次权限批准。"""

class RuntimeActivationInput(_FrozenRuntimeModel):
    """一次 start、resume 或 recover activation 的 engine 输入。"""
    run_id: _RequiredText
    activation_id: _RequiredText
    session_id: _RequiredText
    kind: Literal["start", "resume", "recover"]
    run_input: str | list[DataBlock]
    initial_session_message_count: int = Field(ge=0)
    cursor: RuntimeCursor
    options: RuntimeExecutionOptions
    interaction_projection: ToolResult | RuntimeApprovedToolCall | None = None
    @model_validator(mode="after")
    def _validate_activation_shape(self) -> RuntimeActivationInput:
        if self.kind == "start" and self.cursor.position != "before_input":
            raise ValueError("start activation 必须从 before_input 开始")
        if self.interaction_projection is not None and self.cursor.position != "tool_batch":
            raise ValueError("interaction projection 必须绑定 tool_batch cursor")
        return self

class RuntimeActivationResult(_FrozenRuntimeModel):
    """Inner engine 返回给 lifecycle owner 的 activation 事实。"""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    outcome: RuntimeActivationOutcome
    cursor: RuntimeCursor
    assistant_message: Msg | None = None
    suspension: HumanInteraction | None = None
    error: RunErrorInfo | None = None
    model_failure_usage: TokenUsage | None = None
    stop_receipt: CommandStopReceipt | None = Field(default=None, exclude=True)
    stop_call_id: str | None = Field(default=None, exclude=True)
    cleanup_error: IrisCommandCleanupError | None = Field(default=None, exclude=True)
    @model_validator(mode="after")
    def _validate_outcome(self) -> RuntimeActivationResult:
        is_suspended = self.outcome is RuntimeActivationOutcome.SUSPENDED
        if is_suspended != (self.suspension is not None):
            raise ValueError("suspended outcome 必须且只能包含 suspension")
        failures = {RuntimeActivationOutcome.FAILED, RuntimeActivationOutcome.OUTCOME_UNKNOWN}
        if self.outcome in failures and self.error is None:
            raise ValueError("failed/outcome_unknown 必须包含结构化错误")
        if self.outcome is RuntimeActivationOutcome.COMPLETED and self.error is not None:
            raise ValueError("completed outcome 不能包含错误")
        return self

class SteeringInput(_FrozenRuntimeModel):
    """一条等待与既有 runtime commit 原子提交的 user message。"""
    submission_id: _RequiredText
    message: Msg
    @model_validator(mode="after")
    def _validate_message(self) -> SteeringInput:
        if self.message.role is not Role.USER:
            raise ValueError("steering input 必须包含 user message")
        return self

class RuntimeSteeringPort(Protocol):
    """在当前激活的提交边界提供至多一条临时输入。"""
    async def claim(self, run_id: str, activation_id: str) -> SteeringInput | None:
        """领取一条发往当前激活的输入。"""

    def acknowledge(self, submission_id: str) -> None:
        """确认对应 input 已随 durable commit 成功投递。"""

    def fail(self, submission_id: str, reason: str) -> None:
        """确认对应 input 未进入 durable history。"""
