"""HITL 领域的 JSON-safe 数据契约。"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

import pydantic as p


class InteractionKind(StrEnum):
    """人工交互的请求类别。"""
    PERMISSION = "permission"
    QUESTION = "question"

class InteractionStatus(StrEnum):
    """人工响应的生命周期状态。"""
    PENDING = "pending"
    RESOLVED = "resolved"
    CLOSED = "closed"

class SubagentExpiryOwner(StrEnum):
    """Sub Agent proxy 最早到期期限的归属。"""
    PARENT_RUN_DEADLINE = "parent_run_deadline"
    PARENT_INTERACTION_TIMEOUT = "parent_interaction_timeout"
    CHILD_INTERACTION_EXPIRY = "child_interaction_expiry"
    CHILD_EFFECTIVE_DEADLINE = "child_effective_deadline"
    OUTER_TOOL_TIMEOUT = "outer_tool_timeout"

def _required(value: str, info: p.ValidationInfo) -> str:
    if not (text := value.strip()):
        raise ValueError(f"{info.field_name} 不能为空")
    return text

_RequiredText = Annotated[str, p.AfterValidator(_required)]
_AwareUTC = Annotated[p.AwareDatetime, p.AfterValidator(lambda value: value.astimezone(UTC))]
_Fingerprint = Annotated[str, p.Field(pattern=r"^[0-9a-f]{64}$")]

def make_call_fingerprint(
    *, session_id: str, run_id: str, tool_call_id: str, tool_name: str, arguments: dict[str, Any],
    workspace_root: str,
) -> str:
    """为精确的一次工具调用生成稳定 SHA-256 指纹。"""
    payload = {
        "arguments": arguments, "run_id": run_id, "session_id": session_id,
        "tool_call_id": tool_call_id, "tool_name": tool_name, "workspace_root": workspace_root,
    }
    canonical_json = json.dumps(
        payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

class _Model(p.BaseModel):
    """拒绝交互协议未声明的字段。"""
    model_config = p.ConfigDict(extra="forbid")

class _FrozenModel(_Model):
    """已确认的调用和生命周期事实。"""
    model_config = p.ConfigDict(frozen=True)

class ToolCallSnapshot(_Model):
    """触发人工 gate 的精确工具调用身份。"""
    tool_call_id: _RequiredText
    tool_name: _RequiredText
    arguments: dict[str, Any]
    workspace_root: _RequiredText
    fingerprint: _Fingerprint

    @p.field_validator("arguments")
    @classmethod
    def _validate_arguments(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("arguments 必须是 JSON-safe 数据") from exc
        return value

class PermissionPrompt(_Model):
    """向人展示的一次工具权限确认。"""
    kind: Literal[InteractionKind.PERMISSION] = InteractionKind.PERMISSION
    reason: _RequiredText

class QuestionPrompt(_Model):
    """向人展示的一次信息问题。"""
    kind: Literal[InteractionKind.QUESTION] = InteractionKind.QUESTION
    question: _RequiredText
    options: list[_RequiredText] = p.Field(default_factory=list)

    @p.field_validator("options")
    @classmethod
    def _validate_options(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("options 不能包含重复项")
        return value

class PermissionInteractionResponse(_Model):
    """人工对权限请求的单次决定。"""
    kind: Literal[InteractionKind.PERMISSION] = InteractionKind.PERMISSION
    decision: Literal["approve", "reject"]

class QuestionInteractionResponse(_Model):
    """人工对问题请求的自由文本回答。"""
    kind: Literal[InteractionKind.QUESTION] = InteractionKind.QUESTION
    answer: _RequiredText

HumanInteractionPrompt = Annotated[PermissionPrompt | QuestionPrompt, p.Field(discriminator="kind")]
HumanInteractionResponse = Annotated[
    PermissionInteractionResponse | QuestionInteractionResponse, p.Field(discriminator="kind"),
]

class ApprovedToolCall(_FrozenModel):
    """人工批准后返回给 lifecycle owner 的纯工具调用投影。"""
    interaction_id: _RequiredText
    tool_call_id: _RequiredText
    tool_name: _RequiredText
    fingerprint: _Fingerprint

class SubagentProxyOrigin(_FrozenModel):
    """Parent proxy 所对应的 exact child interaction 与期限归属。"""
    child_run_id: _RequiredText
    child_interaction_id: _RequiredText
    agent_selector: _RequiredText
    expiry_owner: SubagentExpiryOwner | None = None

class HumanInteractionRequest(_Model):
    """所有人工 gate 共用的工具调用与提示信封。"""
    tool_call: ToolCallSnapshot
    prompt: HumanInteractionPrompt
    subagent_origin: SubagentProxyOrigin | None = None

class HumanInteraction(_FrozenModel):
    """持久化的一次人工 gate 与 response/close 状态。"""
    interaction_id: _RequiredText = p.Field(default_factory=lambda: f"int_{uuid.uuid4().hex}")
    session_id: _RequiredText
    run_id: _RequiredText
    step_index: int = p.Field(ge=0)
    tool_call_id: _RequiredText
    status: InteractionStatus = InteractionStatus.PENDING
    request: HumanInteractionRequest
    response: HumanInteractionResponse | None = None
    version: int = p.Field(default=1, ge=1)
    created_at: _AwareUTC = p.Field(default_factory=lambda: datetime.now(UTC))
    expires_at: _AwareUTC | None = None
    resolved_at: _AwareUTC | None = None
    closed_at: _AwareUTC | None = None
    close_reason: _RequiredText | None = None

    @p.model_validator(mode="after")
    def _validate_lifecycle(self) -> HumanInteraction:
        if self.tool_call_id != self.request.tool_call.tool_call_id:
            raise ValueError("interaction tool_call_id 必须匹配 request subject")
        if self.response is not None and self.response.kind != self.request.prompt.kind:
            raise ValueError("interaction prompt kind 必须匹配 response kind")
        if self.status is InteractionStatus.PENDING and self.response is not None:
            raise ValueError("pending interaction 不能包含 response")
        if self.status is InteractionStatus.RESOLVED and self.response is None:
            raise ValueError("resolved interaction 必须包含 response")
        if self.status is InteractionStatus.CLOSED:
            if self.closed_at is None or self.close_reason is None:
                raise ValueError("closed interaction 必须包含 closed_at 与 close_reason")
        elif self.closed_at is not None or self.close_reason is not None:
            raise ValueError("非 closed interaction 不能包含关闭事实")
        return self
