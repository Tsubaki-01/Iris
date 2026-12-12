"""实时订阅、持久同步与命令回执的传输模型。"""

from typing import Annotated, Literal, Self

import pydantic as p

from .. import lifecycle as lc
from ..harness.session_manager import ResumeReceipt, SubmissionMode, SubmitReceipt
from ..hitl import HumanInteractionResponse
from ..lifecycle.history import RunLineage

type LiveScope = Literal["run", "session", "session_tree", "resource"]
type ReplayGapReason = Literal["epoch_changed", "cursor_expired", "unknown_cursor", "slow_consumer"]
type SubscriptionTerminalReason = Literal["slow_consumer", "broker_closed"]
type GatewayCommandKind = Literal["subscribe", "submit", "resume", "cancel", "sync", "snapshot"]

_Text = Annotated[str, p.StringConstraints(strip_whitespace=True, min_length=1)]
_Code = Annotated[str, p.StringConstraints(strip_whitespace=True, pattern=r"^[A-Z][A-Z0-9_]*$")]

class _Wire(p.BaseModel):
    """不可变的公开消息，仅接受协议声明的字段。"""
    model_config = p.ConfigDict(frozen=True, extra="forbid", use_enum_values=False)

class LiveCursor(_Wire):
    """同一范围和代号内的实时回放位置。"""
    stream_epoch: _Text
    scope: LiveScope
    scope_id: _Text
    after_live_sequence: int = p.Field(ge=0, strict=True)

class DurableRunCursor(_Wire):
    """指定运行的持久事件读取位置。"""
    run_id: _Text
    after_sequence: int = p.Field(ge=0, strict=True)

def _unique(cursors: tuple[DurableRunCursor, ...]) -> tuple[DurableRunCursor, ...]:
    if len({cursor.run_id for cursor in cursors}) != len(cursors):
        raise ValueError("durable cursors 包含 duplicate run_id")
    return cursors

_Cursors = Annotated[tuple[DurableRunCursor, ...], p.AfterValidator(_unique)]

class LiveEnvelope(_Wire):
    """已分配序号、可远端交付的事件。"""
    stream_epoch: _Text
    scope: LiveScope
    scope_id: _Text
    live_sequence: int = p.Field(ge=1, strict=True)
    kind: _Text
    run_id: _Text | None = None
    session_id: _Text | None = None
    activation_id: _Text | None = None
    durable_sequence: int | None = p.Field(default=None, ge=1, strict=True)
    payload: dict[str, p.JsonValue] = p.Field(default_factory=dict)
    lineage: RunLineage | None = None

    @p.field_validator("payload")
    @classmethod
    def _validate_payload(cls, value: dict[str, p.JsonValue]) -> dict[str, p.JsonValue]:
        lc.validate_json_safe(value, field_name="payload")
        return value

class ReplayGap(_Wire):
    """回放或实时投递出现缺口，需从持久记录同步。"""
    kind: Literal["replay.gap"] = "replay.gap"
    reason: ReplayGapReason
    requested_cursor: LiveCursor | None = None
    current_epoch: _Text

class SubscriptionTerminal(_Wire):
    """结束单个订阅的控制消息。"""
    kind: Literal["subscription.terminal"] = "subscription.terminal"
    reason: SubscriptionTerminalReason
    message: _Text

type LiveStreamItem = LiveEnvelope | ReplayGap | SubscriptionTerminal

def _check_scope(c: LiveCursor | None, scope: LiveScope, scope_id: str, owner: str) -> None:
    if c is not None and (c.scope, c.scope_id) != (scope, scope_id):
        raise ValueError(f"cursor 必须与 {owner} scope 和 scope_id 一致")

class LiveSubscriptionRequest(_Wire):
    """携带可选回放位置的订阅范围。"""
    scope: LiveScope
    scope_id: _Text
    cursor: LiveCursor | None = None

    @p.model_validator(mode="after")
    def _validate_cursor_scope(self) -> Self:
        _check_scope(self.cursor, self.scope, self.scope_id, "subscription")
        return self

class SubscribeCommand(_Wire):
    """订阅实时事件，可附带持久同步游标。"""
    kind: Literal["subscribe"] = "subscribe"
    request_id: _Text
    scope: LiveScope
    scope_id: _Text
    cursor: LiveCursor | None = None
    durable_cursors: _Cursors = ()

    @p.model_validator(mode="after")
    def _validate_cursor_scope(self) -> Self:
        _check_scope(self.cursor, self.scope, self.scope_id, "subscribe")
        return self

class SubmitCommand(_Wire):
    """向 bound session manager 提交普通输入。"""
    kind: Literal["submit"] = "submit"
    request_id: _Text
    input: _Text
    mode: SubmissionMode | None = None
    options: lc.AgentRunOptions | None = None

class ResumeCommand(_Wire):
    """提交 typed HITL response。"""
    kind: Literal["resume"] = "resume"
    request_id: _Text
    interaction_id: _Text
    response: HumanInteractionResponse

class CancelCommand(_Wire):
    """请求中断 bound session 的当前 run。"""
    kind: Literal["cancel"] = "cancel"
    request_id: _Text
    reason: _Text | None = None

class SyncCommand(_Wire):
    """按 caller 已知 run cursors 请求有限事件页。"""
    kind: Literal["sync"] = "sync"
    request_id: _Text
    cursors: _Cursors = ()

class SnapshotCommand(_Wire):
    """显式读取 caller 已知 run 的完整状态。"""
    kind: Literal["snapshot"] = "snapshot"
    request_id: _Text
    run_ids: tuple[_Text, ...] = ()

GatewayCommand = Annotated[
    SubmitCommand | ResumeCommand | CancelCommand | SyncCommand | SnapshotCommand,
    p.Field(discriminator="kind"),
]

class DurableRunPage(_Wire):
    """一个 caller 已知 run 的有限事件页，不附带状态快照。"""
    run_id: _Text
    events: tuple[lc.RunEvent, ...] = ()
    next_cursor: DurableRunCursor | None = None

class DurableSync(_Wire):
    """Bound session 的 ordered durable run pages。"""
    session_id: _Text
    runs: tuple[DurableRunPage, ...] = ()

class DurableSyncItem(_Wire):
    """Subscription initial path 的 out-of-band durable 事件页。"""
    kind: Literal["sync.page"] = "sync.page"
    sync: DurableSync

type GatewayStreamItem = LiveStreamItem | DurableSyncItem

class DurableRunSnapshot(_Wire):
    """一个 run 按需读取的状态、结果与完整工具记录。"""
    run: lc.RunSnapshot
    result: lc.RunResult | None = None
    tool_calls: tuple[lc.RunToolCallRecord, ...] = ()

class DurableSnapshot(_Wire):
    """Bound session 中 caller 指定 run 的有序状态快照。"""
    session_id: _Text
    runs: tuple[DurableRunSnapshot, ...] = ()

class SubmitAccepted(_Wire):
    """Submit command admission receipt。"""
    event: Literal["command.submit.accepted"] = "command.submit.accepted"
    request_id: _Text
    receipt: SubmitReceipt

class ResumeAccepted(_Wire):
    """Resume command admission receipt；运行结果由 durable observation 获取。"""
    event: Literal["command.resume.accepted"] = "command.resume.accepted"
    request_id: _Text
    receipt: ResumeReceipt

class CancelAccepted(_Wire):
    """Cancel 回执；仅暂停 Goal 意图、没有当前 Run 时 run 为 None。"""
    event: Literal["command.cancel.accepted"] = "command.cancel.accepted"
    request_id: _Text
    run: lc.RunSnapshot | None

class SyncAccepted(_Wire):
    """Sync command receipt。"""
    event: Literal["command.sync.accepted"] = "command.sync.accepted"
    request_id: _Text
    sync: DurableSync

class SnapshotAccepted(_Wire):
    """Snapshot command 的按需状态快照回执。"""
    event: Literal["command.snapshot.accepted"] = "command.snapshot.accepted"
    request_id: _Text
    snapshot: DurableSnapshot

class SubscribeAccepted(_Wire):
    """Subscribe command receipt。"""
    event: Literal["command.subscribe.accepted"] = "command.subscribe.accepted"
    request_id: _Text
    stream_epoch: _Text
    scope: LiveScope
    scope_id: _Text

class CommandRejected(_Wire):
    """不暴露 traceback/context 的安全 command rejection。"""
    event: Literal["command.rejected"] = "command.rejected"
    request_id: _Text | None = None
    command_kind: GatewayCommandKind | None = None
    code: _Code
    message: _Text

CommandReceipt = Annotated[
    SubmitAccepted | ResumeAccepted | CancelAccepted | SyncAccepted | SnapshotAccepted
    | SubscribeAccepted | CommandRejected, p.Field(discriminator="event"),
]

__all__ = [
    "CancelAccepted", "CancelCommand", "CommandReceipt", "CommandRejected", "DurableRunCursor",
    "DurableRunPage", "DurableRunSnapshot", "DurableSnapshot", "DurableSync", "DurableSyncItem",
    "GatewayCommand", "GatewayCommandKind", "GatewayStreamItem", "LiveCursor", "LiveEnvelope",
    "LiveScope", "LiveStreamItem", "LiveSubscriptionRequest", "ReplayGap", "ReplayGapReason",
    "ResumeAccepted", "ResumeCommand", "SnapshotAccepted", "SnapshotCommand", "SubmitAccepted",
    "SubmitCommand", "SubscribeAccepted", "SubscribeCommand", "SubscriptionTerminal",
    "SubscriptionTerminalReason", "SyncAccepted", "SyncCommand",
]
