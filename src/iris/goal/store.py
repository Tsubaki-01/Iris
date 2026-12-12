"""Goal 的可信 command 与共享 lifecycle 事务存储协议。"""
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, cast

from pydantic import ValidationError

from ..exceptions import IrisGoalConflictError, IrisGoalStateError
from ..lifecycle import models as lc
from ..lifecycle.history import is_ordinary_user
from ..lifecycle.store import CreateRun, LifecycleStore
from ..message.message import Msg
from . import models
from .models import GoalReason, GoalReport, GoalRunBinding, GoalSnapshot, GoalStatus


@dataclass(frozen=True, slots=True, kw_only=True)
class CreateGoal:
    """建立目标，ID 与时间由调用边界生成。"""
    goal_id: str
    session_id: str
    objective: str
    max_rounds: int
    run_options: lc.AgentRunOptions
    now: datetime
@dataclass(frozen=True, slots=True, kw_only=True)
class EditGoal:
    """修改明确提供的字段，保留已用轮数并暂停。"""
    expected: models.GoalRef
    now: datetime
    objective: str | None = None
    max_rounds: int | None = None
    run_options: lc.AgentRunOptions | None = None
@dataclass(frozen=True, slots=True, kw_only=True)
class PauseGoal:
    """暂停后续目标推进，不修改已存在 Run。"""
    expected: models.GoalRef
    reason: GoalReason
    now: datetime
@dataclass(frozen=True, slots=True, kw_only=True)
class ResumeGoal:
    """恢复目标状态；实际附着与启动由 harness 决定。"""
    expected: models.GoalRef
    now: datetime
@dataclass(frozen=True, slots=True, kw_only=True)
class CompleteGoal:
    """宿主明确完成目标，不修改已存在 Run。"""
    expected: models.GoalRef
    reason: GoalReason
    now: datetime
@dataclass(frozen=True, slots=True, kw_only=True)
class ClearGoal:
    """取消当前目标选择，保留所有记录；空引用只匹配 absent。"""
    session_id: str
    expected: models.GoalRef | None
    now: datetime

GoalMutation = EditGoal | PauseGoal | ResumeGoal | CompleteGoal
GoalUpdate = GoalMutation | ClearGoal
@dataclass(frozen=True, slots=True, kw_only=True)
class AdmitGoalRun:
    """将现有 CreateRun 与目标轮数、绑定放入同一事务。"""
    expected: models.GoalRef
    create_run: CreateRun

class GoalStore(LifecycleStore, Protocol):
    """同一个 backend 上的目标和生命周期权威存储。"""
    def get_current_goal(self, session_id: str) -> GoalSnapshot | None:
        """只读当前目标，无目标时返回 None。"""
    def get_goal(self, goal_id: str) -> GoalSnapshot:
        """按 ID 读取包括已清除的目标，不存在时抛领域异常。"""
    def get_goal_run(self, run_id: str) -> GoalRunBinding | None:
        """读取自动 Run 绑定；普通 Run 返回 None。"""
    def list_unsettled_goal_runs(self, session_id: str) -> tuple[GoalRunBinding, ...]:
        """读取本 session 所有未结算绑定，包括已 clear 的旧目标。"""
    def create_goal(self, command: CreateGoal) -> GoalSnapshot:
        """按需创建空 session 并原子建立目标。"""
    def update_goal(self, command: GoalUpdate) -> GoalSnapshot | None:
        """CAS 应用一次目标 mutation；clear absent 返回 None。"""
    def admit_goal_run(self, command: AdmitGoalRun) -> models.GoalAdmission:
        """原子创建普通 Run、绑定并消耗目标轮数。"""
    def settle_goal_run(self, run_id: str, *, now: datetime) -> models.GoalSettlement:
        """按同一快照中的终态运行证据，幂等结算目标与绑定。"""

_ROUND_LIMIT_REASON = GoalReason(code="round_limit", text="目标自动执行轮数已用尽")
_EDIT_REASON = GoalReason(code="edited", text="目标已修改，等待恢复")

def require_goal_creation(current: GoalSnapshot | None) -> None:
    """创建不能隐式覆盖未完成的当前目标。"""
    if current is not None and current.status is not GoalStatus.COMPLETED:
        raise IrisGoalStateError("当前目标尚未完成，请先 clear", goal_id=current.goal_id)

def require_current_goal(goal: GoalSnapshot, expected: models.GoalRef, *, is_current: bool) -> None:
    """由存储在操作边界一次检查 current、身份与 Goal revision。"""
    if not is_current or goal.goal_id != expected.goal_id or goal.revision != expected.revision:
        raise IrisGoalConflictError("目标身份、版本或当前选择已变化", goal_id=expected.goal_id)

def create_goal_snapshot(command: CreateGoal) -> GoalSnapshot:
    """将已解析创建输入投影为初始快照。"""
    return GoalSnapshot.model_construct(
        goal_id=command.goal_id, session_id=command.session_id, revision=0,
        objective=command.objective, status=GoalStatus.ACTIVE, reason=None,
        max_rounds=command.max_rounds, rounds_started=0, run_options=command.run_options,
        created_at=command.now, updated_at=command.now,
    )

def apply_goal_update(goal: GoalSnapshot, command: GoalUpdate, *,
                      has_resumable_run: bool = False) -> GoalSnapshot:
    """只验证当前状态与受影响字段，返回一次修订或原快照。"""
    changes: dict[str, Any] = {"revision": goal.revision + 1, "updated_at": command.now}
    if isinstance(command, ClearGoal):
        return goal.model_copy(update=changes)
    if isinstance(command, CompleteGoal):
        status, reason = GoalStatus.COMPLETED, command.reason
    elif goal.status is GoalStatus.COMPLETED:
        raise IrisGoalStateError("已完成目标不能继续修改或推进", goal_id=goal.goal_id)
    elif isinstance(command, EditGoal):
        if command.max_rounds is not None and command.max_rounds < goal.rounds_started:
            raise IrisGoalStateError("新额度不能小于已使用轮数", goal_id=goal.goal_id)
        for key in ("objective", "max_rounds", "run_options"):
            if (value := getattr(command, key)) is not None:
                changes[key] = value
        return goal.model_copy(update=dict(changes, status=GoalStatus.PAUSED, reason=_EDIT_REASON))
    elif isinstance(command, PauseGoal):
        status, reason = GoalStatus.PAUSED, command.reason
    elif not has_resumable_run and goal.rounds_started >= goal.max_rounds:
        status, reason = GoalStatus.PAUSED, _ROUND_LIMIT_REASON
    elif goal.status is GoalStatus.ACTIVE:
        return goal
    else:
        status, reason = GoalStatus.ACTIVE, None
    if goal.status is status and goal.reason == reason:
        return goal
    return goal.model_copy(update=dict(changes, status=status, reason=reason))

def admit_goal_snapshot(goal: GoalSnapshot,
                        command: AdmitGoalRun) -> tuple[GoalSnapshot, GoalRunBinding]:
    """构造一次准入的领域事实，lane/CAS/未结算检查由存储持锁完成。"""
    if goal.status is not GoalStatus.ACTIVE:
        raise IrisGoalStateError("只有 active 目标可以准入新轮", goal_id=goal.goal_id)
    if goal.rounds_started >= goal.max_rounds:
        raise IrisGoalStateError("目标自动执行轮数已用尽", goal_id=goal.goal_id)
    if command.create_run.request.session_id != goal.session_id:
        raise IrisGoalStateError("目标 Run 必须属于同一 session", goal_id=goal.goal_id)
    round_no = goal.rounds_started + 1
    updated = goal.model_copy(update={
        "rounds_started": round_no, "revision": goal.revision + 1,
        "updated_at": command.create_run.now,
    })
    binding = GoalRunBinding.model_construct(
        run_id=cast(str, command.create_run.request.run_id), goal_id=goal.goal_id,
        round_no=round_no, admission_revision=command.expected.revision, settled_at=None,
        applied_report_call_id=None,
    )
    return updated, binding

_GOAL_TOOLS = frozenset({"get_goal", "report_goal"})
@dataclass(frozen=True, slots=True, kw_only=True)
class GoalRunEvidence:
    """存储在同一个快照中取得的终态运行证据。"""
    result: lc.RunResult
    calls: tuple[lc.RunToolCallRecord, ...]
    messages: tuple[Msg, ...]
    events: tuple[lc.RunEvent, ...]

def _latest_report(evidence: GoalRunEvidence) -> tuple[lc.RunToolCallRecord, GoalReport] | None:
    """只解析成功提交报告的原始 payload，按模型步和 ordinal 取最后一份。"""
    for call in sorted(evidence.calls,
                       key=lambda item: (item.step_index, item.ordinal), reverse=True):
        if call.tool_name != "report_goal" or call.phase is not lc.ToolCallPhase.COMMITTED:
            continue
        result = call.result
        if result.is_error or "goal_report" not in result.data:
            continue
        try:
            report = GoalReport.model_validate(result.data["goal_report"])
        except ValidationError:
            continue
        return call, report
    return None

def _report_window_is_current(call: lc.RunToolCallRecord, evidence: GoalRunEvidence) -> bool:
    if any(c.step_index >= call.step_index and c.tool_name not in _GOAL_TOOLS
           for c in evidence.calls):
        return False
    messages = iter(evidence.messages)
    for message in messages:
        if any(use.id == call.tool_call_id for use in message.tool_calls):
            break
    else:
        return False
    if any(is_ordinary_user(message) for message in messages):
        return False
    for step in evidence.events:
        if step.kind is lc.RunEventKind.MODEL_STEP_COMMITTED and step.step_index == call.step_index:
            return not any(e.kind is lc.RunEventKind.INTERACTION_RESOLVED
                           and e.sequence > step.sequence for e in evidence.events)
    return False

def decide_settlement(binding: GoalRunBinding, current: GoalSnapshot | None,
                      evidence: GoalRunEvidence, *, now: datetime) -> models.GoalSettlement:
    """消费存储已确认的未结算终态证据，保留用户决定并生成候选结算。"""
    settled = binding.model_copy(update={"settled_at": now})
    if (current is None or current.goal_id != binding.goal_id
        or current.status is not GoalStatus.ACTIVE):
        return models.GoalSettlement(binding=settled, goal=current, goal_changed=False)
    status, reason = current.status, current.reason
    stop_reason = evidence.result.run.stop_reason
    if stop_reason is not lc.RunStopReason.COMPLETED:
        status = GoalStatus.PAUSED
        reason = GoalReason.model_construct(
            code=stop_reason.value, text=f"本轮执行以 {stop_reason.value} 结束，等待显式恢复",
        )
    else:
        latest = _latest_report(evidence)
        if latest is not None:
            call, report = latest
            current_report = (report.goal_id == current.goal_id
                              and report.revision == current.revision)
            if not current_report or (report.decision is not models.GoalDecision.CONTINUE
                                      and not _report_window_is_current(call, evidence)):
                reason = GoalReason.model_construct(
                    code="report_superseded", text="最新申报已过时，需要重新申报"
                )
            elif report.decision is not models.GoalDecision.CONTINUE:
                status = (GoalStatus.COMPLETED if report.decision is models.GoalDecision.COMPLETE
                          else GoalStatus.BLOCKED)
                reason = GoalReason.model_construct(code=report.decision.value, text=report.reason)
                settled = settled.model_copy(update={"applied_report_call_id": call.tool_call_id})
        if status is GoalStatus.ACTIVE and current.rounds_started >= current.max_rounds:
            status = GoalStatus.PAUSED
            reason = _ROUND_LIMIT_REASON
    changed = current.status is not status or current.reason != reason
    updated = current
    if changed:
        updated = current.model_copy(update={
            "status": status, "reason": reason, "revision": current.revision + 1, "updated_at": now,
        })
    return models.GoalSettlement(binding=settled, goal=updated, goal_changed=changed)
