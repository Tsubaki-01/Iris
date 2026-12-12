"""Goal 的同步领域入口，使用注入的同一生命周期存储。"""
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import cast
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from ..exceptions import IrisGoalConflictError, IrisGoalStateError
from ..lifecycle.models import AgentRunOptions, RunPhase, snapshot_run
from . import models
from . import store as cmd
from .models import GoalCreateInput, GoalEditInput, GoalReason, GoalRef, GoalSnapshot

_SESSION_ID_INPUT = TypeAdapter(models.GoalText)
_CREATE_INPUT = TypeAdapter(tuple[models.GoalText, models.GoalRoundLimit, AgentRunOptions])
_EDIT_INPUT = TypeAdapter(
    tuple[models.GoalText | None, models.GoalRoundLimit | None, AgentRunOptions | None]
)

def _empty_process_state(session_id: str) -> models.GoalProcessState:
    return models.GoalProcessState()

class GoalService:
    """解析宿主创建/编辑输入并委托 store，不启动、恢复或取消 Run。"""
    def __init__(self, store: cmd.GoalStore, *, config: models.GoalConfig | None = None,
                 process_state_reader: Callable[[str], models.GoalProcessState] | None = None,
                 run_options_validator: Callable[[AgentRunOptions], None] | None = None) -> None:
        self.store = store
        self.config = models.GoalConfig() if config is None else config
        self.process_state_reader = process_state_reader or _empty_process_state
        self.run_options_validator = run_options_validator
    def get_current(self, session_id: str) -> GoalSnapshot | None:
        """读取当前目标，保持只读。"""
        return self.store.get_current_goal(session_id)
    def get(self, goal_id: str) -> GoalSnapshot:
        """按 ID 读取目标，包括已取消当前选择的历史目标。"""
        return self.store.get_goal(goal_id)

    def get_view(self, session_id: str) -> models.GoalView:
        """组合当前目标、占用 Run、人工交互和待结算事实，保持只读。"""
        goal = self.store.get_current_goal(session_id)
        process = self.process_state_reader(session_id)
        run_id = self.store.load_session_lane(session_id)
        run = None if run_id is None else self.store.load_run(run_id)
        run_binding = self.store.get_goal_run(run.run_id) if run else None
        pending = run.pending_interaction_id if run else None
        armed = goal is not None and goal.status is models.GoalStatus.ACTIVE
        return models.GoalView(
            goal=goal, armed=armed and process.armed_goal_id == goal.goal_id,
            run=snapshot_run(run) if run else None,
            run_goal_id=run_binding.goal_id if run_binding else None,
            interaction=self.store.load_interaction(pending) if pending else None,
            settlement_pending=any(self._unsettled(session_id)), driver_error=process.error,
        )
    def _unsettled(self, session_id: str) -> Iterator[str]:
        for binding in self.store.list_unsettled_goal_runs(session_id):
            run = self.store.load_run(binding.run_id)
            if run and run.phase is RunPhase.TERMINAL:
                yield binding.run_id

    def report(self, run_id: str, report: models.GoalReport) -> models.GoalReport:
        """核对当前绑定与版本后原样返回申报，不修改目标或绑定。"""
        binding = self.store.get_goal_run(run_id)
        if binding is None:
            raise IrisGoalStateError("本轮未绑定 Goal，不能申报目标结果", run_id=run_id)
        if binding.goal_id != report.goal_id:
            raise IrisGoalConflictError("本轮绑定的目标与申报不一致", run_id=run_id)
        bound_goal = self.store.get_goal(binding.goal_id)
        current = self.store.get_current_goal(bound_goal.session_id)
        if current is None:
            raise IrisGoalConflictError("本轮目标已清除，不能申报", goal_id=report.goal_id)
        cmd.require_current_goal(current, report, is_current=True)
        return report
    def settle_run(self, run_id: str, *, now: datetime) -> models.GoalSettlement:
        """委托存储基于同一事务内的运行事实结算一次绑定。"""
        return self.store.settle_goal_run(run_id, now=now)
    def reconcile(self, session_id: str) -> tuple[models.GoalSettlement, ...]:
        """显式补结算本 session 已终态的绑定，不接管在途 Run。"""
        return tuple(self.settle_run(r, now=datetime.now(UTC)) for r in self._unsettled(session_id))
    def create(self, session_id: str, objective: str, *, max_rounds: int | None = None,
               run_options: AgentRunOptions | None = None) -> GoalSnapshot:
        """创建目标并按需建立空 session，不占执行 lane。"""
        try:
            session_id = _SESSION_ID_INPUT.validate_python(session_id)
        except ValidationError as exc:
            raise IrisGoalStateError("目标 session ID 无效", error=str(exc)) from exc
        data = self.parse_create(objective, max_rounds=max_rounds, run_options=run_options)
        return self.create_validated(session_id, data)

    def parse_create(self, objective: str, *, max_rounds: int | None = None,
                     run_options: AgentRunOptions | None = None) -> GoalCreateInput:
        """一次解析创建字段，供同步服务和异步会话 SDK 共用。"""
        try:
            objective, rounds, options = _CREATE_INPUT.validate_python((
                objective, self.config.max_rounds if max_rounds is None else max_rounds,
                AgentRunOptions() if run_options is None else run_options,
            ))
        except ValidationError as exc:
            raise IrisGoalStateError("目标创建参数无效", error=str(exc)) from exc
        if self.run_options_validator is not None:
            self.run_options_validator(options)
        return GoalCreateInput(objective=objective, max_rounds=rounds, run_options=options)
    def create_validated(self, session_id: str, input_data: GoalCreateInput) -> GoalSnapshot:
        """保存已解析的输入；宿主在 admission lock 内调用，不重新解析。"""
        return self.store.create_goal(cmd.CreateGoal(
            goal_id=f"goal_{uuid4().hex}", session_id=session_id,
            objective=input_data.objective, max_rounds=input_data.max_rounds,
            run_options=input_data.run_options, now=datetime.now(UTC),
        ))
    def edit(self, expected: GoalRef, *,
             objective: str | None = None, max_rounds: int | None = None,
             run_options: AgentRunOptions | None = None) -> GoalSnapshot:
        """修改显式提供的目标字段并暂停；不重置已用轮数。"""
        data = self.parse_edit(objective=objective, max_rounds=max_rounds, run_options=run_options)
        return self.edit_validated(expected, data)

    def parse_edit(self, *, objective: str | None = None, max_rounds: int | None = None,
                   run_options: AgentRunOptions | None = None) -> GoalEditInput:
        """一次解析非空编辑，内部字段与模型配置约束不在写入路径重验。"""
        if objective is None and max_rounds is None and run_options is None:
            raise IrisGoalStateError("编辑目标至少提供一个修改字段")
        try:
            objective, max_rounds, run_options = _EDIT_INPUT.validate_python(
                (objective, max_rounds, run_options)
            )
        except ValidationError as exc:
            raise IrisGoalStateError("目标编辑参数无效", error=str(exc)) from exc
        if run_options is not None and self.run_options_validator is not None:
            self.run_options_validator(run_options)
        return GoalEditInput(objective=objective, max_rounds=max_rounds, run_options=run_options)
    def edit_validated(self, expected: GoalRef, input_data: GoalEditInput) -> GoalSnapshot:
        """在锁内取得当前引用后应用可信编辑，仅由 store 检查状态和 CAS。"""
        return self._update(cmd.EditGoal(
            expected=expected, objective=input_data.objective, max_rounds=input_data.max_rounds,
            run_options=input_data.run_options, now=datetime.now(UTC),
        ))
    def _update(self, command: cmd.GoalMutation) -> GoalSnapshot:
        return cast(GoalSnapshot, self.store.update_goal(command))
    def pause(self, expected: GoalRef, *, reason: GoalReason) -> GoalSnapshot:
        """暂停目标状态；正在执行的 Run 由宿主独立处理。"""
        return self._update(cmd.PauseGoal(expected=expected, reason=reason, now=datetime.now(UTC)))
    def resume(self, expected: GoalRef) -> GoalSnapshot:
        """恢复持久状态；已有在途 Run 是否可恢复由 store 判断。"""
        return self._update(cmd.ResumeGoal(expected=expected, now=datetime.now(UTC)))
    def complete(self, expected: GoalRef, *, reason: GoalReason) -> GoalSnapshot:
        """宿主显式完成目标，不自动结束正在执行的 Run。"""
        update = cmd.CompleteGoal(expected=expected, reason=reason, now=datetime.now(UTC))
        return self._update(update)
    def clear(self, session_id: str, *, expected: GoalRef | None) -> GoalSnapshot | None:
        """取消当前选择，保留目标和 Run 绑定供历史查询。"""
        command = cmd.ClearGoal(session_id=session_id, expected=expected, now=datetime.now(UTC))
        return self.store.update_goal(command)
