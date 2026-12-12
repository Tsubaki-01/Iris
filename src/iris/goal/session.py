"""Goal 的会话 SDK 与宿主控制协议，不持有 runner 或异步调度对象。"""
from typing import Protocol

from pydantic import TypeAdapter, ValidationError

from ..exceptions import IrisGoalStateError
from ..lifecycle.models import AgentRunOptions
from . import models
from .models import GoalContinuationIntent, GoalControlResult
from .service import GoalService

_OPTIONAL_ID = TypeAdapter(models.GoalText | None)

def _user_reason(reason: str) -> models.GoalReason:
    try:
        return models.GoalReason(code="user", text=reason)
    except ValidationError as exc:
        raise IrisGoalStateError("目标控制原因不能为空", error=str(exc)) from exc

class GoalControlPort(Protocol):
    """绑定单个 session 的宿主入口；所有操作经同一个 admission owner。"""
    async def create(self, input_data: models.GoalCreateInput) -> GoalControlResult:
        """保存并允许调度已解析的目标。"""
    async def get(self) -> models.GoalView:
        """只读当前目标和会话执行状态。"""
    async def edit(self, input_data: models.GoalEditInput) -> GoalControlResult:
        """应用已解析编辑并暂停后续推进。"""
    async def pause(self, reason: models.GoalReason) -> GoalControlResult:
        """暂停后续推进，保留当前 Run。"""
    async def complete(self, reason: models.GoalReason) -> GoalControlResult:
        """宿主完成目标，保留当前 Run。"""
    async def resume(self, *, expected_activation_id: str | None = None) -> GoalControlResult:
        """先处理原执行的附着或恢复，再决定是否推进。"""
    async def clear(self) -> GoalControlResult:
        """撤销当前目标选择并停止后续推进。"""

class GoalSession:
    """会话 Goal SDK：解析原始字段后将类型化操作交给宿主。"""
    def __init__(self, service: GoalService, port: GoalControlPort) -> None:
        self._service = service
        self._port = port
    async def create(self, objective: str, *, max_rounds: int | None = None,
                     run_options: AgentRunOptions | None = None) -> GoalControlResult:
        """保存并显式允许目标推进，不等待模型完成。"""
        data = self._service.parse_create(objective, max_rounds=max_rounds, run_options=run_options)
        return await self._port.create(data)
    async def get(self) -> models.GoalView:
        """只读投影，不启动、恢复或补结算。"""
        return await self._port.get()
    async def edit(self, *, objective: str | None = None, max_rounds: int | None = None,
                   run_options: AgentRunOptions | None = None) -> GoalControlResult:
        """编辑至少一个目标字段，暂停后续推进。"""
        data = self._service.parse_edit(objective=objective, max_rounds=max_rounds,
                                        run_options=run_options)
        return await self._port.edit(data)
    async def pause(self, *, reason: str) -> GoalControlResult:
        """暂停目标；立即取消当前 Run 使用宿主 interrupt。"""
        return await self._port.pause(_user_reason(reason))
    async def complete(self, *, reason: str) -> GoalControlResult:
        """按用户原因完成目标，不取消已准入 Run。"""
        return await self._port.complete(_user_reason(reason))
    async def resume(self, *, expected_activation_id: str | None = None) -> GoalControlResult:
        """恢复当前目标，存量 ACTIVE 的接管须明确 activation fence。"""
        try:
            expected_activation_id = _OPTIONAL_ID.validate_python(expected_activation_id)
        except ValidationError as exc:
            raise IrisGoalStateError("恢复 activation ID 不能为空", error=str(exc)) from exc
        return await self._port.resume(expected_activation_id=expected_activation_id)
    async def clear(self) -> GoalControlResult:
        """取消当前选择，保留目标、绑定和历史记录。"""
        return await self._port.clear()

class GoalDriver:
    """记录当前进程的推进意图，宿主负责准入、执行与候选清理。"""
    def __init__(self) -> None:
        self._armed_goal_id: str | None = None
        self._intent: GoalContinuationIntent | None = None
    @property
    def armed_goal_id(self) -> str | None:
        """返回当前被显式允许推进的目标身份。"""
        return self._armed_goal_id
    @property
    def intent(self) -> GoalContinuationIntent | None:
        """返回尚未准入的唯一候选。"""
        return self._intent
    def arm(self, goal_id: str) -> None:
        """允许推进目标，持久状态和执行准入仍由各自 owner 决定。"""
        self._armed_goal_id = goal_id
    def disarm(self) -> GoalContinuationIntent | None:
        """停止推进并返回被撤销候选，供宿主释放其预留。"""
        self._armed_goal_id = None
        return self.invalidate()
    def can_continue(self, goal: models.GoalSnapshot | None) -> bool:
        """只判断目标策略；用户输入、lane、容量由 manager 统一判断。"""
        return (goal is not None and self._armed_goal_id == goal.goal_id
                and goal.status is models.GoalStatus.ACTIVE
                and goal.rounds_started < goal.max_rounds)
    def offer(self, source_run_id: str | None, goal_id: str, run_id: str) -> GoalContinuationIntent:
        """建立可撤销候选；相同终态重复到达时复用原候选身份。"""
        if self._intent is not None:
            if self._intent.source_run_id != source_run_id or self._intent.goal_id != goal_id:
                raise IrisGoalStateError("替换续跑候选前必须先清理原候选")
            return self._intent
        self._intent = GoalContinuationIntent(
            source_run_id=source_run_id, goal_id=goal_id, run_id=run_id,
        )
        return self._intent
    def consume(self) -> GoalContinuationIntent | None:
        """取出候选；准入后的清理责任交给持有其 run_id 的启动操作。"""
        return self.invalidate()
    def invalidate(self) -> GoalContinuationIntent | None:
        """移除并返回候选，让宿主使用同一身份执行幂等清理。"""
        previous, self._intent = self._intent, None
        return previous
