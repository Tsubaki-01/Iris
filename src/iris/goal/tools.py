"""主模型读取目标与提交结果申报的普通工具。"""
import json
from typing import Any, ClassVar, cast

from pydantic import BaseModel, ConfigDict, TypeAdapter

from .. import tools
from ..context import ContextBuildScope, ContextContribution, ContextSnapshot, ContextSource
from ..exceptions import IrisConfigError, IrisGoalError, IrisTemplateError
from ..message import TextBlock
from ..prompts import PromptSnapshot
from ..tools.base import _ModelTool
from .models import GoalReport, GoalSnapshot, GoalView
from .service import GoalService

_VIEW_ADAPTER = TypeAdapter(GoalView)
class _GetGoalInput(BaseModel):
    """目标读取不接受模型指定会话或目标身份。"""
    model_config = ConfigDict(extra="forbid")

class _GoalTool(_ModelTool[BaseModel]):
    """共享工具 schema 和一次输入解析，不接管执行或结算。"""
    _name: ClassVar[str]
    _description: ClassVar[str]
    def __init__(self, service: GoalService) -> None:
        self.service = service
        self.definition = tools.ToolDefinition(
            name=self._name, description=self._description,
            input_schema=tools.schema_from_pydantic_model(self.input_type),
            capabilities={tools.ToolCapability.READ}, group="goal", deferred=False,
            context_retention="keep",
        )

class GetGoalTool(_GoalTool):
    """读取所在 session 的当前目标与执行状态。"""
    _name = "get_goal"
    _description = "读取当前目标、版本、状态、轮数及是否等待人工输入；不创建或恢复目标。"
    input_type = _GetGoalInput
    async def arun(self, params: BaseModel | dict[str, Any],
                   context: tools.ToolExecutionContext) -> tools.ToolResult:
        """返回统一 GoalView，读取不会触发补结算或自动继续。"""
        payload = _VIEW_ADAPTER.dump_python(self.service.get_view(context.session_id), mode="json")
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return tools.ToolResult(tool_use_id=context.call_id, tool_name=self.name,
                                content=[TextBlock(text=text)], data=payload)

class ReportGoalTool(_GoalTool):
    """提交本轮的结构化目标申报，由 Run 正常结束后的结算决定状态。"""
    _name = "report_goal"
    _description = (
        "申报本轮目标结果：complete 已完成、blocked 无法继续、continue 目标未完成或撤回旧申报。"
        "使用最新 goal_id/revision 并说明证据；单独调用，不与工作工具同一步。"
        "后续有新工作或新输入时须重新申报。申报不结束或切换 Run，正常结束后才结算。"
    )
    input_type = GoalReport

    async def arun(self, params: BaseModel | dict[str, Any],
                   context: tools.ToolExecutionContext) -> tools.ToolResult:
        """使用真实执行 run_id 核对报告，输出交给原工具提交路径。"""
        try:
            report = self.service.report(cast(str, context.metadata.get("run_id", "")),
                                         cast(GoalReport, params))
        except IrisGoalError as exc:
            error = tools.ToolErrorInfo(code=exc.runtime_code, message=exc.message,
                                        details=exc.context)
            return tools.ToolResult(tool_use_id=context.call_id, tool_name=self.name,
                                    is_error=True, error=error)
        text = ("已记录本轮申报，正常结束后结算。申报不会结束或切换 Run；"
                "若本轮工作已结束，下一响应只用普通文本结束回复，由宿主决定是否启动下一轮。"
                "新工作或新输入后请重新申报。")
        return tools.ToolResult(tool_use_id=context.call_id, tool_name=self.name,
                                content=[TextBlock(text=text)],
                                data={"goal_report": report.model_dump(mode="json")})

def _render(prompts: PromptSnapshot, name: str, variables: dict[str, Any]) -> str:
    """在 Goal 边界一次归一化模板来源错误。"""
    try:
        return prompts.render(name, variables)
    except IrisTemplateError as exc:
        raise IrisGoalError("Goal 提示模板渲染失败", template=name, error=str(exc)) from exc

def render_continuation(goal: GoalSnapshot, *, prompt_snapshot: PromptSnapshot) -> str:
    """生成交给 Runner 的自动输入，具体来源标记由提交端完成。"""
    return _render(prompt_snapshot, "goal_continuation", {"goal": goal})

class GoalContextSource:
    """每模型步采集宿主一次，再追加 required Goal contribution。"""
    def __init__(self, service: GoalService, host_source: ContextSource | None = None,
                 *, prompt_snapshot: PromptSnapshot) -> None:
        self.service = service
        self.host_source = host_source
        self.prompt_snapshot = prompt_snapshot

    async def collect(self, scope: ContextBuildScope) -> ContextSnapshot:
        """依据 Run 绑定读取最新目标；旧 Run 不接收替换目标的正文。"""
        host = (ContextSnapshot() if self.host_source is None
                else await self.host_source.collect(scope))
        if any(item.key == "iris.goal" for item in host.contributions):
            raise IrisConfigError("宿主 context source 使用了 Goal 保留 key: iris.goal")
        binding = self.service.store.get_goal_run(scope.run_id)
        goal = self.service.get_current(scope.session_id)
        bound = binding and goal and binding.goal_id == goal.goal_id
        text = _render(self.prompt_snapshot, "goal_context",
                       {"goal": goal if bound else None, "bound": binding is not None})
        return ContextSnapshot(host.contributions + (ContextContribution("iris.goal", text),))
