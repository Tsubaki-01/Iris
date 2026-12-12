"""Sub Agent 的内部路由、调用契约与模型可见工具。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Protocol

import pydantic as p

from ..exceptions import IrisToolExecutionError, IrisToolValidationError
from ..hitl.models import HumanInteraction, SubagentExpiryOwner
from . import base


@dataclass(frozen=True, slots=True)
class SubagentRoute:
    """已验证的单个 child 配置路由。"""
    selector: str
    config_path: Path
    description: str

@dataclass(frozen=True, slots=True)
class SubagentRouteTable:
    """Catalog 的只读路由快照。"""
    default: str
    routes: Mapping[str, SubagentRoute]

@dataclass(frozen=True, slots=True)
class ResolvedSubagentCall:
    """已解析 prompt 与唯一选中路由。"""
    prompt: str
    route: SubagentRoute

@dataclass(frozen=True, slots=True)
class SubagentParentCall:
    """父运行中原始工具调用的 durable identity。"""
    parent_run_id: str
    parent_tool_call_id: str

@dataclass(frozen=True, slots=True)
class SubagentInvocation:
    """交给 harness 的已验证调用，不复制 lifecycle 状态。"""
    parent_call: SubagentParentCall
    call: ResolvedSubagentCall
    cancellation: base.CancellationSignal | None

@dataclass(frozen=True, slots=True)
class ChildWaiting:
    """子运行等待人工输入时交给父运行的控制信息。"""
    child_run_id: str
    child_interaction: HumanInteraction
    proxy_expires_at: datetime | None
    expiry_owner: SubagentExpiryOwner | None

type SubagentExecutionOutcome = base.ToolResult | ChildWaiting

class SubagentExecutionPort(Protocol):
    """工具层到 harness child 编排的窄接口。"""
    async def execute(self, invocation: SubagentInvocation) -> SubagentExecutionOutcome:
        """执行已解析调用，返回终态结果或人工等待。"""

class SubagentCallInput(p.BaseModel):
    """LLM 原始参数的唯一验证边界。"""
    prompt: Annotated[str, p.StringConstraints(strip_whitespace=True, min_length=1)]
    agent: str | None = None

    model_config = p.ConfigDict(extra="forbid")

    @p.field_validator("agent")
    @classmethod
    def _validate_agent(cls, value: str | None, info: p.ValidationInfo) -> str | None:
        """只检查 exact membership，selector 不做规范化。"""
        routes: SubagentRouteTable = info.context["routes"]
        if value is not None and value not in routes.routes:
            raise ValueError(f"未知 Sub Agent selector: {value}")
        return value

class SubagentTool(base._ModelTool[SubagentCallInput]):
    """仅通过专用委派入口执行子任务。"""
    input_type = SubagentCallInput

    def __init__(self, *, routes: SubagentRouteTable, port: SubagentExecutionPort) -> None:
        self.routes, self.port = routes, port
        catalog = "\n".join(
            f"- {route.selector}: {route.description}" for route in routes.routes.values()
        )
        self.definition = base.ToolDefinition(
            name="subagent", group="agent", capabilities={base.ToolCapability.AGENT},
            description=(
                "Delegate a focused prompt; wait for completion or human input.\n"
                f"default: {routes.default}\n{catalog}"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "agent": {"type": "string", "enum": list(routes.routes)},
                },
                "required": ["prompt"], "additionalProperties": False,
            },
        )

    def validate_input(self, params: dict[str, Any]) -> SubagentCallInput:
        """使用本次 catalog 快照解析 LLM 参数。"""
        try:
            return self.input_type.model_validate(params, context={"routes": self.routes})
        except p.ValidationError as exc:
            raise IrisToolValidationError("Sub Agent 参数校验失败", errors=exc.errors()) from exc

    async def execute_subagent(
        self, params: SubagentCallInput, context: base.ToolExecutionContext, *,
        parent_call: SubagentParentCall,
    ) -> SubagentExecutionOutcome:
        """投影已验证输入并交给 harness；等待结果只经此入口返回。"""
        selector = self.routes.default if params.agent is None else params.agent
        call = ResolvedSubagentCall(params.prompt, self.routes.routes[selector])
        return await self.port.execute(SubagentInvocation(parent_call, call, context.cancellation))

    async def arun(
        self, params: p.BaseModel | dict[str, Any], context: base.ToolExecutionContext
    ) -> base.ToolResult:
        """拒绝绕过完整 child 生命周期的直接调用。"""
        raise IrisToolExecutionError("SubagentTool requires the dedicated executor")
