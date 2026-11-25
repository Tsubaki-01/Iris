"""主模型按需维护会话工作记忆的写工具。"""

from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field

from ..context.working_memory import WorkingMemoryChange, update_working_memory
from ..exceptions import IrisContextError
from ..message import TextBlock
from ._io import run_tool_io
from .base import (
    BaseTool,
    ToolCapability,
    ToolDefinition,
    ToolErrorInfo,
    ToolExecutionContext,
    ToolResult,
)
from .schema import schema_from_pydantic_model


class UpdateWorkingMemoryInput(BaseModel):
    """一次工作记忆批量修改。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    changes: list[WorkingMemoryChange] = Field(min_length=1)


class UpdateWorkingMemoryTool(BaseTool):
    """通过当前工具执行上下文定位会话文件。"""

    def __init__(self) -> None:
        """声明可直接调用的写工具。"""
        self.definition = ToolDefinition(
            name="update_working_memory",
            description=(
                "批量更新当前会话工作记忆。add 提供 text；replace 提供 id 和新 text；"
                "remove 提供 id。成功返回确认，失败返回原因。"
                "更新后的条目和新增 ID 在下一步工作记忆快照中提供。"
            ),
            input_schema=schema_from_pydantic_model(UpdateWorkingMemoryInput),
            capabilities={ToolCapability.WRITE},
            group="context",
            deferred=False,
        )

    @property
    def input_model(self) -> type[BaseModel]:
        """声明执行器的参数解析模型。"""
        return UpdateWorkingMemoryInput

    def validate_input(self, params: dict[str, Any]) -> BaseModel:
        """在工具输入边界解析整批操作。"""
        return UpdateWorkingMemoryInput.model_validate(params)

    async def arun(
        self, params: BaseModel | dict[str, Any], context: ToolExecutionContext
    ) -> ToolResult:
        """完成一次文件更新并返回简短结果。"""
        try:
            await run_tool_io(
                lambda: update_working_memory(
                    context.workspace_root,
                    context.session_id,
                    cast(UpdateWorkingMemoryInput, params).changes,
                )
            )
        except IrisContextError as exc:
            return ToolResult(
                tool_use_id=context.call_id,
                tool_name=self.name,
                is_error=True,
                error=ToolErrorInfo(
                    code=exc.runtime_code, message=exc.message, details=exc.context
                ),
            )
        return ToolResult(
            tool_use_id=context.call_id,
            tool_name=self.name,
            content=[TextBlock(text="工作记忆已更新。")],
        )
