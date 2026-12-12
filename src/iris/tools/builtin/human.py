"""面向人工交互的内置工具定义。"""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from ...exceptions import IrisHITLError
from ...hitl.models import QuestionPrompt
from ..base import ToolDefinition, ToolExecutionContext, ToolResult, _ModelTool

_Text = Annotated[str, StringConstraints(strip_whitespace=True)]

class AskQuestionInput(BaseModel):
    """请求人类回答的单个问题。"""
    model_config = ConfigDict(extra="forbid")
    question: _Text
    options: list[_Text] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        if not value:
            raise ValueError("question 不能为空")
        return value

    @field_validator("options")
    @classmethod
    def _validate_options(cls, value: list[str]) -> list[str]:
        if "" in value:
            raise ValueError("options 不能包含空值")
        if len(value) != len(set(value)):
            raise ValueError("options 不能包含重复值")
        return value

class AskQuestionTool(_ModelTool[AskQuestionInput]):
    """声明需要运行时创建的人工问答。"""
    input_type = AskQuestionInput

    def __init__(self) -> None:
        """声明由 runtime 接管的人机交互工具。"""
        self.definition = ToolDefinition(
            name="ask_question", description="向人类提出一个问题，并通过 HITL 返回回答。",
            input_schema=self.input_type.model_json_schema(), group="human",
        )

    def build_interaction_prompt(self, *, params: AskQuestionInput) -> QuestionPrompt:
        """将已验证输入转换为向人展示的问题。"""
        return QuestionPrompt.model_construct(question=params.question, options=params.options)

    async def arun(
        self, params: BaseModel | dict[str, Any], context: ToolExecutionContext
    ) -> ToolResult:
        """拒绝绕过 runtime 直接执行 human question。"""
        raise IrisHITLError("HITL_PROTOCOL_ERROR: ask_question 必须由 runtime 处理")

__all__ = ["AskQuestionInput", "AskQuestionTool"]
