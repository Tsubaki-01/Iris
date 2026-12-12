"""LLM 调用请求与响应模型。"""
from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, with_config
from typing_extensions import TypedDict

from ..exceptions import IrisConfigError
from .message import ContentBlock, Msg, Role

if TYPE_CHECKING:
    from .message import Conversation
@with_config(ConfigDict(extra="forbid"))
class NamedToolChoice(TypedDict):
    """指定本次请求必须调用的逻辑工具。"""
    name: str
@with_config(ConfigDict(extra="forbid"))
class JsonSchemaFormat(TypedDict):
    """命名的 JSON Schema 输出约束。"""
    name: str
    schema: dict[str, Any]
    strict: NotRequired[bool]

ToolChoice = Literal["auto", "none", "required"] | NamedToolChoice
ResponseFormat = Literal["text", "json_object"] | JsonSchemaFormat

def validate_provider_options(value: dict[str, Any]) -> dict[str, Any]:
    """请求参数不承担 provider 构造时的协议选择。"""
    if "api_style" in value:
        raise IrisConfigError("api_style 必须在模型或 ProviderClient 构造时设置")
    return value

ProviderOptions = Annotated[dict[str, Any], AfterValidator(validate_provider_options)]
class ToolSpec(BaseModel):
    """提供给模型的逻辑工具定义，不包含执行策略或协议包装。"""
    model_config = ConfigDict(extra="forbid")
    name: str
    description: str = ""
    input_schema: dict[str, Any]
    strict: bool = False

class LLMRequest(BaseModel):
    """一次 LLM 调用请求。"""
    model: str
    messages: list[Msg] = Field(default_factory=list)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    tools: list[ToolSpec] = Field(default_factory=list)
    tool_choice: ToolChoice | None = None
    response_format: ResponseFormat | None = None
    stream: bool = False
    timeout: float | None = None
    provider_options: ProviderOptions = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    @classmethod
    def from_conversation(cls, conversation: Conversation, model: str, **options: Any) -> Self:
        """从会话构建一次 LLM 请求。"""
        return cls(model=model, messages=list(conversation.messages), **options)
    def system_prompt(self) -> str | None:
        """返回第一条系统消息文本。"""
        return next((msg.text for msg in self.messages if msg.role == Role.SYSTEM), None)
    def non_system_messages(self) -> list[Msg]:
        """返回排除系统消息后的消息列表。"""
        return [msg for msg in self.messages if msg.role != Role.SYSTEM]

class LLMResponse(BaseModel):
    """Provider-neutral LLM 响应。"""
    provider: str
    id: str = ""
    model: str = ""
    content: list[ContentBlock] = Field(default_factory=list)
    finish_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    reasoning: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_msg(self) -> Msg:
        """转换为 Iris 内部助手消息。"""
        metadata: dict[str, Any] = {
            "provider": self.provider, "id": self.id, "model": self.model,
            "finish_reason": self.finish_reason,
            "usage": {
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
            },
        }
        if self.reasoning:
            metadata["reasoning"] = self.reasoning
        metadata.update(self.metadata)
        return Msg.assistant(content=self.content, metadata=metadata)
__all__ = [
    "JsonSchemaFormat", "LLMRequest", "LLMResponse", "NamedToolChoice", "ProviderOptions",
    "ResponseFormat", "ToolChoice", "ToolSpec",
]
