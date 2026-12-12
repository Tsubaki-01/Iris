"""消息系统。"""
from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, Field, field_validator

if TYPE_CHECKING:
    from ..utils.images import SavedImage, SavedImageFile
    from .llm import LLMRequest
class Role(StrEnum):
    """消息发送方角色，与常见 LLM API 约定保持一致。"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"
class TextBlock(BaseModel):
    """用户或助手发送的纯文本内容。"""
    type: Literal["text"] = "text"
    text: str
class ImageFileRef(BaseModel):
    """已保存图片的绝对路径、实际编码格式和像素尺寸。"""
    path: Path
    mime_type: str
    width: int
    height: int
class ImageBlock(BaseModel):
    """图片的原始副本与模型副本引用，不携带请求编码。"""
    type: Literal["image"] = "image"
    original: ImageFileRef
    model: ImageFileRef
    name: str | None = None

DataBlock = TextBlock | ImageBlock

def image_reference_text(image: ImageBlock) -> str:
    """渲染可回读的图片引用；只投影已有信息，不读取像素或生成位置编号。"""
    original, model = image.original, image.model
    return (
        f"[image: {image.name or original.path.name}; "
        f"original={original.path} ({original.mime_type}, {original.width}x{original.height}); "
        f"model={model.path} ({model.mime_type}, {model.width}x{model.height})]"
    )

def image_block_from_saved(saved: SavedImage, *, name: str | None = None) -> ImageBlock:
    """将图片保存器交付的可信文件信息投影为消息块。"""
    def ref(image: SavedImageFile) -> ImageFileRef:
        return ImageFileRef.model_construct(
            path=image.path, mime_type=image.mime_type, width=image.width, height=image.height,
        )
    original = ref(saved.original)
    model = original if saved.model is saved.original else ref(saved.model)
    return ImageBlock.model_construct(original=original, model=model, name=name)
class ToolUseBlock(BaseModel):
    """由 LLM 发起的工具调用请求。"""
    type: Literal["tool_use"] = "tool_use"
    id: str = Field(default_factory=lambda: f"tool_{uuid.uuid4().hex[:12]}")
    name: str
    input: dict[str, Any] = Field(default_factory=dict)

class ToolResultBlock(BaseModel):
    """工具执行后的返回结果。"""
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: list[DataBlock] = Field(default_factory=list)
    is_error: bool = False
    name: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    _standard_metadata_keys: ClassVar[set[str]] = {
        "tool_name", "error", "stats", "artifact", "permission", "trace_id", "extra",
    }
    @property
    def text(self) -> str:
        """汇总工具正文中的文字；图片仍保留在 content 中。"""
        return data_text(self.content)

    @field_validator("metadata", mode="before")
    @classmethod
    def _normalize_metadata(cls, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            return {}
        metadata: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for key, item in value.items():
            if key in cls._standard_metadata_keys:
                if key == "extra" and isinstance(item, dict):
                    extra.update(item)
                else:
                    metadata[key] = item
            else:
                extra[key] = item
        if extra:
            metadata["extra"] = extra
        return metadata

ContentBlock = DataBlock | ToolUseBlock | ToolResultBlock

def data_text(content: str | Sequence[ContentBlock]) -> str:
    """为只接收文字的业务视图投影输入，不改写完整数据块。"""
    if isinstance(content, str):
        return content
    return "\n".join(block.text for block in content if isinstance(block, TextBlock))

class Msg(BaseModel):
    """通用消息单元。"""
    role: Role
    content: str | list[ContentBlock] = ""
    sender: str = ""
    timestamp: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)
    model_config = {"use_enum_values": False}
    @property
    def text(self) -> str:
        """提取并拼接消息中的文本内容。"""
        return data_text(self.content)
    @property
    def tool_calls(self) -> list[ToolUseBlock]:
        """提取助手消息中的所有工具调用块。"""
        if isinstance(self.content, str):
            return []
        return [block for block in self.content if isinstance(block, ToolUseBlock)]
    @property
    def tool_results(self) -> list[ToolResultBlock]:
        """提取所有工具结果块。一般来说一条Msg中只包含一个tool_result。"""
        if isinstance(self.content, str):
            return []
        return [block for block in self.content if isinstance(block, ToolResultBlock)]
    @property
    def has_tool_calls(self) -> bool:
        """判断当前消息是否包含工具调用。"""
        return bool(self.tool_calls)
    @property
    def blocks(self) -> list[ContentBlock]:
        """始终以内容块列表形式返回消息内容。"""
        if isinstance(self.content, str):
            return [TextBlock(text=self.content)] if self.content else []
        return list(self.content)
    @classmethod
    def system(cls, content: str, **kwargs: Any) -> Msg:
        """创建系统提示消息。"""
        return cls(role=Role.SYSTEM, content=content, **kwargs)
    @classmethod
    def user(cls, content: str | Sequence[ContentBlock], *,
             sender: str = "user", **kwargs: Any) -> Msg:
        """创建用户消息，保持数据块及内部工具结果的原始顺序。"""
        return cls(role=Role.USER, content=content if isinstance(content, str)
                   else list(content), sender=sender, **kwargs)
    @classmethod
    def assistant(cls, content: str | list[ContentBlock], *,
                  sender: str = "assistant", **kwargs: Any) -> Msg:
        """创建助手消息。"""
        return cls(role=Role.ASSISTANT, content=content, sender=sender, **kwargs)
    @classmethod
    def tool_result(cls, *, tool_use_id: str, content: str | list[DataBlock] = "",
                    is_error: bool = False, name: str = "",
                    metadata: dict[str, Any] | None = None, **kwargs: Any) -> Msg:
        """创建返回给 LLM 的工具结果消息。"""
        block = ToolResultBlock(tool_use_id=tool_use_id, content=[TextBlock(text=content)]
                                if isinstance(content, str) else content,
                                is_error=is_error, name=name, metadata=metadata or {})
        return cls(role=Role.USER, content=[block], **kwargs)
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Msg:
        """从字典构建一个Msg对象，并为其内容块指定类型。"""
        content = data.get("content", "")
        if isinstance(content, list):
            content = [_content_block_from_dict(block) for block in content]
        return cls(role=data["role"], content=content, sender=data.get("sender", ""),
                   timestamp=data.get("timestamp", time.time()), metadata=data.get("metadata", {}))
    def __repr__(self) -> str:
        preview = self.text[:60] + "..." if len(self.text) > 60 else self.text
        tc_info = f", tool_calls={len(self.tool_calls)}" if self.has_tool_calls else ""
        return f"Msg(role={self.role.value!r}, text={preview!r}{tc_info})"

class Conversation(BaseModel):
    """组成会话的有序消息集合。"""
    messages: list[Msg] = Field(default_factory=list)
    def add(self, msg: Msg) -> None:
        """向会话末尾追加一条消息。"""
        self.messages.append(msg)
    def add_many(self, msgs: Sequence[Msg]) -> None:
        """一次性追加多条消息。"""
        self.messages.extend(msgs)
    @property
    def system_prompt(self) -> str | None:
        """返回第一条系统消息文本；若不存在则返回 None。"""
        return next((msg.text for msg in self.messages if msg.role == Role.SYSTEM), None)
    @property
    def non_system_messages(self) -> list[Msg]:
        """除系统提示外的全部消息（用于 API 的 `messages` 参数）。"""
        return [msg for msg in self.messages if msg.role != Role.SYSTEM]
    @property
    def last(self) -> Msg | None:
        """返回最近一条消息；若为空则返回 None。"""
        return self.messages[-1] if self.messages else None
    @property
    def turn_count(self) -> int:
        """用户消息数量（即可视作会话轮数）。"""
        return sum(1 for msg in self.messages if msg.role == Role.USER and not msg.tool_results)
    def to_llm_request(self, model: str, **options: Any) -> LLMRequest:
        """将当前会话构建为一次 LLM 调用请求。"""
        from .llm import LLMRequest
        return LLMRequest.from_conversation(self, model, **options)
    def estimate_tokens(self, chars_per_token: int = 4) -> int:
        """为上下文窗口管理提供粗略 token 数估算。"""
        total_chars = sum(len(msg.text) for msg in self.messages)
        # 计入 tool_use 块中序列化参数带来的额外字符开销。
        for msg in self.messages:
            for tool_call in msg.tool_calls:
                total_chars += len(_json_dumps(tool_call.input))
        return total_chars // chars_per_token
    def slice_recent(self, n: int) -> list[Msg]:
        """返回最近 `n` 条非系统消息。"""
        return self.non_system_messages[-n:]
    def clear(self, keep_system: bool = True) -> None:
        """清空消息；可选保留系统提示。"""
        if keep_system:
            self.messages = [msg for msg in self.messages if msg.role == Role.SYSTEM]
        else:
            self.messages.clear()
    def __len__(self) -> int:
        return len(self.messages)

def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

_BLOCK_TYPES: dict[str, type[ContentBlock]] = {
    "text": TextBlock, "image": ImageBlock,
    "tool_use": ToolUseBlock, "tool_result": ToolResultBlock,
}

def _content_block_from_dict(data: dict[str, Any]) -> ContentBlock:
    block_type = data.get("type")
    if block_type not in _BLOCK_TYPES:
        raise ValueError(f"Unsupported content block type: {block_type!r}")
    return _BLOCK_TYPES[block_type].model_validate(data)
