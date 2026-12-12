"""工具内核基础模型与 callable 适配器。"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..command.models import CommandStopSlot
from ..exceptions import IrisToolExecutionError, IrisToolValidationError
from ..message import DataBlock, ImageBlock, Msg, Role, TextBlock, ToolResultBlock
from ._execution_control import CONTROL_ERRORS, ToolExecutionControlSlot
from ._read_state import ReadFileState
from .schema import callable_input_model, schema_from_pydantic_model


class ToolCapability(StrEnum):
    """工具能力标签。"""
    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    NETWORK = "network"
    MCP = "mcp"
    AGENT = "agent"

class ToolTimeoutOwner(StrEnum):
    """单工具业务期限由 runtime 包装器或工具自身拥有。"""
    RUNTIME = "runtime"
    TOOL = "tool"

class CallableExecutionMode(StrEnum):
    """同步 callable 的本地执行位置。"""
    INLINE = "inline"
    THREAD = "thread"

@runtime_checkable
class CancellationSignal(Protocol):
    """工具与 runtime 共享的 activation-scope 取消信号。"""

    @property
    def requested(self) -> bool:
        """返回当前 activation 是否已收到取消请求。"""

    def raise_if_requested(self) -> None:
        """已请求取消时抛出 cooperative cancellation 异常。"""

class ToolDefinition(BaseModel):
    """工具注册、执行与模型可见投影使用的元数据和参数定义。"""
    name: str
    description: str = Field(pattern=r"\S")
    input_schema: dict[str, Any]
    capabilities: set[ToolCapability] = Field(default_factory=set)
    group: str = "core"
    aliases: tuple[str, ...] = ()
    deferred: bool = False
    max_result_chars: int = 50000
    preview_chars: int = 8000
    preview_mode: Literal["head", "head_tail"] = "head"
    context_retention: Literal["keep", "observation"] = "keep"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        """校验 provider 可接受的工具名。"""
        if not value:
            raise ValueError("工具名不能为空")
        if len(value) > 64:
            raise ValueError("工具名不能超过 64 个字符")
        if not (value[0].isalpha() or value[0] == "_"):
            raise ValueError("工具名必须以字母或下划线开头")
        if not all(char.isalnum() or char == "_" for char in value):
            raise ValueError("工具名只能包含字母、数字和下划线")
        return value

    @field_validator("input_schema")
    @classmethod
    def _validate_input_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        """校验最小 JSON Schema object 结构。"""
        if value.get("type") != "object":
            raise ValueError("工具输入 schema 必须是 object")
        value.setdefault("properties", {})
        value.setdefault("required", [])
        return value

class ToolExecutionContext(BaseModel):
    """一次工具执行的上下文。"""
    call_id: str = ""
    tool_name: str = ""
    workspace_root: Path
    session_id: str = ""
    agent_id: str = ""
    permission_mode: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)
    read_state: ReadFileState | None = None
    cancellation: CancellationSignal | None = Field(default=None, exclude=True)
    tool_timeout_seconds: float | None = None
    command_stop_slot: CommandStopSlot = Field(default_factory=CommandStopSlot, exclude=True)
    execution_control: ToolExecutionControlSlot | None = Field(default=None, exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_copy(
        self, *, update: Mapping[str, Any] | None = None, deep: bool = False
    ) -> Self:
        """复制 context，同时保留 live cancellation 与命令结算槽 identity。"""
        if deep:
            update = {
                "cancellation": self.cancellation, "command_stop_slot": self.command_stop_slot,
                "execution_control": self.execution_control, **(update or {}),
            }
        return super().model_copy(update=update, deep=deep)

class ToolErrorInfo(BaseModel):
    """结构化工具错误。"""
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)

class ToolArtifact(BaseModel):
    """工具产物引用。"""
    path: Path
    mime_type: str = "text/plain"
    size_bytes: int = 0
    preview: str = ""
    text_path: Path | None = None

class ToolResult(BaseModel):
    """Iris 内部工具执行结果。"""
    tool_use_id: str
    tool_name: str
    content: list[DataBlock] = Field(default_factory=list)
    is_error: bool = False
    error: ToolErrorInfo | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    artifact: ToolArtifact | None = None
    stats: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    hook_feedback: tuple[str, ...] = ()

    @property
    def model_blocks(self) -> list[DataBlock]:
        """完整模型内容投影；保留图片、替换错误文字，最后追加 Hook 反馈。"""
        if self.is_error and self.error is not None:
            blocks: list[DataBlock] = [
                TextBlock(text=f"Error[{self.error.code}]: {self.error.message}"),
                *(block for block in self.content if isinstance(block, ImageBlock)),
            ]
        else:
            blocks = list(self.content)
        blocks.extend(TextBlock(text=f"[Hook feedback]\n{text}") for text in self.hook_feedback)
        return blocks

    @property
    def model_content(self) -> str:
        """从同一模型块投影汇总文字；完整多模态内容使用 model_blocks。"""
        return "\n".join(block.text for block in self.model_blocks if isinstance(block, TextBlock))

    def to_block_metadata(self) -> dict[str, Any]:
        """生成 ToolResultBlock.metadata 的标准子集。"""
        metadata: dict[str, Any] = {}
        if self.error is not None:
            metadata["error"] = self.error.model_dump()
        if self.stats:
            metadata["stats"] = self.stats
        if self.artifact is not None:
            metadata["artifact"] = self.artifact.model_dump()
        extra: dict[str, Any] = {}
        for key, value in self.metadata.items():
            if key in {"permission", "trace_id"}:
                metadata[key] = value
            elif key == "extra" and isinstance(value, dict):
                extra.update(value)
            elif key not in {"tool_name", "error", "stats", "artifact"}:
                extra[key] = value
        if extra:
            metadata["extra"] = extra
        if self.tool_name:
            metadata["tool_name"] = self.tool_name
        return metadata

    def to_msg(self) -> Msg:
        """把已验证的结果投影为模型历史消息，元数据只归一化一次。"""
        block = ToolResultBlock.model_construct(
            tool_use_id=self.tool_use_id, content=self.model_blocks, is_error=self.is_error,
            name=self.tool_name, metadata=self.to_block_metadata(),
        )
        return Msg(role=Role.USER, content=[block])

class BaseTool(ABC):
    """所有工具实现的统一接口。"""
    definition: ToolDefinition
    timeout_owner: ToolTimeoutOwner = ToolTimeoutOwner.RUNTIME

    @property
    def name(self) -> str:
        """返回工具名。"""
        return self.definition.name

    @property
    def input_model(self) -> type[BaseModel] | None:
        """返回显式输入模型。"""
        return None

    @property
    def input_schema(self) -> dict[str, Any]:
        """返回工具输入 JSON Schema。"""
        return self.definition.input_schema

    def validate_input(self, params: dict[str, Any]) -> BaseModel | dict[str, Any]:
        """校验工具输入参数。"""
        return params

    def is_read_only(self, params: dict[str, Any]) -> bool:
        """判断工具是否只读。"""
        return self.definition.capabilities <= {ToolCapability.READ}

    def is_destructive(self, params: dict[str, Any]) -> bool:
        """判断工具是否具有破坏性能力。"""
        return bool(self.definition.capabilities & {ToolCapability.WRITE, ToolCapability.EXECUTE})

    def is_concurrency_safe(self, params: dict[str, Any]) -> bool:
        """判断工具是否可并发执行。"""
        return True

    @abstractmethod
    async def arun(
        self, params: BaseModel | dict[str, Any], context: ToolExecutionContext
    ) -> ToolResult:
        """异步执行工具。"""
        raise NotImplementedError

class _ModelTool[T: BaseModel](BaseTool):
    """模型驱动的工具直接使用同一类型声明和解析输入。"""
    input_type: type[T]

    @property
    def input_model(self) -> type[T]:
        """返回当前工具的输入契约。"""
        return self.input_type

    def validate_input(self, params: dict[str, Any]) -> T:
        """仅在接收原始工具参数时解析。"""
        return self.input_type.model_validate(params)

class CallableTool(BaseTool):
    """将普通 Python callable 适配为工具。"""

    def __init__(
        self, func: Callable[..., Any], *,
        name: str | None = None, description: str | None = None,
        input_model: type[BaseModel] | None = None, preset_kwargs: dict[str, Any] | None = None,
        capabilities: set[ToolCapability] | None = None,
        group: str = "core", deferred: bool = False,
        examples: list[dict[str, Any]] | None = None,
        tags: list[str] | None = None, version: str | None = None,
        deprecated: bool = False, deprecation_message: str | None = None,
        execution_mode: CallableExecutionMode | None = None, concurrency_safe: bool | None = None,
    ) -> None:
        """初始化 callable 工具。"""
        self.func = func

        def option(key: str, value: Any = None, default: Any = None) -> Any:
            """显式值优先，其次使用装饰器保存的声明。"""
            return value if value is not None else getattr(func, f"iris_tool_{key}", default)

        mode = option("execution_mode", execution_mode, CallableExecutionMode.INLINE)
        if mode is not None and not isinstance(mode, CallableExecutionMode):
            raise IrisToolValidationError("callable execution_mode 必须是 CallableExecutionMode")
        self.execution_mode = mode or CallableExecutionMode.INLINE
        if mode is CallableExecutionMode.THREAD and inspect.iscoroutinefunction(func):
            raise IrisToolValidationError("async callable 不能使用 thread execution_mode")
        self._concurrency_safe = option("concurrency_safe", concurrency_safe)
        if self._concurrency_safe is not None and not isinstance(self._concurrency_safe, bool):
            raise IrisToolValidationError("callable concurrency_safe 必须是 bool")

        self.preset_kwargs = dict(option("preset_kwargs", preset_kwargs, {}))
        presets = set(self.preset_kwargs)
        self._generated_model = input_model or callable_input_model(func, presets)
        schema = schema_from_pydantic_model(self._generated_model)
        if input_model is not None:
            for key in presets:
                schema.get("properties", {}).pop(key, None)
                if key in schema.get("required", []):
                    schema["required"].remove(key)

        name = name or option("name") or func.__name__
        description = description or option("description") or inspect.getdoc(func) or name
        deprecated = deprecated or bool(option("deprecated"))
        message = option("deprecation_message", deprecation_message)
        hint = message or "该工具已弃用。"
        if deprecated and hint not in description:
            description = f"{description}\n\n弃用：{hint}"
        metadata: dict[str, Any] = {
            "examples": list(option("examples", examples) or []),
            "tags": list(option("tags", tags) or []),
            "version": option("version", version) or "",
            "deprecated": deprecated, "deprecation_message": message,
        }
        if self.execution_mode is CallableExecutionMode.THREAD:
            metadata["execution_mode"] = self.execution_mode.value
        if self._concurrency_safe is not None:
            metadata["concurrency_safe"] = self._concurrency_safe
        self.definition = ToolDefinition(
            name=name, description=description, input_schema=schema, metadata=metadata,
            capabilities=set(option("capabilities", capabilities, set())),
            group=option("group", default=group) if group == "core" else group,
            deferred=deferred or bool(option("deferred")),
        )

    @property
    def input_model(self) -> type[BaseModel] | None:
        """返回 callable 的输入模型。"""
        return self._generated_model

    def validate_input(self, params: dict[str, Any]) -> BaseModel | dict[str, Any]:
        """使用 Pydantic 模型校验 callable 输入。"""
        overlap = params.keys() & self.preset_kwargs.keys()
        if overlap:
            raise IrisToolValidationError("工具参数不能覆盖预设参数", params=sorted(overlap))
        try:
            return self._generated_model.model_validate(params | self.preset_kwargs)
        except ValidationError as exc:
            raise IrisToolValidationError("工具参数校验失败", errors=exc.errors()) from exc

    def is_concurrency_safe(self, params: dict[str, Any]) -> bool:
        """默认允许并发，显式声明优先。"""
        return self._concurrency_safe is not False

    async def arun(
        self, params: BaseModel | dict[str, Any], context: ToolExecutionContext
    ) -> ToolResult:
        """执行 callable 并归一化返回值。"""
        # Pydantic 的字段迭代保留已验证的嵌套模型，不将函数参数重新序列化。
        kwargs = dict(params) | self.preset_kwargs
        start = time.perf_counter()
        try:
            if self.execution_mode is CallableExecutionMode.THREAD:
                value = await asyncio.to_thread(self.func, **kwargs)
            else:
                value = self.func(**kwargs)
            if inspect.isawaitable(value):
                value = await value
        except (*CONTROL_ERRORS, IrisToolValidationError):
            raise
        except Exception as exc:
            raise IrisToolExecutionError(str(exc), tool_name=self.name) from exc
        result = self._normalize_result(value)
        result.stats.setdefault("elapsed_ms", round((time.perf_counter() - start) * 1000, 3))
        result.stats["execution_mode"] = self.execution_mode.value
        return result

    def _normalize_result(self, value: Any) -> ToolResult:
        """将 callable 返回值归一化为 ToolResult。"""
        if isinstance(value, ToolResult):
            return value
        if value is None or isinstance(value, str):
            text = value or ""
        else:
            try:
                text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            except TypeError:
                text = str(value)
        return ToolResult(
            tool_use_id="", tool_name=self.name, content=[TextBlock(text=text)] if text else [],
        )
