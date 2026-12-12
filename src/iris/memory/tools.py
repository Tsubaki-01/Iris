"""按宿主绑定的读写范围访问记忆。"""
from __future__ import annotations

import json
from abc import abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, ClassVar, cast

from pydantic import BaseModel, Field

from ..decision import DecisionEvaluator
from ..exceptions import IrisMemoryError
from ..message import TextBlock
from ..prompts import PromptSnapshot
from ..tools import (
    BaseTool,
    ToolCapability,
    ToolDefinition,
    ToolExecutionContext,
    ToolRegistry,
    ToolResult,
    schema_from_pydantic_model,
)
from . import models as m
from .config import MemoryConfig
from .recall import recall_memories
from .service import MemoryService

MemoryAccessPolicyFactory = Callable[[ToolExecutionContext], "MemoryAccessPolicy"]

def _tool_source_id(context: ToolExecutionContext) -> str:
    """用已有字段编码完整调用身份，避免 provider 重复 call ID 串联来源。"""
    origin = (context.metadata.get("lifecycle_source_id"), context.metadata.get("run_id"))
    return json.dumps([*origin, context.call_id], ensure_ascii=False, separators=(",", ":"))

@dataclass(frozen=True, slots=True)
class MemoryAccessPolicy:
    """由宿主绑定本次读写范围，空集合禁止读取。"""
    read_namespaces: Sequence[str] = ("project",)
    write_namespace: str = "project"

class MemoryFetchToolInput(m._Strict):
    """按已知条目 ID 获取允许范围内的当前完整记录。"""
    item_id: str = Field(pattern=r"\S")

class MemoryRememberToolInput(m._Strict):
    """创建记忆的业务输入，写入范围和来源由宿主绑定。"""
    text: str = Field(pattern=r"\S")
    reason: str = Field(pattern=r"\S")
    category: m.MemoryCategory = m.MemoryCategory.USER
    kind: m.MemoryItemKind = m.MemoryItemKind.NOTE

class MemoryUpdateToolInput(MemoryFetchToolInput):
    """修改同一记忆条目的业务输入。"""
    patch: m.MemoryItemPatch
    reason: str = Field(pattern=r"\S")

class MemoryForgetToolInput(MemoryFetchToolInput):
    """软删除记忆的业务输入。"""
    reason: str = Field(pattern=r"\S")

@dataclass(kw_only=True, eq=False)
class MemoryTool[InputT: BaseModel](BaseTool):
    """记忆工具协议适配基类。"""
    name: ClassVar[str]
    description: ClassVar[str]
    input_type: ClassVar[type[BaseModel]]
    capabilities: ClassVar[set[ToolCapability]] = {ToolCapability.READ}

    service: MemoryService
    access_policy_factory: MemoryAccessPolicyFactory
    max_result_chars: int = 50000

    def __post_init__(self) -> None:
        self.definition = ToolDefinition(
            name=self.name, description=self.description,
            input_schema=schema_from_pydantic_model(self.input_type),
            capabilities=self.capabilities, group="memory", max_result_chars=self.max_result_chars,
        )

    @property
    def input_model(self) -> type[BaseModel] | None:
        """返回工具输入模型。"""
        return self.input_type

    def validate_input(self, params: dict[str, Any]) -> BaseModel:
        """校验原始工具调用参数。"""
        return self.input_type.model_validate(params)

    async def arun(
        self, params: BaseModel | dict[str, Any], context: ToolExecutionContext,
    ) -> ToolResult:
        """适配工具协议并调用具体记忆业务。"""
        return await self._impl(cast(InputT, params), context)

    @abstractmethod
    async def _impl(self, params: InputT, context: ToolExecutionContext) -> ToolResult:
        raise NotImplementedError

    def _json_result(self, payload: dict[str, Any]) -> ToolResult:
        content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return ToolResult(tool_use_id="", tool_name=self.name, content=[TextBlock(text=content)])

    def _read_namespaces(self, context: ToolExecutionContext) -> Sequence[str]:
        return list(self.access_policy_factory(context).read_namespaces)

    async def _write_result(self, namespace: str, payload: dict[str, Any]) -> ToolResult:
        """数据库提交后把正文未同步状态同时交给模型。"""
        warning = await self.service.run_async_io(
            lambda: self.service.projection_warning(namespace)
        )
        if warning:
            payload["warning"] = warning
        return self._json_result(payload)

@dataclass(kw_only=True, eq=False)
class MemorySearchTool(MemoryTool[m.MemorySearchQuery]):
    """联合搜索允许读取的 namespace，返回可直接使用的原文片段。"""
    name: ClassVar[str] = "memory_search"
    description: ClassVar[str] = (
        "查找允许范围内与 query 相关的记忆，最多返回 limit 条原文及完整性标记。"
        "required_terms 为正文必须同时匹配的必要词组，按现有分词有序相邻匹配，英文忽略大小写。"
        "categories/kinds 仅在已知分类时填写。空结果表示本次未命中。"
    )
    input_type = m.MemorySearchQuery

    decision_client: DecisionEvaluator | None = None
    prompt_snapshot: PromptSnapshot | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.decision_client is not None:
            self.definition.capabilities = {ToolCapability.READ, ToolCapability.NETWORK}

    async def _impl(self, params: m.MemorySearchQuery, context: ToolExecutionContext) -> ToolResult:
        namespaces = self._read_namespaces(context)
        metadata: dict[str, Any] = {}
        if self.decision_client is None:
            response = await self.service.asearch(params, namespaces)
        else:
            candidates = await self.service.alist_items(
                namespaces, limit=None, categories=params.categories, kinds=params.kinds
            )
            response, metadata = await recall_memories(
                candidates, params, self.decision_client, self.prompt_snapshot
            )
        payload = asdict(response)
        if response.has_more:
            payload["hint"] = "还有候选；这不要求继续查询。"
        result = self._json_result(payload)
        result.metadata.update(metadata)
        return result

class MemoryFetchTool(MemoryTool[MemoryFetchToolInput]):
    """按 ID 获取允许读取范围内的当前活跃记录。"""
    name: ClassVar[str] = "memory_fetch"
    description: ClassVar[str] = "按 item_id 获取一条当前记忆的完整正文和元数据"
    input_type = MemoryFetchToolInput

    async def _impl(
        self, params: MemoryFetchToolInput, context: ToolExecutionContext
    ) -> ToolResult:
        item = await self.service.aget_item(params.item_id, self._read_namespaces(context))
        if item is None:
            raise IrisMemoryError("允许读取范围内未找到有效记忆", item_id=params.item_id)
        return self._json_result({"item": item.model_dump(mode="json")})

class MemoryRememberTool(MemoryTool[MemoryRememberToolInput]):
    """在宿主绑定的 namespace 中创建长期记忆。"""
    name: ClassVar[str] = "memory_remember"
    description: ClassVar[str] = "保存需要后续复用的项目记忆，并说明保存原因"
    input_type = MemoryRememberToolInput
    capabilities: ClassVar[set[ToolCapability]] = {ToolCapability.WRITE}

    async def _impl(
        self, params: MemoryRememberToolInput, context: ToolExecutionContext
    ) -> ToolResult:
        request = m.MemoryWriteInput.model_construct(
            **vars(params), namespace=self.access_policy_factory(context).write_namespace,
            source_type=m.MemorySourceType.TOOL_EVENT, source_id=_tool_source_id(context),
        )
        item = await self.service.aremember(request)
        return await self._write_result(item.namespace, {"item": _item_payload(item)})

class MemoryUpdateTool(MemoryTool[MemoryUpdateToolInput]):
    """只更新宿主绑定的 namespace 中的条目。"""
    name: ClassVar[str] = "memory_update"
    description: ClassVar[str] = "按 id 更新已有项目记忆，并说明修改原因"
    input_type = MemoryUpdateToolInput
    capabilities: ClassVar[set[ToolCapability]] = {ToolCapability.WRITE}

    async def _impl(
        self, params: MemoryUpdateToolInput, context: ToolExecutionContext
    ) -> ToolResult:
        item = await self.service.aupdate(
            params.item_id, self.access_policy_factory(context).write_namespace, params.patch,
            reason=params.reason, source_type=m.MemorySourceType.TOOL_EVENT,
            source_id=_tool_source_id(context),
        )
        return await self._write_result(item.namespace, {"item": _item_payload(item)})

class MemoryForgetTool(MemoryTool[MemoryForgetToolInput]):
    """软删除宿主绑定的 namespace 中的条目。"""
    name: ClassVar[str] = "memory_forget"
    description: ClassVar[str] = "按 id 删除不再需要的项目记忆，并说明删除原因"
    input_type = MemoryForgetToolInput
    capabilities: ClassVar[set[ToolCapability]] = {ToolCapability.WRITE}

    async def _impl(
        self, params: MemoryForgetToolInput, context: ToolExecutionContext
    ) -> ToolResult:
        namespace = self.access_policy_factory(context).write_namespace
        deleted = await self.service.aforget(params.item_id, namespace, reason=params.reason)
        return await self._write_result(namespace, {"deleted": deleted})

MEMORY_TOOL_CLASSES: dict[str, type[MemoryTool[Any]]] = {
    "memory.search": MemorySearchTool, "memory.fetch": MemoryFetchTool,
    "memory.remember": MemoryRememberTool, "memory.update": MemoryUpdateTool,
    "memory.forget": MemoryForgetTool,
}

def default_memory_access_policy_factory(config: MemoryConfig) -> MemoryAccessPolicyFactory:
    """基于 memory config 构造默认记忆访问策略工厂。"""
    return lambda context: MemoryAccessPolicy(config.read_namespaces, config.write_namespace)

def register_memory_tools(
    *, service: MemoryService, access_policy_factory: MemoryAccessPolicyFactory,
    registry: ToolRegistry | None = None, max_result_chars: int = 50000,
    tool_names: Sequence[str] = (), memory_decision_client: DecisionEvaluator | None = None,
    prompt_snapshot: PromptSnapshot | None = None,
) -> ToolRegistry:
    """注册选定记忆工具并返回 registry，默认不注册任何工具。"""
    registry = registry or ToolRegistry()
    for name in tool_names:
        tool_cls = MEMORY_TOOL_CLASSES[name]
        extra = (dict(decision_client=memory_decision_client, prompt_snapshot=prompt_snapshot)
                 if tool_cls is MemorySearchTool else {})
        registry.register(tool_cls(service=service, access_policy_factory=access_policy_factory,
                                   max_result_chars=max_result_chars, **extra))
    return registry

def _item_payload(item: m.MemoryItem) -> dict[str, Any]:
    return item.model_dump(
        mode="json",
        include={"id", "namespace", "text", "category", "kind", "created_at", "updated_at"}
    )
