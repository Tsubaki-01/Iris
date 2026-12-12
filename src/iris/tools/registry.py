"""工具注册表与只读视图。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

from ..exceptions import IrisToolNotFoundError, IrisToolValidationError
from ..message.llm import ToolSpec
from .base import BaseTool, CallableExecutionMode, CallableTool, ToolCapability, ToolDefinition
from .discovery import DeferredToolIndex


class ToolRegistry:
    """保存工具实例并导出活动工具的逻辑定义。"""

    def __init__(self) -> None:
        """初始化空注册表。"""
        self._tools: list[BaseTool] = []
        self._by_name: dict[str, BaseTool] = {}
        self._deferred_index: DeferredToolIndex | None = None

    def register(self, tool: BaseTool) -> None:
        """注册对象式工具。"""
        self.register_many((tool,))

    def register_many(self, tools: Sequence[BaseTool]) -> None:
        """一次检查批内与已有名称/alias；全部通过后才发布。"""
        pending: dict[str, BaseTool] = {}
        for tool in tools:
            for name in (tool.definition.name, *tool.definition.aliases):
                if name in self._by_name or name in pending:
                    raise IrisToolValidationError("工具名称或别名重复", name=name)
                pending[name] = tool
        self._by_name.update(pending)
        self._tools.extend(tools)
        self._deferred_index = None

    def register_function(
        self, func: Callable[..., Any], *,
        name: str | None = None, description: str | None = None,
        input_model: type[BaseModel] | None = None,
        capabilities: set[ToolCapability] | None = None,
        group: str = "core", deferred: bool = False,
        preset_kwargs: dict[str, Any] | None = None,
        examples: list[dict[str, Any]] | None = None,
        tags: list[str] | None = None, version: str | None = None,
        deprecated: bool = False, deprecation_message: str | None = None,
        execution_mode: CallableExecutionMode | None = None, concurrency_safe: bool | None = None,
    ) -> BaseTool:
        """将普通函数包装为工具并注册。"""
        tool = CallableTool(
            func, name=name, description=description, input_model=input_model,
            preset_kwargs=preset_kwargs, capabilities=capabilities, group=group,
            deferred=deferred, examples=examples, tags=tags, version=version,
            deprecated=deprecated, deprecation_message=deprecation_message,
            execution_mode=execution_mode, concurrency_safe=concurrency_safe,
        )
        self.register(tool)
        return tool

    def get(self, name: str) -> BaseTool:
        """通过名称或别名获取工具。"""
        try:
            return self._by_name[name]
        except KeyError as exc:
            raise IrisToolNotFoundError(f"工具不存在: {name}", tool_name=name) from exc

    def view(
        self, *,
        include_groups: set[str] | None = None,
        allow: set[str] | None = None, deny: set[str] | None = None,
    ) -> ToolRegistryView:
        """创建只读过滤视图。"""
        return ToolRegistryView(self, include_groups=include_groups, allow=allow, deny=deny)

    def active_specs(self) -> list[ToolSpec]:
        """导出当前活动工具的逻辑定义，不选择 API 协议。"""
        return self.view().active_specs()

    def search_deferred(
        self, query: str, *,
        include_groups: set[str] | None = None,
        limit: int = 10, allowed_names: set[str] | None = None,
    ) -> list[ToolDefinition]:
        """搜索当前注册表中的 deferred 工具定义。"""
        if self._deferred_index is None:
            self._deferred_index = DeferredToolIndex()
            self._deferred_index.build(self._tools)
        return self._deferred_index.search(
            query, include_groups=include_groups, limit=limit, allowed_names=allowed_names
        )

    @property
    def _active_tools(self) -> list[BaseTool]:
        """返回注册顺序下的全部工具。"""
        return list(self._tools)

class ToolRegistryView:
    """注册表的只读过滤视图。"""

    def __init__(
        self, registry: ToolRegistry, *,
        include_groups: set[str] | None = None,
        allow: set[str] | None = None, deny: set[str] | None = None,
    ) -> None:
        """初始化过滤视图。"""
        self.registry, self.include_groups = registry, include_groups
        self.allow, self.deny = allow or set(), deny or set()

    def get(self, name: str) -> BaseTool:
        """通过原注册表获取工具。"""
        return self.registry.get(name)

    @property
    def available_tools(self) -> list[BaseTool]:
        """返回静态 base 允许的完整目录，包含尚未披露的 deferred 工具。"""
        groups = self.include_groups
        return [
            tool for tool in self.registry._active_tools
            if tool.name not in self.deny
            and (groups is None or tool.definition.group in groups or tool.name in self.allow)
        ]

    @property
    def active_tools(self) -> list[BaseTool]:
        """返回 eager 与宿主显式 allow 的工具，保持注册顺序。"""
        return [
            tool for tool in self.available_tools
            if not tool.definition.deferred or tool.name in self.allow
        ]

    def specs_for(self, names: tuple[str, ...]) -> list[ToolSpec]:
        """按注册顺序投影本步骤选定的逻辑工具定义。"""
        selected = set(names)
        return [_tool_spec(t.definition) for t in self.available_tools if t.name in selected]

    def active_specs(self) -> list[ToolSpec]:
        """投影当前活动工具，协议编码由 providers 负责。"""
        return [_tool_spec(tool.definition) for tool in self.active_tools]

def _tool_spec(spec: ToolDefinition) -> ToolSpec:
    """投影已验证定义中的模型可见字段，不复制执行策略。"""
    return ToolSpec.model_construct(
        name=spec.name, description=spec.description, input_schema=spec.input_schema
    )
