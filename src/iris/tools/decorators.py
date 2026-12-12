"""工具轻量装饰器。"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .base import CallableExecutionMode, ToolCapability

if TYPE_CHECKING:
    from .registry import ToolRegistry

def tool[F: Callable[..., Any]](
    *,
    registry: ToolRegistry | None = None,
    name: str | None = None, description: str | None = None,
    capabilities: set[ToolCapability] | None = None,
    group: str = "core", deferred: bool = False,
    preset_kwargs: dict[str, Any] | None = None,
    examples: list[dict[str, Any]] | None = None,
    tags: list[str] | None = None, version: str | None = None,
    deprecated: bool = False, deprecation_message: str | None = None,
    execution_mode: CallableExecutionMode | None = None, concurrency_safe: bool | None = None,
) -> Callable[[F], F]:
    """为函数附加 Iris 工具元数据，并可注册到指定注册表。"""

    def decorator(func: F) -> F:
        func.__dict__.update(
            iris_tool_name=name, iris_tool_description=description, iris_tool_group=group,
            iris_tool_capabilities=set(capabilities or ()), iris_tool_deferred=deferred,
            iris_tool_preset_kwargs=dict(preset_kwargs or {}), iris_tool_tags=list(tags or ()),
            iris_tool_examples=list(examples or ()), iris_tool_version=version,
            iris_tool_deprecated=deprecated, iris_tool_deprecation_message=deprecation_message,
        )
        if execution_mode is not None:
            func.__dict__["iris_tool_execution_mode"] = execution_mode
        if concurrency_safe is not None:
            func.__dict__["iris_tool_concurrency_safe"] = concurrency_safe
        if registry is not None:
            registry.register_function(func)
        return func

    return decorator
