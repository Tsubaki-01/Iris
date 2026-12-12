"""工具权限与 workspace 边界策略。"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from ..exceptions import IrisToolValidationError
from .base import BaseTool, ToolCapability, ToolExecutionContext
from .discovery import ToolSearchTool
from .subagent import SubagentTool


class PermissionEffect(StrEnum):
    """权限策略的三态裁决。"""
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_HUMAN = "require_human"

class PermissionDecision(BaseModel):
    """权限策略裁决结果。"""
    effect: PermissionEffect
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_reason(self) -> PermissionDecision:
        """拒绝或需要人工确认时要求提供原因。"""
        if self.effect is not PermissionEffect.ALLOW and not self.reason.strip():
            raise ValueError("权限拒绝必须包含原因")
        return self

class WorkspacePolicy:
    """统一解析路径并拒绝 workspace 外访问。"""
    def resolve_path(self, path: str, *, workspace_root: Path) -> Path:
        """解析用户路径为 workspace 内绝对路径。"""
        root = workspace_root.resolve()
        resolved = (root / path).resolve()
        if not resolved.is_relative_to(root):
            raise IrisToolValidationError(
                "PATH_OUTSIDE_WORKSPACE: 路径不在 workspace 内", path=path, workspace_root=str(root)
            )
        return resolved

    def is_within_workspace(self, path: Path, workspace_root: Path) -> bool:
        """判断路径是否在 workspace 内。"""
        return path.resolve().is_relative_to(workspace_root.resolve())

class PermissionPolicy:
    """权限策略接口。"""
    def check(
        self, tool: BaseTool, params: dict[str, Any], context: ToolExecutionContext
    ) -> PermissionDecision:
        """返回工具调用权限裁决。"""
        raise NotImplementedError

class DefaultPermissionPolicy(PermissionPolicy):
    """保守默认权限策略。"""
    def __init__(
        self, *,
        write_mode: Literal["confirm", "allow", "deny"] = "confirm",
        execute_mode: Literal["confirm", "allow", "deny"] = "confirm",
    ) -> None:
        """初始化默认策略。"""
        self.write_mode, self.execute_mode = write_mode, execute_mode

    def check(
        self, tool: BaseTool, params: dict[str, Any], context: ToolExecutionContext
    ) -> PermissionDecision:
        """读与内置 Web/Decision/Sub Agent 自动允许，写入和执行分别裁决。"""
        # 内置工具初始化会导入本模块，相关类型在裁决时加载以避免循环导入。
        from ..memory.tools import MemorySearchTool
        from .builtin.web import WebFetchTool, WebSearchTool

        caps = tool.definition.capabilities

        def decide(effect: PermissionEffect, reason: str = "") -> PermissionDecision:
            metadata = {"tool": tool.name, "params": params} if reason else {}
            return PermissionDecision(effect=effect, reason=reason, metadata=metadata)

        if ToolCapability.EXECUTE in caps:
            if self.execute_mode == "deny":
                return decide(PermissionEffect.DENY, "工具执行权限被策略拒绝")
            if self.execute_mode == "confirm":
                return decide(PermissionEffect.REQUIRE_HUMAN, "工具执行需要用户确认")
            if caps <= {ToolCapability.READ, ToolCapability.EXECUTE}:
                return decide(PermissionEffect.ALLOW)

        trusted = (SubagentTool, WebSearchTool, WebFetchTool, ToolSearchTool, MemorySearchTool)
        if isinstance(tool, trusted) or (ToolCapability.MCP in caps and tool.is_read_only(params)):
            return decide(PermissionEffect.ALLOW)
        if caps <= {ToolCapability.READ}:
            return decide(PermissionEffect.ALLOW)
        if caps <= {ToolCapability.READ, ToolCapability.WRITE}:
            if self.write_mode == "allow":
                return decide(PermissionEffect.ALLOW)
            if self.write_mode == "deny":
                return decide(PermissionEffect.DENY, "工具写入权限被策略拒绝")
        return decide(PermissionEffect.REQUIRE_HUMAN, "工具调用需要用户确认")

class MostRestrictivePermissionPolicy(PermissionPolicy):
    """对实际 child 工具分别裁决，两侧同级时保留 parent 决策。"""
    def __init__(self, parent: PermissionPolicy, child: PermissionPolicy) -> None:
        self.parent, self.child = parent, child

    def check(
        self, tool: BaseTool, params: dict[str, Any], context: ToolExecutionContext
    ) -> PermissionDecision:
        """取 DENY、REQUIRE_HUMAN、ALLOW 顺序中更严格的原始决策。"""
        parent = self.parent.check(tool, params, context)
        child = self.child.check(tool, params, context)
        order = (PermissionEffect.ALLOW, PermissionEffect.REQUIRE_HUMAN, PermissionEffect.DENY)
        return max((parent, child), key=lambda decision: order.index(decision.effect))
