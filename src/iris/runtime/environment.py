"""Runtime 构造期依赖环境。"""

from __future__ import annotations

import platform
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from ..agents import AgentConfig
from ..command.models import CommandEnvironment, CommandStopSlot
from ..command.service import CommandBinding
from ..context import ContextBuilder, ContextBuildInput, ContextSource
from ..memory import MemoryService
from ..observability.service import Observability
from ..prompts import PromptSnapshot, PromptSource
from ..providers.protocols import CompletionProvider
from ..skill import SkillRegistry
from ..tools import ToolExecutor, ToolRegistry
from .assembler import RuntimeMessageAssembler
from .tool_bridge import ToolBridge

if TYPE_CHECKING:
    from ..decision import DecisionEvaluator, JevClient
    from ..goal.service import GoalService
    from ..hooks.dispatcher import HookDispatcher
    from ..mcp.manager import MCPManager
    from ..mcp.models import MCPCatalogSnapshot

class RuntimeExecutionScope(StrEnum):
    """内部执行范围，child 不拥有自动记忆维护或递归委派。"""
    ROOT = "root"
    CHILD = "child"

class RuntimeCapturePort(Protocol):
    """Runtime 向 harness 通知可捕获原文的轻量端口。"""

    def request_capture(self, run_id: str, through_count: int) -> None:
        """合并已提交原文范围，不等待模型或持久 IO。"""

def _default_tool_bridge() -> ToolBridge:
    registry = ToolRegistry()
    return ToolBridge(tool_view=registry.view(), tool_executor=ToolExecutor(registry))

@dataclass(slots=True)
class RuntimeEnvironment:
    """一个 runtime 实例的构造期依赖集合。"""
    agent_config: AgentConfig
    context_input: ContextBuildInput
    provider: CompletionProvider
    prompt_source: PromptSource
    prompt_snapshot: PromptSnapshot
    context_builder: ContextBuilder = field(default_factory=ContextBuilder)
    assembler: RuntimeMessageAssembler = field(default_factory=RuntimeMessageAssembler)
    tool_bridge: ToolBridge = field(default_factory=_default_tool_bridge)
    workspace_root: Path = field(default_factory=Path.cwd)
    memory_service: MemoryService | None = None
    goal_service: GoalService | None = None
    skill_registry: SkillRegistry | None = None
    mcp_manager: MCPManager | None = None
    execution_scope: RuntimeExecutionScope = RuntimeExecutionScope.ROOT
    command_binding: CommandBinding | None = None
    command_environment: CommandEnvironment | None = None
    host_os: str = field(default_factory=platform.system)
    command_stop_slots: dict[tuple[str, str], CommandStopSlot] = field(default_factory=dict)
    capture_port: RuntimeCapturePort | None = None
    context_source: ContextSource | None = None
    hook_dispatcher: HookDispatcher | None = None
    decision_client: DecisionEvaluator | None = None
    owned_decision_client: JevClient | None = None
    observability: Observability = field(default_factory=Observability)
    owned_observability: Observability | None = None

    def __post_init__(self) -> None:
        self.workspace_root = self.workspace_root.resolve()
        self.tool_bridge.command_stop_slots = self.command_stop_slots
        self.tool_bridge.tool_executor.hook_dispatcher = self.hook_dispatcher
        self.tool_bridge.tool_executor.command_binding = self.command_binding
        self.tool_bridge.tool_executor.observability = self.observability

    async def aprepare(self) -> MCPCatalogSnapshot | None:
        """准备绑定的命令服务和本环境自有 MCP，返回 MCP 目录快照。"""
        if self.command_binding is not None:
            await self.command_binding.service.prepare()
        if self.mcp_manager is not None:
            return await self.mcp_manager.prepare()
        return None

    async def aclose(self) -> None:
        """依次关闭业务资源，最后收口自建观测；借用服务由其宿主关闭。"""
        async with AsyncExitStack() as stack:
            if self.owned_observability is not None:
                stack.push_async_callback(self.owned_observability.aclose)
                self.owned_observability = None
            if self.owned_decision_client is not None:
                stack.push_async_callback(self.owned_decision_client.aclose)
            if self.execution_scope is RuntimeExecutionScope.ROOT and self.command_binding:
                stack.push_async_callback(self.command_binding.service.aclose)
            if self.mcp_manager is not None:
                await self.mcp_manager.aclose()
