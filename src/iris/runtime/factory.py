"""Runtime 配置装配入口。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, Unpack

from ..agents import AgentConfig, load_agent_config
from ..context import ContextSource
from ..exceptions import IrisConfigError
from ..providers.protocols import CompletionProvider
from ..tools.context_access import ContextAccessPort
from ._assembly import RuntimeExecutionScope, assemble_runtime, resolve_runtime_boundary
from .runtime import AgentRuntime

if TYPE_CHECKING:
    from ..decision import DecisionEvaluator
    from ..hooks import HookRegistration
    from ..memory import MemoryService
    from ..observability.service import Observability
    from ..prompts import PromptSource
    from ..tools import ToolMiddleware

class _Dependencies(TypedDict, total=False):
    """两种构造入口接受相同的可选注入依赖。"""
    provider: CompletionProvider | None
    memory_service: MemoryService | None
    observability: Observability | None
    decision_client: DecisionEvaluator | None
    prompt_source: PromptSource | None
    context_access: ContextAccessPort | None
    context_source: ContextSource | None
    hooks: Sequence[HookRegistration]
    tool_middlewares: Sequence[ToolMiddleware]
    api_key: str | None

class RuntimeFactory:
    """从配置构造运行环境。"""

    @classmethod
    def from_config_path(cls, path: str | Path, **deps: Unpack[_Dependencies]) -> AgentRuntime:
        """从项目配置文件构造运行环境。"""
        return cls.from_config(load_agent_config(path), config_path=Path(path), **deps)

    @classmethod
    def from_config(
        cls, config: AgentConfig, *, config_path: Path | None = None, **deps: Unpack[_Dependencies],
    ) -> AgentRuntime:
        """从已校验的 Agent 配置构造运行环境。"""
        if config.tools.subagent is not None:
            raise IrisConfigError("tools.subagent 需要通过 AgentRunner.from_config* 构造")
        if config.goal.enabled:
            raise IrisConfigError("goal.enabled 需要通过 AgentRunner.from_config* 构造")
        return assemble_runtime(
            config, config_path=config_path, execution_scope=RuntimeExecutionScope.ROOT,
            boundary=resolve_runtime_boundary(config, config_path=config_path), **deps,
        )
