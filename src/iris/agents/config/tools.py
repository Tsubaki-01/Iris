"""Agent 工具声明解析。"""
from ... import memory
from ...command.service import CommandBinding
from ...config import get_config
from ...decision import DecisionEvaluator
from ...exceptions import IrisConfigError
from ...prompts import PromptSnapshot
from ...tools import AskQuestionTool, ToolRegistry, WorkspaceFileService
from ...tools.builtin import file as files
from ...tools.builtin.artifact import PublishArtifactTool
from ...tools.builtin.exec import ExecCommandTool
from ...tools.builtin.python import RunPythonTool
from ...tools.builtin.web import WebFetchTool, WebSearchTool
from ._imports import import_ref
from .base import ToolsConfig

_BUILTIN_COMMAND_TOOL_CLASSES: dict[str, type[ExecCommandTool] | type[RunPythonTool]] = {
    "exec.command": ExecCommandTool, "exec.python": RunPythonTool,
}

_FILE_TOOLS = {"file.read": files.ReadFileTool, "file.list": files.ListFilesTool,
               "file.grep": files.GrepSearchTool, "file.write": files.WriteFileTool,
               "file.edit": files.EditFileTool, "file.publish": PublishArtifactTool}

_BUILTIN_WEB_TOOL_CLASSES: dict[str, type[WebSearchTool] | type[WebFetchTool]] = {
    "web.search": WebSearchTool, "web.fetch": WebFetchTool,
}

def build_tool_registry(
    config: ToolsConfig, *, memory_service: memory.MemoryService | None = None,
    memory_config: memory.MemoryConfig | None = None,
    memory_decision_client: DecisionEvaluator | None = None,
    command_binding: CommandBinding | None = None, prompt_snapshot: PromptSnapshot | None = None,
) -> ToolRegistry:
    """根据 Agent 工具配置构建工具注册表。"""
    registry = ToolRegistry()
    web_provider = config.web_provider
    memory_config = memory_config or memory.MemoryConfig()
    memory_policy = memory.default_memory_access_policy_factory(memory_config)
    if memory_service is not None:
        registry.register(memory.MemorySearchTool(
            service=memory_service, access_policy_factory=memory_policy,
            decision_client=memory_decision_client, prompt_snapshot=prompt_snapshot,
        ))
        registry.register(
            memory.MemoryFetchTool(service=memory_service, access_policy_factory=memory_policy)
        )
    view = memory_service.file_access(memory_config.read_namespaces) if memory_service else None
    file_service = WorkspaceFileService(memory_view=view)
    for name in config.builtin:
        if name in _BUILTIN_COMMAND_TOOL_CLASSES:
            if command_binding is None:
                raise IrisConfigError(f"{name} 需要装配层提供 command_binding", tool=name)
            registry.register(_BUILTIN_COMMAND_TOOL_CLASSES[name](command_binding))
        elif name in ("memory.search", "memory.fetch"):
            raise IrisConfigError("memory 读取工具由 memory.enabled 自动启用，请移除手工声明",
                                  tool=name)
        elif name in _FILE_TOOLS:
            registry.register(_FILE_TOOLS[name](file_service=file_service))
        elif name == "human.ask":
            registry.register(AskQuestionTool())
        elif name in _BUILTIN_WEB_TOOL_CLASSES:
            api_key = get_config().provider_api_keys.get(web_provider)
            if api_key is None:
                raise IrisConfigError(
                    f"Web 工具需要配置 IRIS_PROVIDER_API_KEYS__{web_provider.upper()}", tool=name
                )
            registry.register(
                _BUILTIN_WEB_TOOL_CLASSES[name](api_key=api_key, provider=web_provider)
            )
        elif name in memory.MEMORY_TOOL_CLASSES:
            if memory_service is None:
                raise IrisConfigError("memory 写工具需要开启 memory.enabled", tool=name)
            registry.register(memory.MEMORY_TOOL_CLASSES[name](
                service=memory_service, access_policy_factory=memory_policy,
            ))
        else:
            raise IrisConfigError("未知内置工具", tool=name)
    for ref in config.python.functions:
        registry.register_function(import_ref(ref))
    for ref in config.python.registrars:
        registrar = import_ref(ref)
        try:
            registrar(registry)
        except TypeError as exc:
            raise IrisConfigError("Python registrar 必须接收 ToolRegistry 参数", ref=ref) from exc
    return registry
__all__ = ["build_tool_registry"]
