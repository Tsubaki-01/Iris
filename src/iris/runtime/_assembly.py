"""Runtime 的内部 ROOT/CHILD 依赖装配与唯一边界解析。"""

from __future__ import annotations

import logging
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .. import context as ctx
from .. import exceptions as errors
from .. import skill
from .. import tools as toolkit
from ..agents import AgentConfig, build_tool_registry
from ..agents.config._imports import import_ref
from ..agents.config.hooks import PythonHookHandlerConfig
from ..command.config import CommandConfig
from ..command.models import CommandEnvironment, CommandMode, CommandStopSlot
from ..command.native import NativeCommandService
from ..command.service import CommandBinding, CommandService
from ..config import get_config
from ..decision import DecisionConfig, build_decision_client, load_decision_config
from ..exceptions import IrisConfigError
from ..goal.context import GoalContextSource
from ..goal.tools import GetGoalTool, ReportGoalTool
from ..hooks._dispatch_types import CommandHookRegistration
from ..hooks.command import CommandHookAdapter
from ..hooks.dispatcher import HookDispatcher
from ..hooks.models import HookHandler, HookRegistration
from ..memory.config import build_memory_service_from_config
from ..observability.provider import observe_provider
from ..observability.service import Observability
from ..prompts import PromptSnapshot, PromptSource
from ..providers import create_provider_client
from ..providers.protocols import CompletionProvider
from ..sandbox import DockerConfig
from ..tools import DefaultPermissionPolicy, PermissionPolicy
from ..tools.context_access import ContextAccessPort, ContextReadTool, ContextSearchTool
from ..tools.discovery import ToolSearchTool
from ..tools.permissions import MostRestrictivePermissionPolicy
from ..tools.subagent import SubagentExecutionPort, SubagentRouteTable, SubagentTool
from ..tools.working_memory import UpdateWorkingMemoryTool
from ..utils import TemplateRenderer
from .compaction import snapshot_prompts
from .environment import RuntimeEnvironment, RuntimeExecutionScope
from .runtime import AgentRuntime
from .tool_bridge import ToolBridge

if TYPE_CHECKING:
    from ..decision import DecisionEvaluator
    from ..goal.service import GoalService
    from ..memory import MemoryService

logger = logging.getLogger(__name__)
_COMMAND_TOOL_KEYS = frozenset({"exec.command", "exec.python"})

@dataclass(frozen=True, slots=True)
class RuntimeAssemblyBoundary:
    """唯一解析的 workspace/policy 和 root 共享执行依赖。"""
    workspace_root: Path
    permission_policy: PermissionPolicy
    workspace_writable: bool
    command_binding: CommandBinding
    command_stop_slots: dict[tuple[str, str], CommandStopSlot]

@dataclass(frozen=True, slots=True)
class SubagentAssembly:
    """将路由与执行 port 作为一个完整装配依赖传递。"""
    routes: SubagentRouteTable
    port: SubagentExecutionPort

def resolve_runtime_boundary(
    config: AgentConfig, *, config_path: Path | None = None,
    permission_policy: PermissionPolicy | None = None,
    parent_boundary: RuntimeAssemblyBoundary | None = None,
    restored_command_binding: CommandBinding | None = None,
    restored_workspace_writable: bool | None = None,
) -> RuntimeAssemblyBoundary:
    """解析 ROOT 边界，或将 CHILD 的 workspace/policy 收窄到父边界。"""
    if parent_boundary is not None:
        for key in ("command", "environment_recovery"):
            if key in config.model_fields_set:
                raise IrisConfigError(f"child 不能显式声明 {key}，必须继承 root 执行配置")
    perms = config.permissions
    workspace = (_base_dir(config_path) / perms.workspace).resolve()
    default = DefaultPermissionPolicy(write_mode=perms.writes, execute_mode=perms.execute)
    writable = perms.writes != "deny"
    if restored_workspace_writable is not None:
        writable = restored_workspace_writable
    policy: PermissionPolicy
    if parent_boundary is None:
        policy = permission_policy if permission_policy is not None else default
        binding = restored_command_binding
        if binding is None:
            binding = _create_command_binding(config.command, workspace, writable=writable)
        slots: dict[tuple[str, str], CommandStopSlot] = {}
    else:
        parent_root = parent_boundary.workspace_root
        if parent_root.is_relative_to(workspace):
            workspace = parent_root
        elif not workspace.is_relative_to(parent_root):
            raise IrisConfigError("parent 与 child workspace 不相交",
                                  parent_workspace=str(parent_root), child_workspace=str(workspace))
        writable = writable and parent_boundary.workspace_writable
        policy = MostRestrictivePermissionPolicy(parent_boundary.permission_policy, default)
        binding = parent_boundary.command_binding
        slots = parent_boundary.command_stop_slots
    commands = _COMMAND_TOOL_KEYS.intersection(config.tools.builtin)
    if binding.config.mode is CommandMode.NATIVE and not writable and commands:
        raise IrisConfigError("Native 只读 workspace 不能注册 exec.command/exec.python")
    return RuntimeAssemblyBoundary(workspace, policy, writable, binding, slots)

def _create_command_binding(
    config: CommandConfig, workspace_root: Path, *, writable: bool
) -> CommandBinding:
    host_os = platform.system()
    service: CommandService
    if config.mode is CommandMode.NATIVE:
        service = NativeCommandService(workspace_root)
        command_os = host_os
        command_shell = "cmd.exe" if host_os == "Windows" else "/bin/sh"
    else:
        from ..command.docker import DockerCommandService

        service = DockerCommandService(
            workspace_root, cast(DockerConfig, config.docker), workspace_writable=writable
        )
        command_os, command_shell = "Linux", "/bin/sh"
    environment = CommandEnvironment(
        host_os=host_os, mode=config.mode, command_os=command_os, command_shell=command_shell,
    )
    return CommandBinding(config=config, service=service, environment=environment)

def assemble_runtime(
    config: AgentConfig, *, config_path: Path | None, provider: CompletionProvider | None = None,
    memory_service: MemoryService | None = None, api_key: str | None = None,
    execution_scope: RuntimeExecutionScope, boundary: RuntimeAssemblyBoundary,
    subagent: SubagentAssembly | None = None, context_access: ContextAccessPort | None = None,
    context_source: ctx.ContextSource | None = None, goal_service: GoalService | None = None,
    hooks: Sequence[HookRegistration] = (), tool_middlewares: Sequence[toolkit.ToolMiddleware] = (),
    decision_client: DecisionEvaluator | None = None, prompt_source: PromptSource | None = None,
    observability: Observability | None = None,
) -> AgentRuntime:
    """消费已解析边界装配 inner engine 和可选服务，不创建 lifecycle store。"""
    root = execution_scope is RuntimeExecutionScope.ROOT
    if config.goal.enabled and (not root or goal_service is None):
        raise IrisConfigError("启用 goal 需要 root AgentRunner 注入 GoalService")
    if not config.goal.enabled:
        goal_service = None
    if not config.context_policy.enabled and context_source is not None:
        raise IrisConfigError("context_policy 禁用时不能注入 context_source")
    if config.context_policy.enabled and context_access is None:
        raise IrisConfigError("启用 context_policy 需要注入 context_access 或使用 AgentRunner")
    workspace, binding = boundary.workspace_root, boundary.command_binding
    dispatcher, middlewares = build_extensions(
        config, hooks=hooks, tool_middlewares=tool_middlewares,
        command_binding=binding, workspace_root=workspace,
    )
    base = _base_dir(config_path)
    decision = (load_decision_config((base / config.decision.path).resolve())
                if config.decision is not None else DecisionConfig())
    deferred = config.context_policy.deferred_tools
    if decision.tools.discovery and not deferred:
        raise IrisConfigError("Decision tools.discovery 要求 context_policy.deferred_tools=true")
    if decision.memory.recall and not config.memory.enabled:
        raise IrisConfigError("Decision memory.recall 要求 memory.enabled=true")
    if prompt_source is None:
        prompt_source = PromptSource.initialize(workspace, config.prompts.root)
    prompts = snapshot_prompts(prompt_source)
    model = config.model
    if provider is None:
        provider = create_provider_client(
            config.to_model_route(), api_key=api_key, api_style=model.api_style,
            base_url=model.base_url, timeout=model.timeout,
        )
    owned = None
    if observability is None:
        if config.observability.enabled:
            owned = Observability.from_config(config.observability, get_config().observability)
        observability = owned or Observability()
    try:
        memory = build_memory_service_from_config(
            config.memory, workspace, memory_service=memory_service, overview_provider=provider,
            overview_model=model.name, observability=observability, prompt_source=prompt_source,
        )
        context = _build_context_input(config, base_dir=base)
        sections = (context.system, context.memory, context.before_current_input)
        try:
            renderer = TemplateRenderer.freeze_directories(
                section.template.parent for section in sections if section and section.template
            )
        except errors.IrisTemplateError as exc:
            raise errors.IrisContextError(exc.message, **exc.context) from exc
        context, skills = _prepare_skills(
            context, config=config, workspace_root=workspace, prompt_snapshot=prompts
        )
        mcp = None
        if config.mcp is not None:
            from ..mcp.config import load_mcp_config
            path = (base / config.mcp.path).resolve()
            mcp = load_mcp_config(path, overrides=config.mcp.overrides)
        client, owned_client = build_decision_client(decision, decision_client=decision_client)
        registry = build_tool_registry(
            config.tools, memory_service=memory, memory_config=config.memory,
            memory_decision_client=client if decision.memory.recall else None,
            command_binding=binding, prompt_snapshot=prompts,
        )

        def register(*tools: toolkit.BaseTool) -> None:
            try:
                registry.register_many(tools)
            except errors.IrisToolValidationError as exc:
                names = "/".join(tool.name for tool in tools)
                raise IrisConfigError(f"{names} 与现有工具名称或别名冲突", tool=names) from exc

        if config.context_policy.enabled:
            access = cast(ContextAccessPort, context_access)
            register(ContextReadTool(access), ContextSearchTool(access))
            if config.context_policy.working_memory:
                register(UpdateWorkingMemoryTool())
        if goal_service is not None:
            register(GetGoalTool(goal_service), ReportGoalTool(goal_service))
            context_source = GoalContextSource(
                goal_service, host_source=context_source, prompt_snapshot=prompts
            )
        if skills is not None:
            register(skill.LoadSkillTool(skills))
        if root and subagent is not None:
            register(SubagentTool(routes=subagent.routes, port=subagent.port))
        manager = None
        if mcp is not None:
            from ..mcp.manager import MCPManager
            manager = MCPManager(mcp, registry=registry, workspace_root=workspace,
                                 defer_tools=deferred)
        view = registry.view()
        if deferred:
            search = client if decision.tools.discovery else None
            register(ToolSearchTool(view, decision_client=search, prompt_snapshot=prompts))
        executor = toolkit.ToolExecutor(
            registry, permission_policy=boundary.permission_policy, middleware=middlewares
        )
        commands = _COMMAND_TOOL_KEYS.intersection(config.tools.builtin)
        return AgentRuntime(RuntimeEnvironment(
            agent_config=config, context_input=context, context_source=context_source,
            context_builder=ctx.ContextBuilder(template_renderer=renderer),
            provider=observe_provider(provider, observability), prompt_source=prompt_source,
            prompt_snapshot=prompts, tool_bridge=ToolBridge(tool_view=view, tool_executor=executor),
            workspace_root=workspace, memory_service=memory, goal_service=goal_service,
            skill_registry=skills, mcp_manager=manager, execution_scope=execution_scope,
            command_binding=binding, command_environment=binding.environment if commands else None,
            host_os=binding.environment.host_os, command_stop_slots=boundary.command_stop_slots,
            hook_dispatcher=dispatcher, decision_client=client, owned_decision_client=owned_client,
            observability=observability, owned_observability=owned,
        ))
    except BaseException:
        if owned is not None:
            owned._shutdown()
        raise

def _base_dir(config_path: Path | None) -> Path:
    return Path.cwd() if config_path is None else config_path.parent.resolve()

def _build_context_input(config: AgentConfig, *, base_dir: Path) -> ctx.ContextBuildInput:
    if config.context is not None:
        return ctx.load_context_build_input((base_dir / config.context.path).resolve())
    slot = ctx.ContextSlot(name="instructions", content=config.system or "")
    return ctx.ContextBuildInput(system=ctx.ContextSection(slots=[slot]))

def _prepare_skills(
    context_input: ctx.ContextBuildInput, *, config: AgentConfig, workspace_root: Path,
    prompt_snapshot: PromptSnapshot,
) -> tuple[ctx.ContextBuildInput, skill.SkillRegistry | None]:
    settings = config.skills
    if settings is None or not settings.enabled:
        return context_input, None
    try:
        options = skill.SkillDiscoveryOptions(
            workspace_root=workspace_root, roots=((skill.SkillScope.PROJECT, Path(settings.root)),)
        )
        registry = skill.SkillRegistry(skill.discover_skills(options))
    except errors.IrisSkillPathError as exc:
        raise IrisConfigError("skills.root 不在 workspace 内", root=settings.root,
                              workspace_root=str(workspace_root.resolve())) from exc
    for issue in registry.diagnostics:
        logger.warning("Skill %s %s: %s", issue.path, issue.code, issue.message)
    if missing := registry.missing(settings.require):
        raise IrisConfigError("required skills 不存在", missing=missing, available=registry.names())
    if not registry:
        return context_input, None
    system = context_input.system
    if system.template is not None:
        logger.warning("自定义系统模板 %s 需引用 %s", system.template, skill.CATALOG_SLOT_NAME)
    slot = skill.SkillCatalog(registry, prompt_snapshot=prompt_snapshot).build_slot()
    system = system.model_copy(update={"slots": [*system.slots, slot]})
    return context_input.model_copy(update={"system": system}), registry

def build_extensions(
    config: AgentConfig, *, hooks: Sequence[HookRegistration] = (),
    tool_middlewares: Sequence[toolkit.ToolMiddleware] = (), command_binding: CommandBinding,
    workspace_root: Path,
) -> tuple[HookDispatcher | None, tuple[toolkit.ToolMiddleware, ...]]:
    """每个 YAML 工厂调用一次，再追加已构造的 SDK 项；不继承父 Agent 扩展。"""
    registrations: list[HookRegistration | CommandHookRegistration] = []
    for hook in config.hooks:
        if isinstance(hook.handler, PythonHookHandlerConfig):
            handler = _create_extension(hook.handler.factory, hook.handler.options)
            if not callable(handler):
                raise IrisConfigError(
                    "Hook 工厂必须返回可调用处理器", name=hook.name, ref=hook.handler.factory
                )
            registrations.append(HookRegistration.model_construct(
                event=hook.event, name=hook.name, handler=cast(HookHandler, handler),
                tool_names=hook.tools, timeout_seconds=hook.timeout_seconds,
            ))
        else:
            adapter = CommandHookAdapter(
                binding=command_binding, workspace=workspace_root,
                command=hook.handler.command, timeout_seconds=hook.timeout_seconds,
            )
            registrations.append(CommandHookRegistration(
                event=hook.event, name=hook.name, handler=adapter, tool_names=hook.tools,
            ))
    registrations.extend(hooks)

    middlewares: list[toolkit.ToolMiddleware] = []
    for declaration in config.middleware.tools:
        middleware = _create_extension(declaration.factory, declaration.options)
        if not isinstance(middleware, toolkit.ToolMiddleware):
            raise IrisConfigError(
                "Middleware 工厂必须返回 ToolMiddleware 实例", ref=declaration.factory
            )
        middlewares.append(middleware)
    middlewares.extend(tool_middlewares)
    return (HookDispatcher(registrations) if registrations else None, tuple(middlewares))

def _create_extension(ref: str, options: dict[str, Any]) -> object:
    try:
        return import_ref(ref)(**options)
    except Exception as exc:
        raise IrisConfigError("扩展工厂导入或构造失败", ref=ref) from exc
