"""运行准入、恢复、命令清理与持久结算。"""

from __future__ import annotations

import asyncio
import logging
import math
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Concatenate, Literal, Protocol, TypedDict, Unpack, cast

from opentelemetry.trace import INVALID_SPAN, Span
from opentelemetry.util.types import AttributeValue

from .. import lifecycle as lc
from .. import runtime as rt
from ..agents import AgentConfig, load_agent_config
from ..agents.config.subagent import load_subagent_catalog
from ..command.models import CommandMode, CommandScope, CommandStopReceipt
from ..context import ContextSource
from ..exceptions import (
    HITLConflictError,
    IrisCancellationRequestedError,
    IrisCommandCleanupError,
    IrisConfigError,
    IrisGoalStateError,
    IrisRunConflictError,
    IrisRunNotFoundError,
    IrisRunObservationTimeoutError,
    IrisRunPersistenceError,
    IrisRunRecoveryError,
    IrisRunStateError,
    IrisTodoError,
)
from ..goal.context import render_continuation
from ..goal.models import GoalAdmission, GoalProcessState, GoalRef
from ..goal.service import GoalService
from ..goal.store import AdmitGoalRun, GoalStore
from ..hitl import (
    ApprovedToolCall,
    HumanInteraction,
    HumanInteractionResponse,
    HumanInteractionService,
    InteractionStatus,
)
from ..hitl.models import SubagentExpiryOwner, ToolCallSnapshot
from ..hooks._dispatch_types import HookControl
from ..lifecycle import history
from ..memory import MemoryService
from ..message import ImageBlock, Msg, image_block_from_saved
from ..prompts import PromptSource
from ..providers import CompletionProvider
from ..runtime import _assembly as assembly
from ..runtime.runtime import _normalize_run_error, _project_tool_result_cursor, _tool_run_error
from ..store import InMemoryLifecycleStore, SQLiteStore
from ..todo import TodoSnapshot
from ..todo.document import read_todo
from ..tools import PermissionPolicy, ToolResult
from ..tools._paths import safe_path_segment
from ..tools.subagent import ChildWaiting, SubagentExecutionOutcome, SubagentParentCall
from ..utils.images import save_image
from ._capture import RunCapture
from ._command_lifecycle import (
    CommandLifecycle,
    CommandTarget,
    PendingSettlement,
    wait_for_cleanup,
)
from ._commit_port import StoreRuntimeCommitPort, _SubagentCommits
from ._context_access import ContextAccess
from ._goal import validate_goal_options
from ._hooks import HookLifecycle, run_started
from ._subagent import ChildProviderFactory, HarnessSubagentController
from .maintenance import (
    MaintenanceAttachment,
    MaintenanceCoordinator,
    MemoryMaintenanceBinding,
    ProjectEvolutionBinding,
)
from .recovery_point import (
    EnvironmentSnapshotManifest,
    EvolutionStateSnapshot,
    MemoryStateSnapshot,
    RootRecoveryCoordinator,
    SnapshotStorage,
    recovery_mutation,
    recovery_operation,
    restore_environment,
    validate_evolution_restore,
)
from .streaming import CommandCleanupFailed, RunEventObserver, _RunEventCollector, _RuntimeLiveSink

if TYPE_CHECKING:
    from ..decision import DecisionEvaluator
    from ..hooks import HookRegistration
    from ..observability.service import Observability
    from ..tools import ToolMiddleware
    from .streaming import LiveFact, LivePublisher

logger = logging.getLogger(__name__)

def _with_maintenance_foreground[Result, **Parameters](
    operation: Callable[Concatenate[AgentRunner, Parameters], Awaitable[Result]],
) -> Callable[Concatenate[AgentRunner, Parameters], Coroutine[Any, Any, Result]]:
    """将完整 admission/activation 调用划入前台范围，嵌套重派使用计数。"""
    @wraps(operation)
    async def invoke(
        self: AgentRunner, *args: Parameters.args, **kwargs: Parameters.kwargs
    ) -> Result:
        self._check_maintenance_binding()
        maintenance = self._maintenance
        if maintenance is None:
            return await operation(self, *args, **kwargs)
        maintenance.foreground_enter()
        try:
            await maintenance.coordinator.prepare()
            if self._capture is not None:
                await self._capture.prepare()
            return await operation(self, *args, **kwargs)
        finally:
            try:
                if self._capture is not None:
                    await self._capture.capture_pending()
            finally:
                maintenance.foreground_exit()

    return recovery_operation(invoke)

class Clock(Protocol):
    """Runner 所需的 aware UTC wall-clock 边界。"""
    def now(self) -> datetime:
        """返回当前 aware 时间。"""

class _SystemClock:
    """默认 UTC wall clock。"""
    def now(self) -> datetime:
        return datetime.now(UTC)

@dataclass(slots=True)
class _MutableCancellationSignal:
    """取消与到期都会中断执行，结算时保留到期原因。"""
    requested: bool = False
    deadline_requested: bool = False

    def request_deadline(self) -> None:
        """同时标记中断和到期原因。"""
        self.requested = self.deadline_requested = True

    def raise_if_requested(self) -> None:
        if self.requested:
            raise IrisCancellationRequestedError("activation 已请求取消")

@dataclass(slots=True)
class ActiveActivation:
    """当前进程中 activation 的 live resources；不进入持久化。"""
    run_id: str
    activation_id: str
    signal: _MutableCancellationSignal
    task: asyncio.Task[rt.RuntimeActivationResult | HookControl] | None = None
    settled: asyncio.Event = field(default_factory=asyncio.Event)
    event_collector: _RunEventCollector = field(default_factory=_RunEventCollector)
    steering: rt.RuntimeSteeringPort | None = None

class _RuntimeOptions(TypedDict, total=False):
    """普通装配与环境恢复共享的宿主依赖。"""
    provider: CompletionProvider | None
    memory_service: MemoryService | None
    observability: Observability | None
    decision_client: DecisionEvaluator | None
    context_source: ContextSource | None
    hooks: Sequence[HookRegistration]
    tool_middlewares: Sequence[ToolMiddleware]
    api_key: str | None

class _Dependencies(_RuntimeOptions, total=False):
    """由 Runner 持有的服务与事件接收端。"""
    child_provider_factory: ChildProviderFactory | None
    prompt_source: PromptSource | None
    observers: Sequence[RunEventObserver]
    observer_event_timeout_s: float
    clock: Clock | None
    live_publisher: LivePublisher | None

type _FactCallback = Callable[[lc.RunEvent | CommandCleanupFailed], None]

class _Managed(TypedDict, total=False):
    """单次准入的进程内回调。"""
    steering: rt.RuntimeSteeringPort | None
    durable_event_callback: Callable[[lc.RunEvent], None] | None
    activation_started: asyncio.Event | None

class AgentRunner:
    """创建 logical run 并把一次 engine activation 结算为 durable result。"""
    def __init__(
        self, *, runtime: rt.AgentRuntime, store: lc.LifecycleStore,
        observers: Sequence[RunEventObserver] = (), observer_event_timeout_s: float = 30.0,
        clock: Clock | None = None, interaction_service: HumanInteractionService | None = None,
        live_publisher: LivePublisher | None = None,
    ) -> None:
        """绑定 engine、durable store 与观察者，装配唯一 lifecycle owner。"""
        if not 0 < observer_event_timeout_s < math.inf:
            raise ValueError("observer_event_timeout_s 必须是有限正数")
        self.runtime = runtime
        self.store = store
        runtime.environment.tool_bridge.lifecycle_source_id = store.source_id
        self.observers = tuple(observers)
        self.observer_event_timeout_s = observer_event_timeout_s
        self._observer_locks = tuple(asyncio.Lock() for _ in self.observers)
        self.clock = clock or _SystemClock()
        self.interaction_service = interaction_service or HumanInteractionService()
        binding = runtime.environment.command_binding
        self._prepared = runtime.environment.mcp_manager is None and (
            binding is None or binding.config.mode is CommandMode.NATIVE
        )
        self._closed = False
        self._prepare_task: asyncio.Task[None] | None = None
        self._resources_closed = False
        self._command_lifecycle = CommandLifecycle(self)
        self._hook_lifecycle = HookLifecycle(self)
        self._command_target: CommandTarget = lambda _: nullcontext(self)
        self._live_publisher = live_publisher
        self._stream_sink = (_RuntimeLiveSink(self._publish_live_fact)
                             if live_publisher is not None else None)
        self._active: dict[str, ActiveActivation] = {}
        self._subagent_controller: HarnessSubagentController | None = None
        self._maintenance: MaintenanceAttachment | None = None
        self._capture: RunCapture | None = None
        self._started = False
        environment = runtime.environment
        root = environment.execution_scope is assembly.RuntimeExecutionScope.ROOT
        enabled = root and environment.agent_config.environment_recovery.enabled
        self._recovery = RootRecoveryCoordinator(self) if enabled else None
        self._restored_manifest: EnvironmentSnapshotManifest | None = None
        self._goal_state_readers: dict[str, Callable[[], GoalProcessState]] = {}
        self._session_fact_callbacks: dict[str, _FactCallback] = {}
        self._goal_service = environment.goal_service
        if self._goal_service is not None:
            if self._goal_service.store is not store:
                raise IrisConfigError("GoalService 必须使用 Runner 的同一 store 实例")
            self._goal_service.process_state_reader = self._read_goal_process_state
        memory_config = environment.agent_config.memory
        if root and memory_config.enabled and memory_config.generation.enabled:
            service = environment.memory_service
            if (service is None or service.generation_provider is None
                    or not service.generation_model
                    or service.overview_provider is None or not service.overview_model
                    or service.mirror is None):
                raise IrisConfigError("自动记忆生成需要 flush/dream、overview 模型及 mirror")

    @recovery_mutation
    def bind_maintenance(
        self, coordinator: MaintenanceCoordinator, *,
        memory: MemoryMaintenanceBinding | None = None,
        evolution: ProjectEvolutionBinding | None = None,
    ) -> None:
        """首次准备或运行前借用宿主维护资源，不创建私人后台循环。"""
        if self._started or self._closed:
            raise IrisRunStateError("维护绑定必须在首次准备或运行前完成")
        environment = self.runtime.environment
        if environment.execution_scope is not assembly.RuntimeExecutionScope.ROOT:
            raise IrisConfigError("child runner 不注册自动维护")
        if self._maintenance is not None:
            raise IrisConfigError("runner 已绑定维护协调器")
        if memory is not None and (
            memory.service is not environment.memory_service
            or memory.namespace != environment.agent_config.memory.write_namespace
        ):
            raise IrisConfigError("维护绑定必须使用 runner 的 MemoryService 和 write namespace")
        if evolution is not None and (
            evolution.workspace_root.resolve() != environment.workspace_root
            or evolution.service.workspace_root != environment.workspace_root
        ):
            raise IrisConfigError("项目经验绑定必须使用 runner 的实际 workspace")
        if self._restored_manifest is not None:
            states = self._restored_manifest.states
            if memory is not None:
                expected_memory = next(
                    (state for state in states if isinstance(state, MemoryStateSnapshot)), None
                )
                if (
                    expected_memory is None
                    or memory.database_path.resolve()
                    != environment.workspace_root / expected_memory.database_path
                ):
                    raise IrisConfigError("Memory 维护数据库路径与环境恢复点不一致")
            if evolution is not None:
                expected_evolution = next(
                    (state for state in states if isinstance(state, EvolutionStateSnapshot)), None
                )
                validate_evolution_restore(
                    evolution.service, workspace=environment.workspace_root,
                    expected=expected_evolution,
                )
        resource, project = coordinator._attach(memory, self.store, evolution=evolution)
        self._maintenance = MaintenanceAttachment(coordinator, resource, project)
        if memory is not None or evolution is not None:
            self._capture = RunCapture(
                memory_service=memory.service if memory is not None else None,
                namespace=memory.namespace if memory is not None else "project",
                evolution_service=evolution.service if evolution is not None else None,
                lifecycle_store=self.store, on_memory_capture=lambda: coordinator._wake(resource),
                on_evolution_capture=lambda: coordinator._wake(project),
            )
            environment.capture_port = self._capture

    def _check_maintenance_binding(self) -> None:
        """首次公开使用时检查自动功能装配，独立于 MCP/command 已准备状态。"""
        if self._started:
            return
        env, binding = self.runtime.environment, self._maintenance
        if env.execution_scope is assembly.RuntimeExecutionScope.ROOT:
            config = env.agent_config
            if (config.memory.enabled and config.memory.generation.enabled
                    and not (binding and binding.resource)):
                raise IrisConfigError("自动记忆维护需要宿主先调用 runner.bind_maintenance()")
            if config.evolution.enabled and not (binding and binding.project):
                raise IrisConfigError("自动项目经验维护需要宿主先调用 runner.bind_maintenance()")
        self._started = True

    @recovery_operation
    async def aprepare(self) -> None:
        """准备运行资源；失败后释放资源，必须新建 runner。"""
        if self._closed:
            raise IrisRunStateError("runner 已关闭")
        self._check_maintenance_binding()
        if not self._prepared:
            if self._prepare_task is None:
                self._prepare_task = asyncio.create_task(self._prepare_owned_environment())
                if self._recovery is not None:
                    self._recovery.track_task(self._prepare_task)
            await asyncio.shield(self._prepare_task)
        if self._closed:
            raise IrisRunStateError("runner 已关闭")
        if self._maintenance is not None:
            await self._maintenance.coordinator.prepare()
        if self._capture is not None:
            await self._capture.prepare()

    async def _prepare_owned_environment(self) -> None:
        """Root 拥有共享准备任务；取消等待者不取消准备本身。"""
        try:
            await self.runtime.environment.aprepare()
            self._prepared = True
        except BaseException:
            self._closed = True
            try:
                await self._close_owned_resources()
            except Exception:
                logger.exception("运行资源准备失败后的资源关闭失败")
            raise

    def _register_session_fact_callback(
        self, session_id: str, callback: _FactCallback
    ) -> None:
        """为同一会话登记唯一的运行通知接收者。"""
        callbacks = self._command_lifecycle.root._session_fact_callbacks
        if session_id in callbacks:
            raise IrisGoalStateError("session 已有 Goal 控制 attachment", session_id=session_id)
        callbacks[session_id] = callback

    def _unregister_session_fact_callback(
        self, session_id: str, callback: _FactCallback
    ) -> None:
        """只移除 exact owner，旧 attachment 的关闭不影响后继。"""
        callbacks = self._command_lifecycle.root._session_fact_callbacks
        if callbacks.get(session_id) is callback:
            del callbacks[session_id]

    def _notify_session_fact(self, fact: lc.RunEvent | CommandCleanupFailed) -> None:
        """同步通知只登记已提交事实，实际 reconciliation 由 manager 安排。"""
        callback = self._command_lifecycle.root._session_fact_callbacks.get(fact.session_id)
        if callback is not None:
            try:
                callback(fact)
            except Exception:
                logger.exception(
                    "session fact callback 处理失败",
                    extra={"run_id": fact.run_id, "session_id": fact.session_id},
                )

    def _read_goal_process_state(self, session_id: str) -> GoalProcessState:
        """为模型和宿主读取已附着 manager 的进程态，无 attachment 时不自动执行。"""
        reader = self._goal_state_readers.get(session_id)
        return GoalProcessState() if reader is None else reader()

    def _validate_goal_execution_options(self, run: lc.RunRecord) -> None:
        """Goal 恢复到模型执行前检查当前装配下的最终工具策略。"""
        service = self._goal_service
        if service is not None and service.store.get_goal_run(run.run_id) is not None:
            validate_goal_options(self.runtime.environment.agent_config, run.options)

    async def aclose(self) -> None:
        """host 等原 start/resume/recover 完整结束后关闭自有环境资源。"""
        root = self.runtime.environment.execution_scope is assembly.RuntimeExecutionScope.ROOT
        if self._recovery:
            await self._recovery.wait_for_saves()
        if not self._resources_closed:
            if self._active or (self._maintenance and self._maintenance.foreground_active):
                raise IrisRunStateError("runner 仍有 active activation，不能关闭")
            self._closed = True
            if self._prepare_task is not None:
                await asyncio.shield(self._prepare_task)
            if root:
                await self._command_lifecycle.aclose()
                await self._hook_lifecycle.aclose()
            await self._close_owned_resources()
        if root and self._recovery:
            await self._recovery.cleanup_files()

    async def _close_owned_resources(self) -> None:
        """前一资源失败也尝试后续关闭，仅全部成功后标记完成。"""
        try:
            if self._capture is not None:
                await self._capture.aclose()
                self.runtime.environment.capture_port = None
            if self._maintenance is not None:
                self._maintenance.detach()
        finally:
            await self.runtime.environment.aclose()
        self._resources_closed = True

    @classmethod
    def from_config_path(
        cls, path: str | Path, *, store: lc.LifecycleStore | None = None,
        permission_policy: PermissionPolicy | None = None, **dependencies: Unpack[_Dependencies],
    ) -> AgentRunner:
        """加载配置文件并将相对路径绑定到配置所在目录。"""
        return cls.from_config(
            load_agent_config(Path(path)), config_path=Path(path), store=store,
            permission_policy=permission_policy, **dependencies,
        )

    @classmethod
    def from_config(
        cls, config: AgentConfig, *, config_path: Path | None = None,
        store: lc.LifecycleStore | None = None, permission_policy: PermissionPolicy | None = None,
        **dependencies: Unpack[_Dependencies],
    ) -> AgentRunner:
        """从已校验配置构建 Runner。"""
        if store is None:
            store = _build_lifecycle_store(config, config_path=config_path)
        boundary = assembly.resolve_runtime_boundary(
            config, config_path=config_path, permission_policy=permission_policy,
        )
        return cls._assemble_runner(config, store, boundary, config_path, **dependencies)

    @classmethod
    async def from_environment_snapshot(
        cls, config: AgentConfig, directory: Path, *, config_path: Path | None = None,
        permission_policy: PermissionPolicy | None = None, **dependencies: Unpack[_Dependencies],
    ) -> AgentRunner:
        """恢复原工作区、容器与配套数据库。"""
        restored = await restore_environment(
            config, directory, memory_service=dependencies.get("memory_service"),
        )
        try:
            manifest = restored.manifest
            permissions = {"workspace": str(manifest.workspace_root)}
            session = {"backend": "sqlite", "path": str(manifest.lifecycle_path)}
            effective = config.model_copy(update={
                "permissions": config.permissions.model_copy(update=permissions),
                "command": restored.command_binding.config,
                "session": config.session.model_copy(update=session),
            })
            boundary = assembly.resolve_runtime_boundary(
                effective, config_path=config_path, permission_policy=permission_policy,
                restored_command_binding=restored.command_binding,
                restored_workspace_writable=manifest.docker.workspace_writable,
            )
            runner = cls._assemble_runner(
                effective, restored.store, boundary, config_path, **dependencies,
            )
            runner._restored_manifest = manifest
            runner._prepared = runner.runtime.environment.mcp_manager is None
            cast(RootRecoveryCoordinator, runner._recovery)._storage = SnapshotStorage(
                directory.resolve()
            )
            from ..command.docker import DockerCommandService

            cast(DockerCommandService, restored.command_binding.service).adopt_snapshot_retention(
                source_id=manifest.source_id, keep_image_ref=manifest.docker.image_ref,
            )
            return runner
        except BaseException:
            await restored.command_binding.service.aclose()
            raise

    @classmethod
    def _assemble_runner(
        cls, config: AgentConfig, resolved_store: lc.LifecycleStore,
        boundary: assembly.RuntimeAssemblyBoundary,
        config_path: Path | None, *, child_provider_factory: ChildProviderFactory | None = None,
        prompt_source: PromptSource | None = None, observers: Sequence[RunEventObserver] = (),
        observer_event_timeout_s: float = 30.0, clock: Clock | None = None,
        live_publisher: LivePublisher | None = None, **runtime_options: Unpack[_RuntimeOptions],
    ) -> AgentRunner:
        resolved_clock = clock if clock is not None else _SystemClock()
        goal_service = (
            GoalService(
                cast(GoalStore, resolved_store), config=config.goal,
                run_options_validator=lambda options: validate_goal_options(config, options),
            )
            if config.goal.enabled
            else None
        )
        if prompt_source is None:
            prompt_source = PromptSource.initialize(boundary.workspace_root, config.prompts.root)
        controller: HarnessSubagentController | None = None
        subagent: assembly.SubagentAssembly | None = None
        if config.tools.subagent is not None:
            base_dir = Path.cwd() if config_path is None else config_path.parent
            routes = load_subagent_catalog(base_dir / config.tools.subagent)
            controller = HarnessSubagentController(
                routes=routes, store=resolved_store, parent_boundary=boundary,
                prompt_source=prompt_source, child_provider_factory=child_provider_factory,
                clock=resolved_clock,
            )
            subagent = assembly.SubagentAssembly(routes, controller)
        runtime = assembly.assemble_runtime(
            config, config_path=config_path, prompt_source=prompt_source, **runtime_options,
            execution_scope=assembly.RuntimeExecutionScope.ROOT, boundary=boundary,
            subagent=subagent,
            context_access=ContextAccess(resolved_store), goal_service=goal_service,
        )
        try:
            runner = cls(
                runtime=runtime, store=resolved_store, observers=observers,
                observer_event_timeout_s=observer_event_timeout_s, clock=resolved_clock,
                live_publisher=live_publisher,
            )
        except BaseException:
            if runtime.environment.owned_observability is not None:
                runtime.environment.owned_observability._shutdown()
            raise
        runner._subagent_controller = controller
        if controller is not None:
            controller.command_lifecycle = runner._command_lifecycle
            controller.observability = runtime.environment.observability
            controller.live_publisher = live_publisher
        return runner

    async def save_environment_snapshot(self, directory: Path) -> EnvironmentSnapshotManifest:
        """在 root 空闲点显式保存整套环境，目录须位于 workspace 外。"""
        if self._recovery is None:
            raise IrisConfigError("environment_recovery 未启用")
        if self.runtime.environment.execution_scope is not assembly.RuntimeExecutionScope.ROOT:
            raise IrisConfigError("环境快照只能由 root 保存")
        return await self._recovery.save(directory)

    @recovery_operation
    async def import_image(
        self, source: Path | bytes, *, session_id: str, name: str | None = None
    ) -> ImageBlock:
        """导入图片副本供后续输入使用，不创建 run 或占用 session admission。"""
        normalized = self._required_id(session_id, "session_id")
        workspace = self.runtime.environment.workspace_root
        resolved = workspace / source if isinstance(source, Path) else source
        cache_dir = workspace / ".iris" / "image-cache" / safe_path_segment(normalized)
        if self._recovery is None:
            saved = await asyncio.to_thread(save_image, resolved, cache_dir=cache_dir)
        else:
            task = asyncio.create_task(asyncio.to_thread(save_image, resolved, cache_dir=cache_dir))
            self._recovery.track_task(task)
            saved = await asyncio.shield(task)
        return image_block_from_saved(saved, name=name)

    async def start(
        self, request: lc.AgentRunRequest, *, options: lc.AgentRunOptions | None = None,
    ) -> lc.RunResult:
        """原子创建并推进一个 start activation 到 waiting 或 terminal。"""
        return await self._start_managed(request, options=options)

    @_with_maintenance_foreground
    async def _start_managed(
        self, request: lc.AgentRunRequest, *, options: lc.AgentRunOptions | None = None,
        **managed: Unpack[_Managed],
    ) -> lc.RunResult:
        """创建 start activation，并注入可选的 process-local managed hooks。"""
        await self.aprepare()
        command, cursor = self._build_start_facts(request, options=options)
        self._hook_lifecycle.check_admission(command.request.session_id)
        created = self.store.create_run(command)
        return await self._run_created_start(created, cursor=cursor, **managed)

    async def _run_created_start(
        self, created: lc.RunCommit, *, cursor: rt.RuntimeCursor, **managed: Unpack[_Managed],
    ) -> lc.RunResult:
        """普通与 Goal start 共用 memory 登记、事件和 live activation 注册。"""
        if self._capture is not None:
            await self._capture.register_run(created.run)
        events = self._event_collector(managed.get("durable_event_callback"))
        events.record(created.events)
        return await self._activate(
            created.run, cursor, events, kind="start",
            activation_id=cast(str, created.run.current_activation_id), **managed,
        )

    def _admit_goal_start(
        self, expected: GoalRef, *, run_id: str
    ) -> tuple[GoalAdmission, rt.RuntimeCursor]:
        """同步构造并原子准入 Goal Run，manager 在自己的锁内调用。"""
        service = cast(GoalService, self._goal_service)
        goal = service.store.get_goal(expected.goal_id)
        text = render_continuation(goal, prompt_snapshot=self.runtime.environment.prompt_snapshot)
        request = lc.AgentRunRequest(input=text, session_id=goal.session_id, run_id=run_id)
        command, cursor = self._build_start_facts(request, options=goal.run_options)
        self._hook_lifecycle.check_admission(command.request.session_id)
        admitted = service.store.admit_goal_run(AdmitGoalRun(expected=expected, create_run=command))
        return admitted, cursor

    @_with_maintenance_foreground
    async def _start_goal_managed(
        self, expected: GoalRef, *, run_id: str,
        admit: Callable[[], Awaitable[tuple[GoalAdmission, rt.RuntimeCursor] | None]] | None = None,
        **managed: Unpack[_Managed],
    ) -> lc.RunResult | None:
        """准备后经 manager 的唯一 admission 接入执行一轮；失效意图不创建 Run。"""
        await self.aprepare()
        prepared = (
            self._admit_goal_start(expected, run_id=run_id) if admit is None else await admit()
        )
        if prepared is None:
            return None
        admitted, cursor = prepared
        return await self._run_created_start(admitted.commit, cursor=cursor, **managed)

    def _build_start_facts(
        self, request: lc.AgentRunRequest, *, options: lc.AgentRunOptions | None = None,
    ) -> tuple[lc.CreateRun, rt.RuntimeCursor]:
        """为普通 start 与 child admission 构造同一组初始事实。"""
        resolved_options = options if options is not None else lc.AgentRunOptions()
        run_id = request.run_id or f"run_{uuid.uuid4().hex}"
        resolved_request = request.model_copy(update={"run_id": run_id})
        activation_id = f"act_{uuid.uuid4().hex}"
        cursor = rt.RuntimeCursor(
            position="before_input", step_index=0, visible_tool_names=(), todo_reminder_step=None
        )
        session_revision = self.store.load_session_revision(resolved_request.session_id)
        checkpoint = lc.RunCheckpoint(
            run_id=run_id, sequence=1, activation_id=activation_id,
            engine_cursor=cursor.model_dump(mode="json"), session_revision=session_revision,
            model_steps_reserved=0, model_steps_committed=0,
        )
        return lc.CreateRun(
            request=resolved_request, options=resolved_options,
            agent_id=self.runtime.environment.agent_config.name, start_activation_id=activation_id,
            initial_checkpoint=checkpoint, now=self._now(),
        ), cursor

    async def _run_admitted_start(self, *, run_id: str, activation_id: str) -> lc.RunResult:
        """继续父任务已准入的子运行。"""
        run = self._load_run_record(run_id)
        events = self._event_collector()
        events.record(self.store.list_events(run_id))
        if run.phase is lc.RunPhase.TERMINAL:
            await self._deliver_events(events.take_pending_events())
            return self._require_result(run_id)
        checkpoint = self._checkpoint(run)
        cursor = rt.RuntimeCursor.model_validate(checkpoint.engine_cursor)
        return await self._activate(run, cursor, events, kind="start", activation_id=activation_id)

    async def _activate(
        self, run: lc.RunRecord, cursor: rt.RuntimeCursor, events: _RunEventCollector, *,
        kind: Literal["start", "resume", "recover"], activation_id: str,
        projection: rt.RuntimeApprovedToolCall | ToolResult | None = None,
        **managed: Unpack[_Managed],
    ) -> lc.RunResult:
        """在同一位置校验 fence、登记本地所有权并唤醒准入等待者。"""
        active = ActiveActivation(
            run.run_id, activation_id, _MutableCancellationSignal(),
            event_collector=events, steering=managed.get("steering"),
        )
        controller = self._subagent_controller
        port = StoreRuntimeCommitPort(
            workspace_root=self.runtime.environment.workspace_root,
            subagent_routes=controller.routes if controller else None,
            store=self.store, run=run, activation_id=activation_id, cursor=cursor,
            clock=self._now, event_collector=events, interaction_service=self.interaction_service,
            goal_service=self._goal_service,
        )
        if kind == "recover":
            projection = self._stored_interaction_projection(run, cursor)
        activation = rt.RuntimeActivationInput(
            run_id=run.run_id, activation_id=activation_id, session_id=run.session_id, kind=kind,
            interaction_projection=projection, run_input=run.request.input,
            initial_session_message_count=run.initial_session_message_count,
            cursor=cursor, options=run.options.runtime,
        )
        self._register(active, run.current_activation_id)
        if started := managed.get("activation_started"):
            started.set()
        return await self._run_activation(active, activation=activation, port=port)

    async def resume(
        self, run_id: str, *, interaction_id: str, response: HumanInteractionResponse,
    ) -> lc.RunResult:
        """从 durable waiting checkpoint 创建一个新的 resume activation。"""
        return await self._resume_managed(run_id, interaction_id=interaction_id, response=response)

    async def _resume_managed(
        self, run_id: str, *, interaction_id: str, response: HumanInteractionResponse,
        **managed: Unpack[_Managed],
    ) -> lc.RunResult:
        return await self._continue_run(run_id, answer=(interaction_id, response), **managed)

    def _answered_interaction(self, run: lc.RunRecord, interaction_id: str) -> HumanInteraction:
        interaction = self.store.load_interaction(self._required_id(interaction_id))
        if interaction is None:
            raise IrisRunNotFoundError("interaction 不存在", interaction_id=interaction_id)
        if interaction.run_id != run.run_id:
            raise IrisRunConflictError("interaction 不属于目标 run")
        if interaction.status is InteractionStatus.CLOSED:
            return interaction
        if run.phase is lc.RunPhase.TERMINAL:
            raise IrisRunStateError("terminal run 不接受 resume", run_id=run.run_id)
        if run.phase is lc.RunPhase.ACTIVE:
            raise IrisRunStateError("active run 必须通过 recover 处理", run_id=run.run_id)
        if run.pending_interaction_id != interaction.interaction_id:
            raise IrisRunConflictError("waiting run 的 interaction identity 已变化")
        return interaction

    async def _resume_waiting(
        self, run: lc.RunRecord, interaction: HumanInteraction, response: HumanInteractionResponse,
        now: datetime, **managed: Unpack[_Managed],
    ) -> lc.RunResult:
        checkpoint = self._checkpoint(run)
        cursor = self._validate_resume_checkpoint(run, interaction, checkpoint)
        self._validate_goal_execution_options(run)
        self.interaction_service.validate_response(
            interaction, run=lc.snapshot_run(run), response=response, now=now,
        )
        events = self._event_collector(managed.get("durable_event_callback"))
        if interaction.status is InteractionStatus.PENDING:
            resolved = self.store.resolve_interaction(
                lc.ResolveInteraction(
                    run_id=run.run_id, expected_run_revision=run.revision,
                    interaction_id=interaction.interaction_id,
                    expected_interaction_version=interaction.version, response=response, now=now,
                )
            )
            run = resolved.run
            events.record(resolved.events)
            interaction = cast(HumanInteraction, resolved.interaction)
        if interaction.request.subagent_origin is not None:
            return await self._continue_proxy(
                run, interaction, checkpoint, cursor, events, **managed,
            )
        projection = self.interaction_service.project_response(interaction)
        activation_id = f"act_{uuid.uuid4().hex}"
        begun = self.store.resume_waiting_run(
            lc.ResumeWaitingRun(
                run_id=run.run_id, expected_run_revision=run.revision,
                new_activation_id=activation_id, kind=lc.ActivationKind.RESUME,
                expected_checkpoint_sequence=checkpoint.sequence, now=self._now(),
            )
        )
        events.record(begun.events)
        return await self._activate(
            begun.run, cursor, events, kind="resume", activation_id=activation_id,
            projection=_runtime_interaction_projection(projection), **managed,
        )

    async def _continue_proxy(
        self, run: lc.RunRecord, proxy: HumanInteraction, checkpoint: lc.RunCheckpoint,
        cursor: rt.RuntimeCursor, events: _RunEventCollector, *, expired: bool = False,
        stop_receipt: CommandStopReceipt | None = None, **managed: Unpack[_Managed],
    ) -> lc.RunResult:
        """回答和到期共享父子交接，完成子任务后只检查父任务的取消和期限。"""
        controller = cast(HarnessSubagentController, self._subagent_controller)
        advance = controller.expire_proxy if expired else controller.resume_proxy
        with ExitStack() as control:
            span = control.enter_context(self._observe_run(
                run, operation="subagent_continue", tool_call=proxy.request.tool_call,
            ))
            if started := managed.get("activation_started"):
                started.set()
            try:
                outcome = await advance(parent_run=run, proxy=proxy)
            except asyncio.CancelledError:
                run = self._load_run_record(run.run_id)
                if run.cancellation_requested_at is None:
                    raise
                return cast(lc.RunResult, await self._settle_waiting_if_due(
                    run, proxy, now=self._now(), event_collector=events, stop_receipt=stop_receipt,
                ))
            run = self._load_run_record(run.run_id)
            if stopped := await self._check_proxy_stop(run, proxy, events, stop_receipt):
                return stopped
            return await self._complete_subagent_proxy(
                run, proxy, checkpoint, cursor, outcome, control, span, events, **managed,
            )

    async def _check_proxy_stop(
        self, run: lc.RunRecord, proxy: HumanInteraction, events: _RunEventCollector,
        receipt: CommandStopReceipt | None = None,
    ) -> lc.RunResult | None:
        if run.phase is lc.RunPhase.TERMINAL:
            await self._deliver_events(events.take_pending_events())
            return self._require_result(run.run_id)
        now = self._now()
        if self._stop_reason(run, now):
            return await self._settle_waiting_if_due(
                run, proxy, now=now, event_collector=events, stop_receipt=receipt,
            )
        return None

    async def _complete_subagent_proxy(
        self, parent_run: lc.RunRecord, proxy: HumanInteraction,
        parent_checkpoint: lc.RunCheckpoint,
        cursor: rt.RuntimeCursor, outcome: SubagentExecutionOutcome, control: ExitStack,
        control_span: Span, event_collector: _RunEventCollector, **managed: Unpack[_Managed],
    ) -> lc.RunResult:
        controller = cast(HarnessSubagentController, self._subagent_controller)
        adapter = _SubagentCommits(
            store=self.store, interaction_service=self.interaction_service, clock=self._now,
            publish_live_fact=self._publish_live_fact, event_collector=event_collector,
            workspace_root=self.runtime.environment.workspace_root,
            subagent_routes=controller.routes,
        )
        call = SubagentParentCall(parent_run.run_id, proxy.tool_call_id)
        if isinstance(outcome, ChildWaiting):
            rebound = adapter.rebind(
                parent_run=parent_run, call=call, replaced_proxy=proxy, waiting=outcome
            )
            observation = self.runtime.environment.observability
            observation.record_tool(control_span, proxy.request.tool_call.arguments)
            waiting_result = cast(lc.RunResult, rebound.result)
            interaction = cast(HumanInteraction, waiting_result.pending_interaction)
            observation.event(
                control_span,
                "iris.tool.decision",
                {
                    "gen_ai.tool.call.id": proxy.tool_call_id,
                    "gen_ai.tool.name": proxy.request.tool_call.tool_name,
                    "iris.tool.decision": "suspended",
                    "iris.interaction.id": interaction.interaction_id,
                    "iris.interaction.kind": interaction.request.prompt.kind.value,
                },
            )
            await self._deliver_events(event_collector.take_pending_events())
            return waiting_result
        result = await self.runtime.environment.tool_bridge._normalize_subagent_result(
            cursor.tool_calls[cursor.next_tool_index], outcome, session_id=parent_run.session_id,
            run_id=parent_run.run_id, agent_id=parent_run.agent_id,
            workspace_root=self.runtime.environment.workspace_root,
            permission_mode=self.runtime.environment.agent_config.permissions.writes,
        )
        observation = self.runtime.environment.observability
        observation.record_tool(control_span, proxy.request.tool_call.arguments, result)
        if result.is_error:
            observation.error(
                control_span, result.error.code if result.error is not None else "tool_error"
            )
        parent_run = self._load_run_record(parent_run.run_id)
        if stopped := await self._check_proxy_stop(parent_run, proxy, event_collector):
            return stopped
        cursor_after = _project_tool_result_cursor(cursor, result, read_state=cursor.read_state)
        resumed = adapter.finalize(
            parent_run=parent_run, parent_checkpoint=parent_checkpoint, call=call, proxy=proxy,
            result=result, cursor_after=cursor_after,
        )
        if cast(asyncio.Task[object], asyncio.current_task()).cancelling():
            raise asyncio.CancelledError
        policy = parent_run.options.runtime.tool_error_policy
        if result.is_error and policy is lc.ToolErrorPolicy.STOP:
            await self._settle_command(
                resumed.run, activation_id=cast(str, resumed.run.current_activation_id),
                stop_reason=lc.RunStopReason.FAILED, assistant_message=cursor.assistant_message,
                error=_tool_run_error(result), events=event_collector, call_id=proxy.tool_call_id,
            )
            return self._require_result(parent_run.run_id)
        self.runtime.environment.command_stop_slots.pop(
            (parent_run.run_id, proxy.tool_call_id), None
        )
        control.close()
        return await self._activate(
            resumed.run, cursor_after, event_collector, kind="resume",
            activation_id=cast(str, resumed.run.current_activation_id), **managed,
        )

    @recovery_mutation
    def request_cancel(self, run_id: str, *, reason: str | None = None) -> lc.RunSnapshot:
        """持久化首次 cancellation request，再 signal 当前进程 activation。"""
        message = "cancel requested" if reason is None else reason.strip()
        if not message:
            raise IrisRunStateError("cancellation reason 不能为空")
        run = self._load_run_record(self._required_id(run_id))
        if run.phase is lc.RunPhase.TERMINAL:
            return lc.snapshot_run(run)
        if self._closed:
            raise IrisRunStateError("runner 已关闭")
        active = self._active.get(run.run_id)
        if run.cancellation_requested_at is None:
            committed = self.store.request_cancellation(lc.RequestCancellation(
                run_id=run.run_id, expected_run_revision=run.revision,
                activation_id=run.current_activation_id,
                reason=message, now=self._now(),
            ))
            run = committed.run
            events = active.event_collector if active else self._event_collector()
            events.record(committed.events)
        # 取消事实落库后，只中断仍属于当前进程的那一代激活。
        if (active and run.phase is lc.RunPhase.ACTIVE
                and run.current_activation_id == active.activation_id):
            self._interrupt_active(active)
        if self._capture and run.terminal_session_message_count is not None:
            self._capture.request_capture(run.run_id, run.terminal_session_message_count)
        return lc.snapshot_run(run)

    @_with_maintenance_foreground
    async def cancel(
        self, run_id: str, *, reason: str | None = None, settlement_timeout: float | None = None,
    ) -> lc.RunResult:
        """请求取消、结算 linked child 并观察 durable settlement；观察超时不写 terminal。"""
        if settlement_timeout is not None and settlement_timeout <= 0:
            raise IrisRunStateError("settlement_timeout 必须大于 0")
        normalized = self._required_id(run_id)
        retried, cleanup_receipt = await self._retry_command_settlement(normalized)
        if retried is not None:
            return retried
        before = self._load_run_record(normalized)
        if self._capture is not None:
            await self._capture.register_run(before)
        snapshot = self.request_cancel(normalized, reason=reason)
        if snapshot.phase is lc.RunPhase.TERMINAL:
            await self._deliver_events(
                self.store.list_events(normalized, before.last_event_sequence)
            )
            return self._require_result(normalized)
        budget = asyncio.timeout(settlement_timeout)
        try:
            async with budget:
                await self._stop_children(normalized, "parent cancelled")
                current = self._load_run_record(normalized)
                if current.phase is lc.RunPhase.WAITING:
                    events = self._event_collector()
                    # request_cancel 已同步推送，仅补异步观察者。
                    events.record(
                        self.store.list_events(normalized, before.last_event_sequence), relay=False,
                    )
                    await self._settle_waiting_if_due(
                        current, self._pending_interaction(current), now=self._now(),
                        event_collector=events, stop_receipt=cleanup_receipt,
                    )
                elif (current.phase is lc.RunPhase.ACTIVE and normalized not in self._active
                      and (cleanup_receipt or self._has_link(normalized))):
                    await self._continue_run(
                        normalized, expected=current.current_activation_id,
                        stop_receipt=cleanup_receipt,
                    )
                return await self._observe_settlement(normalized)
        except TimeoutError as exc:
            if not budget.expired():
                raise
            raise IrisRunObservationTimeoutError(
                "等待 run cancellation settlement 超时", run_id=normalized
            ) from exc

    def _prepared_tools(self, run_id: str) -> Iterator[str]:
        if self._subagent_controller:
            for tool in self.store.list_tool_calls(run_id):
                if tool.phase is lc.ToolCallPhase.PREPARED:
                    yield tool.tool_call_id

    def _has_link(self, run_id: str) -> bool:
        return any(self.store.load_subagent_link(run_id, key)
                   for key in self._prepared_tools(run_id))

    async def _stop_children(self, run_id: str, reason: str) -> None:
        for key in self._prepared_tools(run_id):
            await self._subagent_controller.cancel_linked(
                parent_run_id=run_id, parent_tool_call_id=key, reason=reason,
            )

    async def recover(
        self, run_id: str, *, expected_activation_id: str | None = None,
    ) -> lc.RunResult:
        """按精确 activation fence 恢复；先完成本进程已有的清理结算。"""
        return await self._recover_managed(run_id, expected_activation_id=expected_activation_id)

    async def _recover_managed(
        self, run_id: str, *, expected_activation_id: str | None = None,
        **managed: Unpack[_Managed],
    ) -> lc.RunResult:
        return await self._continue_run(run_id, expected=expected_activation_id, **managed)

    @_with_maintenance_foreground
    async def _continue_run(
        self, run_id: str, *, expected: str | None = None,
        answer: tuple[str, HumanInteractionResponse] | None = None,
        stop_receipt: CommandStopReceipt | None = None, **managed: Unpack[_Managed],
    ) -> lc.RunResult:
        """准备资源跨越异步边界后重新读取持久状态，保留原始回答和接管标识。"""
        run_id = self._required_id(run_id)
        retried, receipt = await self._retry_command_settlement(run_id)
        if retried is not None:
            return retried
        receipt = receipt or stop_receipt
        while True:
            run = self._load_run_record(run_id)
            if self._capture:
                await self._capture.register_run(run)
            if answer:
                interaction = self._answered_interaction(run, answer[0])
                if interaction.status is InteractionStatus.CLOSED:
                    return self._closed_retry_result(run, interaction, answer[1])
            elif run.phase is lc.RunPhase.TERMINAL:
                return self._require_result(run_id)
            elif run.phase is lc.RunPhase.ACTIVE:
                fence = (expected or "").strip()
                if not fence:
                    raise IrisRunConflictError("active recovery 必须提供 expected_activation_id")
                if run.current_activation_id != fence:
                    raise IrisRunConflictError("activation fence 已变化", run_id=run_id)
                if run_id in self._active:
                    raise IrisRunStateError("当前进程仍拥有 live activation，不能 takeover")
                claims = [t.tool_call_id for t in self.store.list_tool_calls(run_id)
                          if t.phase is lc.ToolCallPhase.CLAIMED]
                # 未决 claim 接管后只清理，不能重新初始化工具或重放副作用。
                if not claims and not self._prepared:
                    await self.aprepare()
                    continue
                return await self._take_over(run, fence, claims, receipt, **managed)
            else:
                interaction = self._pending_interaction(run)

            now = self._now()
            settled = await self._settle_waiting_if_due(
                run, interaction, now=now, stop_receipt=receipt, **managed,
            )
            if settled is not None:
                return settled
            if answer is None and not (
                interaction.status is InteractionStatus.RESOLVED
                and interaction.request.tool_call.tool_name == "subagent"
            ):
                raise IrisRunStateError("waiting run 必须通过 resume 继续", run_id=run_id)
            if self._prepared:
                response = answer[1] if answer else interaction.response
                return await self._resume_waiting(run, interaction, response, now, **managed)
            await self.aprepare()

    async def _take_over(
        self, run: lc.RunRecord, fence: str, claims: list[str], receipt: CommandStopReceipt | None,
        **managed: Unpack[_Managed],
    ) -> lc.RunResult:
        """同一事务接管旧激活或提交已就绪的最终结果。"""
        checkpoint = self._checkpoint(run)
        cursor = None
        disposition = lc.RecoveryDisposition.OUTCOME_UNKNOWN
        if not claims:
            cursor = self._validate_recovery_checkpoint(run, checkpoint)
            ready = cursor.position == "outcome_ready"
            if ready and checkpoint.resumability is lc.CheckpointResumability.OUTCOME_READY:
                disposition = lc.RecoveryDisposition.FINALIZE
            elif not ready and checkpoint.resumability is lc.CheckpointResumability.SAFE:
                disposition = lc.RecoveryDisposition.RESUME
                self._validate_goal_execution_options(run)
            else:
                raise IrisRunRecoveryError("checkpoint resumability 与 cursor position 不匹配",
                                           run_id=run.run_id)
        final = disposition is lc.RecoveryDisposition.FINALIZE
        new_id = None if final else f"act_{uuid.uuid4().hex}"
        command = lc.RecoverActiveRun(
            run_id=run.run_id, expected_run_revision=run.revision, expected_activation_id=fence,
            expected_checkpoint_sequence=checkpoint.sequence, recovery_disposition=disposition,
            new_activation_id=new_id, now=self._now(),
        )
        events = self._event_collector(managed.get("durable_event_callback"))
        with self._observe_run(run, operation="finalize") if final else nullcontext():
            finished = self._hook_lifecycle.register_finished(
                self, run, stop_reason=lc.RunStopReason.COMPLETED, activation_id=fence,
            ) if final else None
            try:
                commit = self.store.recover_active_run(command)
            except BaseException:
                self._hook_lifecycle.withdraw_finished(finished)
                raise
            events.record(commit.events)
            if commit.run.phase is lc.RunPhase.TERMINAL:
                self._command_lifecycle.terminal(run.run_id)
                result = self._require_result(run.run_id)
                self._hook_lifecycle.publish_finished(finished, result)
                await self._hook_lifecycle.join_finished(run.run_id)
                await self._deliver_events(events.take_pending_events())
                return result
        reason = self._stop_reason(commit.run, self._now()) if receipt else None
        if claims or reason:
            return cast(lc.RunResult, await self._settle_command(
                commit.run, activation_id=new_id, events=events, receipt=receipt,
                stop_reason=lc.RunStopReason.OUTCOME_UNKNOWN if claims else reason,
                error=_unknown_tool_error(claims) if claims else None,
            ))
        return await self._activate(
            commit.run, cursor, events, kind="recover", activation_id=new_id, **managed,
        )

    @staticmethod
    def _stop_reason(run: lc.RunRecord, now: datetime) -> lc.RunStopReason | None:
        if run.cancellation_requested_at is not None:
            return lc.RunStopReason.CANCELLED
        deadline = run.options.limits.deadline_at
        if deadline is not None and now >= deadline:
            return lc.RunStopReason.DEADLINE_EXCEEDED
        return None

    def _stored_interaction_projection(
        self, run: lc.RunRecord, cursor: rt.RuntimeCursor,
    ) -> rt.RuntimeApprovedToolCall | ToolResult | None:
        """恢复当前工具已有的 HITL 回答；linked subagent 由 controller 继续。"""
        if cursor.position != "tool_batch":
            return None
        call = cursor.tool_calls[cursor.next_tool_index]
        if (
            call.name == "subagent"
            and self.store.load_subagent_link(run.run_id, call.id) is not None
        ):
            return None
        record = self.store.load_tool_call(run.run_id, call.id)
        if record is None or record.interaction_id is None:
            return None
        interaction = self.store.load_interaction(record.interaction_id)
        if (
            interaction is not None
            and interaction.status in {InteractionStatus.RESOLVED, InteractionStatus.CLOSED}
            and interaction.response is not None
        ):
            return _runtime_interaction_projection(
                self.interaction_service.project_response(interaction)
            )
        return None

    def _validate_recovery_checkpoint(
        self, run: lc.RunRecord, checkpoint: lc.RunCheckpoint,
    ) -> rt.RuntimeCursor:
        """交叉核对会话版本、步骤计数和当前激活，再解码持久游标。"""
        phase = run.phase
        session_revision = self.store.load_session_revision(run.session_id)
        if (
            checkpoint.run_id != run.run_id
            or checkpoint.sequence != run.checkpoint_sequence
            or (phase is lc.RunPhase.ACTIVE
                and checkpoint.activation_id != run.current_activation_id)
            or (phase is lc.RunPhase.WAITING
                and checkpoint.resumability is not lc.CheckpointResumability.SAFE)
            or checkpoint.session_revision != session_revision
            or checkpoint.model_steps_reserved != run.usage.model_steps_reserved
            or checkpoint.model_steps_committed != run.usage.model_steps_committed
        ):
            raise IrisRunRecoveryError(
                f"{phase} checkpoint 与 durable run/session facts 不匹配", run_id=run.run_id,
            )
        try:
            return rt.RuntimeCursor.model_validate(checkpoint.engine_cursor)
        except (TypeError, ValueError) as exc:
            raise IrisRunRecoveryError(
                f"{phase} checkpoint cursor 无法恢复", run_id=run.run_id,
            ) from exc

    def _claimed_call_ids(self, active: ActiveActivation) -> Iterator[str]:
        """仅枚举属于本次 activation 的未结算调用。"""
        for record in self.store.list_tool_calls(active.run_id):
            if record.phase is lc.ToolCallPhase.CLAIMED and (
                record.claim_activation_id == active.activation_id
            ):
                yield record.tool_call_id

    def _interrupt_active(self, active: ActiveActivation, *, deadline: bool = False) -> None:
        """先标记 signal；仅在尚无 durable claim 时中断 async operation。"""
        if deadline:
            active.signal.request_deadline()
        else:
            active.signal.requested = True
        # 已有 claim 说明工具 effect 可能正在发出，硬中断会让结果彻底不可证明；
        # 此时只留下 cooperative signal，让 runtime 自己走到可提交的边界。
        claimed = next(self._claimed_call_ids(active), None)
        task = active.task
        if claimed is not None or task is None or task.done():
            return
        # deadline timer 可能来自其它线程的 loop，取消必须切回 task 所属 loop 执行。
        task.get_loop().call_soon_threadsafe(task.cancel)

    async def _observe_settlement(self, run_id: str, *, terminal_only: bool = True) -> lc.RunResult:
        """优先等待本地 settlement，并以纯读取覆盖跨进程 run。"""
        interval = 0.05
        while True:
            result = self.store.load_result(run_id)
            if result and (not terminal_only or result.run.phase is lc.RunPhase.TERMINAL):
                return result
            pending = self._command_lifecycle.pending.get(run_id)
            if pending is not None and pending.attempt is not None:
                await asyncio.shield(pending.attempt)
                continue
            active = self._active.get(run_id)
            if active is None:
                await asyncio.sleep(interval)
                continue
            try:
                await asyncio.wait_for(active.settled.wait(), timeout=interval)
            except TimeoutError:
                pass

    def _validate_resume_checkpoint(
        self, run: lc.RunRecord, interaction: HumanInteraction, checkpoint: lc.RunCheckpoint,
    ) -> rt.RuntimeCursor:
        """在消费人工响应前验证 waiting checkpoint 的交叉事实。"""
        cursor = self._validate_recovery_checkpoint(run, checkpoint)
        if cursor.position != "tool_batch" or cursor.next_tool_index >= len(cursor.tool_calls):
            raise IrisRunRecoveryError(
                "waiting checkpoint cursor 不在可恢复 interaction 位置", run_id=run.run_id,
            )
        current_call = cursor.tool_calls[cursor.next_tool_index]
        subject = interaction.request.tool_call
        current_record = self.store.load_tool_call(run.run_id, subject.tool_call_id)
        if (
            cursor.step_index != interaction.step_index
            or current_call.id != subject.tool_call_id
            or current_call.name != subject.tool_name
            or current_record is None
            or current_record.step_index != interaction.step_index
            or current_record.tool_name != subject.tool_name
            or current_record.arguments != subject.arguments
            or current_record.fingerprint != subject.fingerprint
            or current_record.interaction_id != interaction.interaction_id
            or current_record.phase is not lc.ToolCallPhase.PREPARED
        ):
            raise IrisRunRecoveryError(
                "waiting checkpoint cursor 与 interaction subject 不匹配", run_id=run.run_id,
            )
        return cursor

    def _closed_retry_result(
        self, run: lc.RunRecord, interaction: HumanInteraction, response: HumanInteractionResponse,
    ) -> lc.RunResult:
        """把对已 closed interaction 的重复提交解释为幂等读取。"""
        if interaction.response is not None and interaction.response != response:
            raise HITLConflictError("interaction 已由不同 response 解决")
        result = self.store.load_result(run.run_id)
        if result is None:
            raise IrisRunStateError(
                "response 已提交但 run 仍 active；需要 recover", run_id=run.run_id,
            )
        return result

    async def _settle_waiting_if_due(
        self, run: lc.RunRecord, interaction: HumanInteraction, *, now: datetime,
        event_collector: _RunEventCollector | None = None,
        stop_receipt: CommandStopReceipt | None = None, **managed: Unpack[_Managed],
    ) -> lc.RunResult | None:
        """取消优先。交互与运行均到期时，按较早时间和到期责任方结算。"""
        reason = self._stop_reason(run, now)
        expiry = interaction.expires_at
        pending = interaction.status is InteractionStatus.PENDING
        expired = pending and expiry is not None and now >= expiry
        if reason is None and not expired:
            return None
        events = event_collector or self._event_collector(managed.get("durable_event_callback"))
        origin = interaction.request.subagent_origin
        child_owned = origin is not None and origin.expiry_owner in {
            SubagentExpiryOwner.CHILD_INTERACTION_EXPIRY,
            SubagentExpiryOwner.CHILD_EFFECTIVE_DEADLINE,
            SubagentExpiryOwner.OUTER_TOOL_TIMEOUT,
        }
        if child_owned and reason is None:
            needs_prepare = not self._prepared
            await self.aprepare()
            if needs_prepare:
                current = self._load_run_record(run.run_id)
                if current.phase is lc.RunPhase.TERMINAL:
                    return self._require_result(run.run_id)
                if (current.phase is not lc.RunPhase.WAITING
                        or current.pending_interaction_id != interaction.interaction_id):
                    raise IrisRunConflictError("MCP 准备期间 waiting identity 已变化")
                return await self._settle_waiting_if_due(
                    current, self._pending_interaction(current), now=self._now(),
                    event_collector=events, stop_receipt=stop_receipt, **managed,
                )
            checkpoint = self._checkpoint(run)
            cursor = self._validate_resume_checkpoint(run, interaction, checkpoint)
            return await self._continue_proxy(
                run, interaction, checkpoint, cursor, events, expired=True,
                stop_receipt=stop_receipt, **managed,
            )
        deadline = run.options.limits.deadline_at
        if (expired and expiry is not None and not child_owned
                and reason is not lc.RunStopReason.CANCELLED
                and (deadline is None or expiry < deadline)):
            reason = lc.RunStopReason.INTERACTION_EXPIRED
        if started := managed.get("activation_started"):
            started.set()
        return await self._settle_command(
            run, activation_id=None, stop_reason=reason, interaction_close_reason=reason.value,
            events=events, receipt=stop_receipt,
        )

    def _pending_interaction(self, run: lc.RunRecord) -> HumanInteraction:
        interaction = self.store.load_interaction(run.pending_interaction_id or "")
        if interaction is None:
            raise IrisRunRecoveryError("waiting run 缺少 durable interaction", run_id=run.run_id)
        return interaction

    def _checkpoint(self, run: lc.RunRecord) -> lc.RunCheckpoint:
        checkpoint = self.store.load_checkpoint(run.run_id)
        if checkpoint is None:
            raise IrisRunRecoveryError(f"{run.phase.value} run 缺少 durable checkpoint",
                                       run_id=run.run_id)
        return checkpoint

    def _load_run_record(self, run_id: str, *, raw_id: str | None = None) -> lc.RunRecord:
        """点查必须存在的 Run，公开查询保留调用方传入的原始标识。"""
        record = self.store.load_run(run_id)
        if record is None:
            raise IrisRunNotFoundError("run 不存在", run_id=raw_id or run_id)
        return record

    def get_run(self, run_id: str) -> lc.RunSnapshot:
        """读取一个 logical run 的 durable snapshot。"""
        return lc.snapshot_run(self._load_run_record(self._required_id(run_id), raw_id=run_id))

    def list_sessions(
        self, *, after: history.SessionCursor | None = None, limit: int = 50,
    ) -> history.SessionPage:
        """委托 exact store 分页发现根会话，不创建草稿或运行。"""
        return self.store.list_sessions(after=after, limit=limit)

    def list_runs(
        self, session_id: str, *, after: history.RunCursor | None = None, limit: int = 50
    ) -> history.RunPage:
        """查询会话的全部 phase，分页约束由 store 校验。"""
        key = self._required_id(session_id, "session_id")
        return self.store.list_runs(key, after=after, limit=limit)

    def list_child_runs(
        self, parent_run_id: str, *, after: history.RunCursor | None = None, limit: int = 50
    ) -> history.ChildRunPage:
        """读取直接 child 及持久父工具关系。"""
        return self.store.list_child_runs(
            self._required_id(parent_run_id), after=after, limit=limit
        )

    def read_session_messages(
        self, session_id: str, *, start: int, limit: int
    ) -> history.SessionMessagePage:
        """按原始消息位置读取有限页，分页约束只在 store 校验。"""
        return self.store.read_session_messages(
            self._required_id(session_id, "session_id"), start=start, limit=limit
        )

    def get_session_lane(self, session_id: str) -> lc.RunSnapshot | None:
        """读取当前非终态 owner，不执行恢复。"""
        run_id = self.store.load_session_lane(self._required_id(session_id, "session_id"))
        return self.get_run(run_id) if run_id is not None else None

    def get_run_lineage(self, run_id: str) -> history.RunLineage | None:
        """从持久父关系读取 lineage；root 返回 None，不维护并行目录。"""
        child = self.get_run(run_id)
        link = self.store.load_parent_link(child.run_id)
        if link is None:
            return None
        root = self.get_run(link.parent_run_id)
        ancestor = self.store.load_parent_link(root.run_id)
        while ancestor is not None:
            root = self.get_run(ancestor.parent_run_id)
            ancestor = self.store.load_parent_link(root.run_id)
        return history.RunLineage(
            root.session_id, root.run_id, link.parent_run_id, link.parent_tool_call_id,
            child.run_id, child.session_id, link.agent_selector,
        )

    def get_run_control(self, run_id: str) -> lc.RunControlSnapshot:
        """读取 run 的窄控制快照，不加载完整请求、选项和模型输出。"""
        control = self.store.load_run_control(self._required_id(run_id))
        if control is None:
            raise IrisRunNotFoundError("run 不存在", run_id=run_id)
        return control

    def get_session(self, session_id: str) -> lc.SessionSnapshot:
        """读取 exact runner store 中的 session durable snapshot。"""
        normalized = self._required_id(session_id, "session_id")
        return self.store.load_session(normalized)

    async def get_todo(self, session_id: str) -> TodoSnapshot:
        """读取当前工作区的会话 Todo 文件，不创建会话或启动执行。"""
        normalized = self._required_id(session_id, "session_id")
        environment = self.runtime.environment
        if not environment.agent_config.todo.enabled:
            raise IrisTodoError("Todo 未启用，请设置 todo.enabled: true")
        return await read_todo(environment.workspace_root, normalized)

    def get_result(self, run_id: str) -> lc.RunResult | None:
        """读取 waiting/terminal durable result；active run 返回 ``None``。"""
        normalized = self._required_id(run_id)
        self._load_run_record(normalized, raw_id=run_id)
        return self.store.load_result(normalized)

    def list_tool_calls(self, run_id: str) -> list[lc.RunToolCallRecord]:
        """读取一个已存在 logical run 的全部 durable tool calls。"""
        run = self.get_run(run_id)
        return self.store.list_tool_calls(run.run_id)

    def list_events(
        self, run_id: str, after_sequence: int = 0, *, limit: int | None = None,
    ) -> list[lc.RunEvent]:
        """读取 sequence 严格大于游标的 durable events。"""
        return self.store.list_events(self._required_id(run_id), after_sequence, limit=limit)

    @contextmanager
    def _observe_run(
        self, run: lc.RunRecord, *, activation_id: str | None = None, operation: str | None = None,
        tool_call: ToolCallSnapshot | None = None,
    ) -> Iterator[Span]:
        """记录本次真实驱动区间；观测读取失败不参与业务结算。"""
        observation = self.runtime.environment.observability
        if not observation.enabled:
            yield INVALID_SPAN
            return
        attributes: dict[str, AttributeValue] = {
            "iris.lifecycle.source_id": self.store.source_id,
            "iris.run.id": run.run_id,
            "gen_ai.conversation.id": run.session_id,
            "gen_ai.agent.name": run.agent_id,
        }
        association = observation.association()
        for name in ("iris.parent.run_id", "iris.parent.tool_call_id"):
            if name in association:
                attributes[name] = association[name]
        if activation_id is not None:
            attributes["iris.activation.id"] = activation_id
        if operation is not None:
            attributes["iris.control.operation"] = operation
        if tool_call is not None:
            attributes["gen_ai.tool.call.id"] = tool_call.tool_call_id
            attributes["gen_ai.tool.name"] = tool_call.tool_name
        if self._goal_service is not None:
            try:
                binding = self._goal_service.store.get_goal_run(run.run_id)
                if binding is not None:
                    attributes["iris.goal.id"] = binding.goal_id
            except Exception:
                logger.exception("观测 Goal 关联读取失败")
        name = "iris.run.control" if operation is not None else f"invoke_agent {run.agent_id}"
        with (
            observation.bind(attributes, replace=True),
            observation.scope(
                name,
                attributes={"gen_ai.operation.name": "invoke_agent"} if operation is None else None,
            ) as span,
        ):
            outcome = "returned"
            try:
                yield span
            except (asyncio.CancelledError, IrisCancellationRequestedError):
                outcome = "cancelled"
                raise
            except BaseException:
                outcome = "failed"
                raise
            finally:
                observation.attributes(span, {"iris.driver.outcome": outcome})
                try:
                    current = self.store.load_run(run.run_id)
                    if current is not None:
                        observation.attributes(
                            span,
                            {"iris.run.status": (current.stop_reason or current.phase).value},
                        )
                        if current.stop_reason in {
                            lc.RunStopReason.FAILED,
                            lc.RunStopReason.OUTCOME_UNKNOWN,
                        }:
                            observation.error(span, current.error.message)
                except Exception:
                    logger.exception("观测 Run 结果读取失败")

    def _observe_command_attempt(
        self, pending: PendingSettlement,
    ) -> AbstractContextManager[Span | None]:
        observation = self.runtime.environment.observability
        association = observation.association()
        in_control = (association.get("iris.run.id") == pending.run_id
                      and "iris.control.operation" in association)
        if not observation.enabled or pending.run_id in self._active or in_control:
            return nullcontext()
        try:
            run = self.store.load_run(pending.run_id)
        except Exception:
            logger.exception("观测控制关联读取失败")
            return nullcontext()
        if run is None:
            return nullcontext()
        operation = {
            lc.RunStopReason.CANCELLED: "cancel",
            lc.RunStopReason.DEADLINE_EXCEEDED: "deadline",
        }.get(pending.stop_reason, "finalize")
        return self._observe_run(run, activation_id=pending.activation_id, operation=operation)

    async def _run_activation(
        self, active: ActiveActivation, *, activation: rt.RuntimeActivationInput,
        port: StoreRuntimeCommitPort,
    ) -> lc.RunResult:
        """驱动一次 engine activation，并保证退出前形成 durable result。"""
        with self._observe_run(port.run, activation_id=active.activation_id):
            try:
                deadline = port.run.options.limits.deadline_at
                if deadline is not None and self._now() >= deadline:
                    await self._settle_command(
                        port.run, activation_id=active.activation_id,
                        stop_reason=lc.RunStopReason.DEADLINE_EXCEEDED,
                        events=active.event_collector,
                    )
                    return self._require_result(active.run_id)
                self._command_lifecycle.register_deadline(port.run, self._command_target)
                active.task = asyncio.create_task(self._run_engine(active, activation, port))
                start_control: HookControl | None = None
                try:
                    engine_result = await active.task
                    if isinstance(engine_result, HookControl):
                        start_control = engine_result
                        await self._settle_start_control(active, engine_result, port)
                    else:
                        await self._settle_engine_result(active, engine_result, port)
                except asyncio.CancelledError:
                    # 终态已提交时，结束处理由共享 owner 收口，不能再创建第二份结算。
                    if self.get_run(active.run_id).phase is lc.RunPhase.TERMINAL:
                        await self._hook_lifecycle.cancel_run(active.run_id)
                        raise
                    # 未经 signal 的取消来自外部调用方，不能被解释为 run 的 cancellation。
                    if not active.signal.requested:
                        slots = self.runtime.environment.command_stop_slots
                        if start_control:
                            call_id, slot = start_control.call_id, start_control.stop_slot
                        else:
                            call_id, slot = next((
                                (key, entry) for (owner, key), entry in slots.items()
                                if owner == active.run_id and entry.cleanup_error
                            ), (None, None))
                        await wait_for_cleanup(asyncio.create_task(self._settle_command(
                            port.run, activation_id=active.activation_id, stop_reason=None,
                            events=active.event_collector, call_id=call_id,
                            receipt=slot.receipt if slot else None,
                            initial_cleanup_error=slot.cleanup_error if slot else None,
                        )))
                        raise
                    await self._finish_interruption(active)
                except IrisCommandCleanupError as exc:
                    if active.run_id not in self._command_lifecycle.pending:
                        await self._finish_interruption(active, exc)
                    raise
                except (
                    IrisRunConflictError, IrisRunNotFoundError, IrisRunPersistenceError,
                    IrisRunRecoveryError, IrisRunStateError,
                ):
                    # lifecycle 一致性错误说明 durable 事实已不可信，不再尝试写入 terminal。
                    raise
                except Exception as exc:
                    await self._finish_interruption(active, exc)
            finally:
                # 先 revoke 再释放资源，阻止迟到的 child 继续写入本 activation 的事实。
                port.revoke()
                try:
                    await self._settle_live_resources(active)
                finally:
                    # 只有仍属于自己的注册项才可摘除，避免误删已换代 activation。
                    current = self._active.get(active.run_id)
                    if current is active:
                        self._active.pop(active.run_id, None)
                    active.settled.set()
                await self._deliver_events(active.event_collector.take_pending_events())
            return self._require_result(active.run_id)

    async def _run_engine(
        self, active: ActiveActivation, activation: rt.RuntimeActivationInput,
        port: StoreRuntimeCommitPort,
    ) -> rt.RuntimeActivationResult | HookControl:
        """在同一个受取消管理的任务内完成 START，再进入 inner engine。"""
        if activation.kind == "start":
            control = await run_started(self, active, activation)
            if control is not None:
                return control
        return await self.runtime.execute(
            activation, commits=port, cancellation=active.signal, steering=active.steering,
            stream_sink=self._stream_sink,
        )

    async def _settle_start_control(
        self, active: ActiveActivation, control: HookControl, port: StoreRuntimeCommitPort,
    ) -> None:
        """直接结算首模型前的控制事实，不制造 engine cursor 或工具 claim。"""
        slot = control.stop_slot
        unknown = control.unknown_error
        if unknown is not None:
            reason = lc.RunStopReason.OUTCOME_UNKNOWN
            error = _normalize_run_error(unknown)
        elif control.origin == "task_cancelled" and not active.signal.requested:
            raise control.error
        elif active.signal.deadline_requested:
            reason, error = lc.RunStopReason.DEADLINE_EXCEEDED, None
        elif active.signal.requested or control.origin in {
            "run_cancelled",
            "environment_interrupted",
        }:
            reason, error = lc.RunStopReason.CANCELLED, None
        else:
            reason = lc.RunStopReason.FAILED
            error = _normalize_run_error(cast(Exception, control.error))
        await self._settle_command(
            port.run, activation_id=active.activation_id, stop_reason=reason, error=error,
            events=active.event_collector, receipt=slot.receipt if slot is not None else None,
            call_id=control.call_id,
            initial_cleanup_error=slot.cleanup_error if slot is not None else None,
        )

    async def _finish_interruption(
        self, active: ActiveActivation, failure: Exception | None = None,
        result: rt.RuntimeActivationResult | None = None,
    ) -> None:
        """取消、到期和意外异常共享未结算 claim 的处理规则。"""
        run = self._load_run_record(active.run_id)
        if failure and run.phase is not lc.RunPhase.ACTIVE:
            raise failure
        if run.phase is lc.RunPhase.TERMINAL:
            return
        cause = (str(failure) or type(failure).__name__) if failure else None
        claims = list(self._claimed_call_ids(active))
        error = None
        if claims:
            reason, error = lc.RunStopReason.OUTCOME_UNKNOWN, _unknown_tool_error(claims, cause)
        elif cause:
            reason = lc.RunStopReason.FAILED
            error = lc.RunErrorInfo(code="RUNTIME_ERROR", source="runtime", message=cause)
        else:
            reason = (lc.RunStopReason.DEADLINE_EXCEEDED if active.signal.deadline_requested
                      else lc.RunStopReason.CANCELLED)
        cleanup = failure if isinstance(failure, IrisCommandCleanupError) else None
        await self._settle_command(
            run, activation_id=active.activation_id, stop_reason=reason, error=error,
            events=active.event_collector, receipt=result.stop_receipt if result else None,
            model_failure_usage=result.model_failure_usage if result else None,
            call_id=result.stop_call_id if result else None,
            initial_cleanup_error=result.cleanup_error if result else cleanup,
        )

    async def _settle_engine_result(
        self, active: ActiveActivation, result: rt.RuntimeActivationResult,
        port: StoreRuntimeCommitPort,
    ) -> None:
        """校验 engine outcome 与 durable 事实一致后结算 run。"""
        current = self.store.load_run(active.run_id)
        if current is None:
            raise IrisRunNotFoundError("run 在 activation 期间消失", run_id=active.run_id)
        # engine 的最终 cursor 必须已经落库，否则说明有 commit 丢失或被其它 activation 覆盖。
        checkpoint = self.store.load_checkpoint(active.run_id)
        if port.cursor != result.cursor or checkpoint != port.checkpoint:
            raise IrisRunConflictError("engine outcome cursor 与 durable checkpoint 不匹配")
        if current.phase is lc.RunPhase.TERMINAL:
            return
        # 挂起由 commit port 在 suspend 事务中完成，runner 只做一致性确认。
        if result.outcome is rt.RuntimeActivationOutcome.SUSPENDED:
            if current.phase is not lc.RunPhase.WAITING:
                raise IrisRunStateError("suspended engine outcome 缺少 durable waiting state")
            return
        if current.phase is not lc.RunPhase.ACTIVE:
            raise IrisRunStateError("non-suspended engine outcome 遇到非 active run")
        # 失败先于 timer 获得调度时，仍以同一 Clock 的 absolute deadline 确认到期原因。
        outcome = result.outcome
        if outcome is rt.RuntimeActivationOutcome.FAILED:
            deadline_at = current.options.limits.deadline_at
            if deadline_at is not None and self._now() >= deadline_at:
                active.signal.request_deadline()
        if active.signal.deadline_requested and outcome in {
            rt.RuntimeActivationOutcome.CANCELLED,
            rt.RuntimeActivationOutcome.FAILED,
        }:
            await self._finish_interruption(active, result=result)
            return
        stop_reason = lc.RunStopReason(outcome.value)
        await self._settle_command(
            current, activation_id=active.activation_id, stop_reason=stop_reason,
            assistant_message=result.assistant_message, error=result.error,
            model_failure_usage=result.model_failure_usage, events=active.event_collector,
            receipt=result.stop_receipt, call_id=result.stop_call_id,
            initial_cleanup_error=result.cleanup_error,
        )

    async def _retry_command_settlement(
        self, run_id: str
    ) -> tuple[lc.RunResult | None, CommandStopReceipt | None]:
        """业务分派之前只重试既有清理，不改写原原因。"""
        if self._closed:
            run = self.store.load_run(run_id)
            if run is not None and run.phase is lc.RunPhase.TERMINAL:
                return None, None
            raise IrisRunStateError("runner 已关闭")
        pending = self._command_lifecycle.pending.get(run_id)
        if pending is None:
            return None, None
        result = await self._command_lifecycle.join(pending)
        return result, pending.receipt if pending.stop_reason is None else None

    async def _settle_command(
        self, run: lc.RunRecord, *, activation_id: str | None, stop_reason: lc.RunStopReason | None,
        events: _RunEventCollector, error: lc.RunErrorInfo | None = None,
        model_failure_usage: lc.TokenUsage | None = None, assistant_message: Msg | None = None,
        interaction_close_reason: str | None = None, receipt: CommandStopReceipt | None = None,
        call_id: str | None = None, initial_cleanup_error: IrisCommandCleanupError | None = None,
    ) -> lc.RunResult | None:
        """在任何清理 await 前保存结算意图，并加入唯一 attempt。"""
        lifecycle = self._command_lifecycle
        pending = lifecycle.pending.get(run.run_id)
        if pending is None:
            pending = PendingSettlement(
                target=self._command_target, run_id=run.run_id, activation_id=activation_id,
                stop_reason=stop_reason, error=error, model_failure_usage=model_failure_usage,
                assistant_message=assistant_message,
                interaction_close_reason=interaction_close_reason, events=events, receipt=receipt,
                call_id=call_id, initial_error=initial_cleanup_error,
            )
            lifecycle.pending[run.run_id] = pending
        try:
            return await lifecycle.join(pending)
        except asyncio.CancelledError:
            # attempt 的 shield 不延长实际调用者已明确取消的结束处理。
            await self._hook_lifecycle.cancel_run(run.run_id)
            raise

    async def _perform_command_settlement(self, pending: PendingSettlement) -> lc.RunResult | None:
        """单个 attempt 独占 child-first、排空和终态提交。"""
        run = self._load_run_record(pending.run_id)
        # 操作边界只确认本次结算的 ownership，不重新校验可信配置或历史。
        if run.phase is lc.RunPhase.ACTIVE and run.current_activation_id != pending.activation_id:
            raise IrisRunConflictError("清理结算的 activation fence 已变化", run_id=run.run_id)
        await self._stop_children(run.run_id, "parent execution finished")
        slots = self.runtime.environment.command_stop_slots
        if pending.receipt is None:
            for (owner_run, call_id), slot in slots.items():
                if owner_run == run.run_id and slot.receipt is not None:
                    pending.receipt = slot.receipt
                    pending.call_id = call_id
                    break
        binding = self.runtime.environment.command_binding
        if pending.stop_reason is not lc.RunStopReason.COMPLETED and binding is not None:
            if pending.receipt is None:
                operation = binding.service.stop(CommandScope(run.run_id, run.session_id))
                pending.receipt = await operation.wait_drained()
            else:
                await binding.service.wait_drained(pending.receipt)
        result: lc.RunResult | None = None
        finished = None
        if pending.stop_reason is not None:
            current = self._load_run_record(run.run_id)
            if current.phase is not lc.RunPhase.TERMINAL:
                finished = self._hook_lifecycle.register_finished(
                    self, current, stop_reason=pending.stop_reason,
                    activation_id=pending.activation_id,
                )
            try:
                committed = self.store.finish_run(
                    lc.FinishRun(
                        run_id=run.run_id, expected_run_revision=current.revision,
                        activation_id=pending.activation_id, stop_reason=pending.stop_reason,
                        error=pending.error, model_failure_usage=pending.model_failure_usage,
                        assistant_message=pending.assistant_message,
                        interaction_close_reason=pending.interaction_close_reason, now=self._now(),
                    )
                )
            except BaseException:
                self._hook_lifecycle.withdraw_finished(finished)
                raise
            pending.events.record(committed.events)
            result = committed.result
            self._command_lifecycle.terminal(run.run_id)
            if pending.receipt is not None and self is not self._command_lifecycle.root:
                self._command_lifecycle.settled_receipts[run.run_id] = pending.receipt
        for key in tuple(slots):
            if key[0] == run.run_id:
                del slots[key]
        self._command_lifecycle.pending.pop(run.run_id)
        if result is not None:
            self._hook_lifecycle.publish_finished(finished, result)
            await self._hook_lifecycle.join_finished(run.run_id)
        await self._deliver_events(pending.events.take_pending_events())
        return result

    async def _command_deadline_due(self, run_id: str) -> None:
        """timer 只影响目标 run，WAITING 也有异步结算 owner。"""
        active = self._active.get(run_id)
        if active is not None:
            self._interrupt_active(active, deadline=True)
            return
        run = self._load_run_record(run_id)
        if run.phase is lc.RunPhase.WAITING:
            interaction = self._pending_interaction(run)
            await self._settle_waiting_if_due(run, interaction, now=self._now())

    async def _settle_live_resources(self, active: ActiveActivation) -> None:
        """释放 activation 资源；run timer 由 root 另行管理。"""
        active.task = None

    async def _deliver_events(self, events: list[lc.RunEvent]) -> None:
        """按 sequence 有序、去重地把 durable events 投递给全部 observer。"""
        if not events or not self.observers:
            return
        with self.runtime.environment.observability.scope("iris.observer.delivery") as span:
            by_run: dict[str, dict[int, lc.RunEvent]] = {}
            for event in events:
                by_run.setdefault(event.run_id, {}).setdefault(event.sequence, event)
            ordered = [e for group in by_run.values() for _, e in sorted(group.items())]

            async def deliver(observer: RunEventObserver, lock: asyncio.Lock) -> None:
                async with lock:
                    for event in ordered:
                        try:
                            await asyncio.wait_for(observer.on_event(event),
                                                   self.observer_event_timeout_s)
                        except Exception as exc:
                            self.runtime.environment.observability.error(span, exc)
                            timeout = isinstance(exc, TimeoutError)
                            logger.warning(
                                "observer event 超时" if timeout else "run event observer 处理失败",
                                extra={"observer": type(observer).__qualname__,
                                       "run_id": event.run_id, "sequence": event.sequence,
                                       "timeout_s": self.observer_event_timeout_s},
                                exc_info=not timeout,
                            )

            lanes = zip(self.observers, self._observer_locks, strict=True)
            await asyncio.gather(*(deliver(observer, lock) for observer, lock in lanes))

    def _register(self, active: ActiveActivation, current_activation_id: str | None) -> None:
        """在 fence 校验通过后把 activation 登记为本进程 owner。"""
        if current_activation_id != active.activation_id:
            raise IrisRunConflictError("active map registration fence 不匹配")
        if active.run_id in self._active:
            raise IrisRunConflictError("run 已存在 process-local active activation")
        self._active[active.run_id] = active

    def _require_result(self, run_id: str) -> lc.RunResult:
        """读取 settlement 后必然存在的 durable result。"""
        result = self.store.load_result(run_id)
        if result is None:
            raise IrisRunStateError("activation settlement 后缺少 durable result", run_id=run_id)
        return result

    def _now(self) -> datetime:
        """返回归一化到 UTC 的当前时间。"""
        now = self.clock.now()
        if now.tzinfo is None or now.utcoffset() is None:
            raise IrisRunStateError("runner clock 必须返回 aware datetime")
        return now.astimezone(UTC)

    @staticmethod
    def _required_id(run_id: str, name: str = "run_id") -> str:
        """规范化并校验非空 id。"""
        normalized = run_id.strip()
        if not normalized:
            raise IrisRunStateError(f"{name} 不能为空")
        return normalized

    def _event_collector(
        self, durable_event_callback: Callable[[lc.RunEvent], None] | None = None,
    ) -> _RunEventCollector:
        """构造一次事件收集 owner，绑定 managed callback 与 live publisher。"""
        def relay(event: lc.RunEvent) -> None:
            try:
                if durable_event_callback is not None:
                    durable_event_callback(event)
            finally:
                self._notify_session_fact(event)
                self._publish_live_fact(event)
        return _RunEventCollector(relay)

    def _publish_live_fact(self, fact: LiveFact) -> None:
        """Best-effort 发布 runner fact，不影响 runtime 或 durable settlement。"""
        from .streaming import LineagedLiveFact
        publisher = self._live_publisher
        if publisher is None:
            return
        try:
            if isinstance(fact, CommandCleanupFailed):
                lineage = self.get_run_lineage(fact.run_id)
                if lineage is not None:
                    fact = LineagedLiveFact(fact, lineage)
            publisher.publish(fact)
        except Exception:
            logger.exception("live publisher 投递 %s 失败", type(fact).__name__)

def _unknown_tool_error(claims: list[str], cause: str | None = None) -> lc.RunErrorInfo:
    details: dict[str, Any] = {"tool_call_ids": claims}
    if cause:
        details["cause"] = cause
    return lc.RunErrorInfo(code="TOOL_OUTCOME_UNKNOWN", source="tool", details=details,
                        message="工具 claim 尚未结算，不能重放")


def _runtime_interaction_projection(
    projection: ApprovedToolCall | ToolResult,
) -> rt.RuntimeApprovedToolCall | ToolResult:
    """将 HITL 批准投影到 runtime 当前契约，工具结果直接复用。"""
    if isinstance(projection, ApprovedToolCall):
        return rt.RuntimeApprovedToolCall.model_construct(
            interaction_id=projection.interaction_id, tool_call_id=projection.tool_call_id,
            tool_name=projection.tool_name, fingerprint=projection.fingerprint,
        )
    return projection

def _build_lifecycle_store(config: AgentConfig, *, config_path: Path | None) -> lc.LifecycleStore:
    """按 session 配置选择 harness-owned lifecycle store。"""
    if config.session.backend == "none":
        return InMemoryLifecycleStore()
    base_dir = Path.cwd() if config_path is None else Path(config_path).parent
    path = Path(config.session.path or ".iris/session.db")
    if not path.is_absolute():
        path = base_dir / path
    return SQLiteStore(path.resolve())

__all__ = ["AgentRunner", "Clock"]
