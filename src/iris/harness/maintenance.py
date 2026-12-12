"""宿主管理空闲计时；Memory 与 Evolution 独立持锁和排空。"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from filelock import FileLock, Timeout

from ..agents import AgentConfig, parse_agent_config
from ..evolution import models as ev
from ..evolution.materials import EvolutionMaterialStore
from ..evolution.revision import ConfigTarget, PromptTarget
from ..evolution.service import EvolutionService, project_skill_prompt_description
from ..exceptions import IrisConfigError, IrisRunStateError
from ..lifecycle import LifecycleStore, RunPhase
from ..memory import MemoryService, generation_prompt_descriptions, overview_prompt_description
from ..memory import generation_models as mem
from ..observability.service import Observability
from ..prompts import PromptSource
from ..providers import CompletionProvider
from ..runtime import compaction_prompt_descriptions
from ..skill import resolve_skills_root
from ..utils.generation_worker import GenerationWorker, generation_worker
from ._command_lifecycle import retrieve_exception, wait_for_cleanup

if TYPE_CHECKING:
    from .streaming import LivePublisher

logger = logging.getLogger(__name__)
type MaintenanceState = Literal[
    "idle", "waiting_for_idle", "waiting_for_materials", "waiting_for_foreground",
    "waiting_for_lock", "running", "closing",
]

@dataclass(frozen=True, slots=True)
class ResourceMaintenanceView:
    """一个 Memory 或 Evolution 资源的当前调度事实。"""
    resource_ref: str
    state: MaintenanceState
    pending_request_id: str | None = None
    cycle_id: str | None = None
    next_eligible_at: datetime | None = None
    last_result_ref: str | None = None
    pending_new_runs: int = 0
    min_pending_runs: int = 10

@dataclass(frozen=True, slots=True)
class MaintenanceSnapshot:
    """同一协调器的完整资源投影。"""
    coordinator_id: str
    revision: int
    foreground_count: int
    resources: tuple[ResourceMaintenanceView, ...] = ()

@dataclass(frozen=True, slots=True)
class MaintenanceChanged:
    """一个资源的调度变更。"""
    coordinator_id: str
    revision: int
    foreground_count: int
    resource: ResourceMaintenanceView

@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryMaintenanceBinding:
    """宿主选定的记忆资源与服务。"""
    service: MemoryService
    database_path: Path
    namespace: str

@dataclass(frozen=True, slots=True, kw_only=True)
class ProjectEvolutionBinding:
    """宿主选定的项目与经验服务。"""
    workspace_root: Path
    service: EvolutionService

_FIELD_DESCRIPTIONS = {
    "context_policy.preserve_recent_tool_groups": "近期工具组保留数；context policy 开启时生效。",
    "context_policy.old_result_preview_chars": "旧结果预览字符数；context policy 开启时生效。",
    "compaction.input_budget_tokens": "请求输入额度，已扣除输出预留；不能超出模型能力。",
    "compaction.keep_recent_ratio": "近期原文相对输入额度的软保留比例。",
    "compaction.summary_ratio": "摘要输出上限相对输入额度的比例。",
    "todo.enabled": "是否投影会话 Todo；开启要求 context_policy.enabled，不能代改其它字段。",
    "system": "只修改已采用简单模式的非空文本，不切换外部 context 模式。",
}

def _config_descriptions(config: AgentConfig) -> dict[str, str]:
    """字段解释与实际模型 JSON Schema 一起交给候选，不复制数值约束。"""
    schema = AgentConfig.model_json_schema()
    descriptions: dict[str, str] = {}
    for name in config.evolution.config_targets:
        section, *fields = name.split(".")
        field_schema = schema["properties"][section]
        if fields:
            definition = field_schema["$ref"].rsplit("/", 1)[1]
            field_schema = schema["$defs"][definition]["properties"][fields[0]]
        descriptions[name] = (
            f"{_FIELD_DESCRIPTIONS[name]}\n配置字段 schema："
            f"{json.dumps(field_schema, ensure_ascii=False)}"
        )
    return descriptions

def build_project_evolution_binding(
    config: AgentConfig, *, workspace_root: Path, prompt_source: PromptSource,
    provider: CompletionProvider, config_path: Path | None = None,
    observability: Observability | None = None,
) -> ProjectEvolutionBinding | None:
    """按主配置构造项目学习服务，服务的生命周期由宿主管理。"""
    evolution = config.evolution
    if not evolution.enabled:
        return None
    descriptions = {
        **generation_prompt_descriptions(),
        "memory_overview": overview_prompt_description(),
        **compaction_prompt_descriptions(),
        "project_skill_update": project_skill_prompt_description(),
    }
    prompt_targets = tuple(
        PromptTarget(name, *descriptions[name]) for name in evolution.prompt_targets
    )
    config_target = None
    if evolution.config_targets:
        if config_path is None:
            raise IrisConfigError("开放 config_targets 需要显式 config_path")
        path = config_path.resolve()

        def validate(raw: dict[str, Any]) -> None:
            parse_agent_config(raw, config_path=path)

        config_target = ConfigTarget(path, validate, _config_descriptions(config))
    skills = resolve_skills_root(config.skills.root, workspace_root=workspace_root)
    service = EvolutionService(
        workspace_root=workspace_root, skill_path=skills / "project-experience" / "SKILL.md",
        store=EvolutionMaterialStore(workspace_root), provider=provider,
        model=config.model.name, config=evolution, prompt_source=prompt_source,
        prompt_targets=prompt_targets, config_target=config_target, observability=observability,
    )
    return ProjectEvolutionBinding(workspace_root=workspace_root, service=service)

type _Binding = MemoryMaintenanceBinding | ProjectEvolutionBinding
type _Result = mem.MemoryCycleResult | ev.EvolutionResult
type _Source = mem.MemorySource | ev.EvolutionSource
type _Keys = frozenset[tuple[str, str]]
type _Waiter = tuple[asyncio.Future[ev.EvolutionResult], ev.EvolutionSession | None]

def _future[T]() -> asyncio.Future[T]:
    """取消等待者不取消共享请求，最后一位等待者离开后也回收异常。"""
    future: asyncio.Future[T] = asyncio.get_running_loop().create_future()
    future.add_done_callback(retrieve_exception)
    return future

@dataclass(slots=True)
class _Resource:
    """单个实际资源的待办与调度状态。"""
    binding: _Binding
    lock_path: Path
    ref: str
    attachments: int = 0
    dirty: bool = True
    ready_at: float = 0
    probe_only: bool = False
    lock_waiting: bool = False
    pending: int = 0
    checked_revision: int | None = None
    listener: Callable[[str], None] | None = None
    cycle_id: str | None = None
    last_result: str | None = None
    request: asyncio.Future[_Result] | None = None
    request_id: str | None = None
    revisions: dict[str, _Waiter] = field(default_factory=dict)

    def _fail(self, error: BaseException) -> None:
        if self.request:
            self.request.set_exception(error)
            self.request = self.request_id = None
        if not isinstance(error, asyncio.CancelledError):
            for future, _ in self.revisions.values():
                future.set_exception(error)
            self.revisions.clear()

@dataclass(slots=True)
class _Lane:
    """同类资源轮转共享一个 worker，各自持有独立进程锁。"""
    worker: GenerationWorker
    resources: dict[str, _Resource] = field(default_factory=dict)
    active: _Resource | None = None
    task: asyncio.Task[_Result | None] | None = None
    cursor: int = 0

    def _cancel(self) -> None:
        if self.task and not self.task.cancelling():
            self.worker.cancel()
            self.task.cancel()

class MaintenanceCoordinator:
    """同一宿主共享前台抢占、空闲计时和生命周期资格。"""

    def __init__(
        self, *, idle_seconds: float = 300, min_pending_runs: int = 10,
        observability: Observability | None = None, live_publisher: LivePublisher | None = None,
    ) -> None:
        """准备时才订阅变更并开始计时。"""
        if not 0 <= idle_seconds < math.inf:
            raise IrisConfigError("maintenance.idle_seconds 必须为有限非负数")
        self.idle_seconds, self.min_pending_runs = idle_seconds, min_pending_runs
        self.observability, self.live_publisher = observability or Observability(), live_publisher
        self._snapshot = MaintenanceSnapshot(f"coordinator_{uuid4().hex}", 0, 0)
        self._memory = _Lane(GenerationWorker(on_idle=self._schedule))
        self._evolution = _Lane(GenerationWorker(on_idle=self._schedule))
        self._lanes = (self._memory, self._evolution)
        self._readers: dict[str, LifecycleStore] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._foreground = 0
        self._quiet_until = 0.0
        self._closed = False

    def snapshot(self) -> MaintenanceSnapshot:
        """只读最后一次调度投影。"""
        return self._snapshot

    def _view(self, r: _Resource) -> ResourceMaintenanceView:
        pending = r.request_id or next(iter(r.revisions), None)
        state: MaintenanceState
        state = (
            "closing" if self._closed else
            "running" if r.cycle_id else
            "waiting_for_foreground" if self._foreground and (r.dirty or pending) else
            "waiting_for_lock" if r.lock_waiting else
            "waiting_for_materials" if r.probe_only and 0 < r.pending < self.min_pending_runs else
            "waiting_for_idle" if r.dirty else "idle"
        )
        when = None
        if self._loop and r.dirty and not r.probe_only and not self._foreground:
            when = self._origin + timedelta(seconds=self._ready_at(r))
        return ResourceMaintenanceView(r.ref, state, pending, r.cycle_id, when,
                                       r.last_result, r.pending, self.min_pending_runs)

    def _refresh_snapshot(self) -> None:
        old = self._snapshot
        views = tuple(self._view(r) for lane in self._lanes for r in lane.resources.values())
        if old.resources == views and old.foreground_count == self._foreground:
            return
        revision = old.revision + 1
        self._snapshot = MaintenanceSnapshot(old.coordinator_id, revision, self._foreground, views)
        if self.live_publisher is None:
            return
        previous = {v.resource_ref: v for v in old.resources}
        changed = [v for v in views if previous.pop(v.resource_ref, None) != v
                   or old.foreground_count != self._foreground]
        changed.extend(replace(v, state="closing") for v in previous.values())
        for v in changed:
            try:
                self.live_publisher.publish(MaintenanceChanged(
                    old.coordinator_id, revision, self._foreground, v,
                ))
            except Exception:
                logger.warning("维护观察事实发布失败", exc_info=True)

    def _lookup(self, binding: _Binding, *, create: bool = False) -> _Resource:
        if isinstance(binding, MemoryMaintenanceBinding):
            lane = self._memory
            path = Path(os.path.normcase(binding.database_path.resolve()))
            ref = "memory:" + json.dumps((str(path), binding.namespace), ensure_ascii=False)
            namespace = binding.namespace.encode().hex()
            lock = path.with_name(f".{path.name}.iris-memory-{namespace}.lock")
        else:
            lane = self._evolution
            path = Path(os.path.normcase(binding.workspace_root.resolve()))
            ref, lock = f"evolution:{path}", path / ".iris" / "evolution.lock"
        if create and ref not in lane.resources:
            return _Resource(binding, lock, ref)
        resource = lane.resources[ref]
        if resource.binding.service is not binding.service:
            kind = "Memory" if lane is self._memory else "项目经验"
            raise IrisConfigError(f"同一 {kind} 资源必须绑定同一宿主持有的 service")
        return resource

    def _attach(
        self, binding: MemoryMaintenanceBinding | None, reader: LifecycleStore,
        *, evolution: ProjectEvolutionBinding | None = None,
    ) -> tuple[_Resource | None, _Resource | None]:
        if self._closed:
            raise IrisRunStateError("维护协调器已关闭")
        memory = self._lookup(binding, create=True) if binding else None
        project = self._lookup(evolution, create=True) if evolution else None
        self._readers[reader.source_id] = reader
        for lane, resource in ((self._memory, memory), (self._evolution, project)):
            if resource:
                resource.attachments += 1
                if resource.ref not in lane.resources:
                    lane.resources[resource.ref] = resource
                    if self._loop and lane is self._memory:
                        self._subscribe(resource)
            for existing in lane.resources.values():
                self._wake(existing)
        return memory, project

    async def unbind_memory(self, binding: MemoryMaintenanceBinding) -> None:
        """撤销已无 runner 借用的记忆资源。"""
        await self._unbind(self._memory, binding)

    async def unbind_evolution(self, binding: ProjectEvolutionBinding) -> None:
        """撤销已无 runner 借用的项目。"""
        await self._unbind(self._evolution, binding)

    async def _unbind(self, lane: _Lane, binding: _Binding) -> None:
        r = self._lookup(binding)
        if r.attachments:
            raise IrisRunStateError("资源仍有绑定 runner，请先关闭这些 runner")
        del lane.resources[r.ref]
        if lane.active is r:
            lane._cancel()
            await asyncio.gather(lane.task, return_exceptions=True)
        await self._release(r, "维护绑定已撤销")
        self._schedule()

    async def _release(self, r: _Resource, reason: str) -> None:
        if isinstance(r.binding, ProjectEvolutionBinding):
            await r.binding.service.wait_pending_io()
        elif r.listener:
            r.binding.service.remove_change_listener(r.listener)
        r._fail(IrisRunStateError(reason))

    async def request_memory_cycle(
        self, binding: MemoryMaintenanceBinding,
    ) -> mem.MemoryCycleResult:
        """合并同资源主动请求。"""
        return cast(mem.MemoryCycleResult, await self._request(binding))

    async def request_project_experience(
        self, binding: ProjectEvolutionBinding,
    ) -> ev.EvolutionResult:
        """主动请求一轮项目经验整理。"""
        return cast(ev.EvolutionResult, await self._request(binding))

    async def _request(self, binding: _Binding) -> _Result:
        await self.prepare()
        r = self._lookup(binding)
        if r.request is None:
            r.request, r.request_id = _future(), f"maintenance_request_{uuid4().hex}"
            r.ready_at = 0
            if all(lane.active is not r for lane in self._lanes):
                r.dirty, r.probe_only = True, False
            self._schedule()
        return await asyncio.shield(r.request)

    async def request_revision(
        self, binding: ProjectEvolutionBinding, request: ev.RevisionRequest,
    ) -> ev.EvolutionResult:
        """保存修订请求并等待其自身的持久回执。"""
        await self.prepare()
        r = self._lookup(binding)
        item = await binding.service.enqueue_revision(request)
        if self._closed or self._evolution.resources.get(r.ref) is not r:
            raise IrisRunStateError("项目维护已关闭或绑定已撤销，请求已保存")
        future: asyncio.Future[ev.EvolutionResult] = _future()
        r.revisions[item.id] = (future, request.session)
        r.ready_at = 0
        self._wake(r)
        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        return await asyncio.shield(future)

    async def prepare(self) -> None:
        """首次使用时订阅所有绑定。"""
        if self._closed:
            raise IrisRunStateError("维护协调器已关闭")
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
            self._origin = datetime.now(UTC) - timedelta(seconds=self._loop.time())
            self._quiet_until = self._loop.time() + self.idle_seconds
            for r in self._memory.resources.values():
                self._subscribe(r)
        self._schedule()

    def _subscribe(self, r: _Resource) -> None:
        def changed(namespace: str) -> None:
            if (namespace == r.binding.namespace and not self._closed
                    and generation_worker.get() is not self._memory.worker):
                self._loop.call_soon_threadsafe(self._wake, r)

        r.listener = changed
        r.binding.service.add_change_listener(changed)

    def _wake(self, r: _Resource) -> None:
        if r.probe_only:
            r.ready_at = 0
        r.dirty, r.probe_only = True, False
        self._schedule()

    def _drain(self) -> asyncio.Future[list[object]]:
        tasks = [lane.task for lane in self._lanes if lane.task]
        return asyncio.gather(*tasks, return_exceptions=True)

    @asynccontextmanager
    async def suspend_for_snapshot(self) -> AsyncIterator[None]:
        """暂缓维护并等待持锁任务退出。"""
        self._foreground_enter()
        try:
            if cancelled := await wait_for_cleanup(self._drain()):
                raise cancelled
            yield
        finally:
            self._foreground_exit()

    def _foreground_enter(self) -> None:
        self._foreground += 1
        for lane in self._lanes:
            lane._cancel()
            for r in lane.resources.values():
                r.dirty = True
        self._schedule()

    def _foreground_exit(self) -> None:
        self._foreground -= 1
        if self._loop:
            self._quiet_until = self._loop.time() + self.idle_seconds
        self._schedule()

    def _ready_at(self, r: _Resource) -> float:
        return r.ready_at if r.request or r.revisions else max(r.ready_at, self._quiet_until)

    def _schedule(self) -> None:
        self._refresh_snapshot()
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if self._loop and not self._closed and not self._foreground:
            ready = [self._ready_at(r) for lane in self._lanes if not lane.task
                     for r in lane.resources.values() if r.dirty]
            if ready:
                self._timer = self._loop.call_at(min(ready), self._start)

    def _start(self) -> None:
        self._timer = None
        for lane in self._lanes:
            resources = tuple(lane.resources.values()) if lane.task is None else ()
            for _ in resources:
                lane.cursor %= len(resources)
                r = resources[lane.cursor]
                lane.cursor += 1
                if r.dirty and self._ready_at(r) <= self._loop.time():
                    r.dirty = False
                    lane.active = r
                    lane.task = asyncio.create_task(self._cycle(lane.worker, r))
                    lane.task.add_done_callback(partial(self._finished, lane, r))
                    break
        self._schedule()

    def _available(self, source: _Source | ev.EvolutionSession | None) -> bool:
        if source is None:
            return True
        reader = self._readers.get(source.lifecycle_source_id)
        if reader is None:
            return False
        if isinstance(source, mem.MemorySource | ev.EvolutionSource):
            run = reader.load_run(source.run_id)
            if run is None or run.phase is not RunPhase.TERMINAL:
                return False
        elif reader.load_session(source.session_id) is None:
            return False
        lane = reader.load_session_lane(source.session_id)
        current = reader.load_run(lane) if lane is not None else None
        return current is None or current.phase is not RunPhase.WAITING

    async def _check(
        self, r: _Resource, sources: tuple[_Source, ...] | ev.EvolutionSession | None,
    ) -> bool:
        """提交前重查前台抢占和实际会话，外部资格变化触发重选。"""
        if self._closed or self._foreground:
            return False
        if all(map(self._available, sources if isinstance(sources, tuple) else (sources,))):
            return True
        r.dirty = True
        return False

    def _learning(
        self, r: _Resource,
        sources: tuple[mem.MemoryLearningSource | ev.EvolutionLearningSource, ...],
    ) -> tuple[_Keys, _Keys]:
        eligible = {(item.source.lifecycle_source_id, item.source.run_id): item
                    for item in sources if item.complete and self._available(item.source)}
        admitted = frozenset(k for k, v in eligible.items() if v.admitted or not v.has_content)
        r.pending = len(eligible) - len(admitted)
        return frozenset(eligible), admitted

    def _allowed(self, sources: tuple[_Source, ...]) -> _Keys:
        return frozenset((s.lifecycle_source_id, s.run_id) for s in sources if self._available(s))

    def _probe(self, r: _Resource, backlog: bool) -> None:
        r.probe_only = backlog and not r.dirty
        if r.probe_only:
            r.dirty = True
            r.ready_at = self._loop.time() + max(self.idle_seconds, 1)

    async def _memory_scope(
        self, r: _Resource, binding: MemoryMaintenanceBinding,
    ) -> mem.MemoryMaintenanceScope | None:
        service, ns = binding.service, binding.namespace
        info = await service.aread_learning_readiness(ns)
        allowed, episodes = self._learning(r, info.sources)
        if r.request or r.pending >= self.min_pending_runs:
            info = await service.aadmit_learning_sources(
                ns, allowed_sources=allowed, threshold=1 if r.request else self.min_pending_runs,
            )
            allowed, episodes = self._learning(r, info.sources)
        if info.has_pending_derived:
            allowed |= self._allowed(await service.alist_pending_sources(ns))
        scope = mem.MemoryMaintenanceScope(allowed, partial(self._check, r), episodes)
        if r.request or episodes or info.has_unsourced:
            return scope
        if (info.has_pending_derived or r.checked_revision != info.item_revision
                or (service.mirror and info.projection_revision != info.item_revision)):
            state = await service.ageneration_state(ns, scope=scope)
            r.checked_revision = state.item_revision
            if state.pending_observations or (service.mirror and (
                state.projection_revision != state.item_revision
                or (state.item_revision and state.overview_revision != state.item_revision)
            )):
                return scope
        self._probe(r, bool(info.sources) or info.has_pending_derived)
        return None

    def _requested_revision(self, r: _Resource) -> str | None:
        return next((k for k, (_, s) in r.revisions.items() if self._available(s)), None)

    async def _project_scope(
        self, r: _Resource, service: EvolutionService,
    ) -> ev.EvolutionMaintenanceScope | None:
        for key in tuple(r.revisions):
            settled = await service.run_async_io(partial(service.store.revision_result, key))
            if settled is not None:
                r.revisions.pop(key)[0].set_result(settled)
        info = await service.aread_learning_readiness()
        allowed, experiences = self._learning(r, info.sources)
        requested = self._requested_revision(r)
        manual = r.request is not None or requested is not None
        if not manual and self._loop.time() < self._quiet_until:
            # 不合格的手动请求只豁免资格探测，不能提前自动生成。
            r.dirty, r.ready_at = True, self._quiet_until
            return None
        sources = await service.alist_pending_sources()
        sessions = await service.alist_pending_sessions()
        scope = ev.EvolutionMaintenanceScope(
            allowed_sources=allowed | self._allowed(sources), experience_sources=experiences,
            allowed_sessions=frozenset((s.lifecycle_source_id, s.session_id)
                                       for s in sessions if self._available(s)),
            check=partial(self._check, r), check_session=partial(self._check, r),
            experience_only=r.request is not None, requested_revision_id=requested,
        )
        if not scope.experience_only and await service.ahas_pending_revisions(scope=scope):
            return scope
        if manual or r.pending >= self.min_pending_runs:
            info = await service.aadmit_learning_sources(
                allowed_sources=allowed, threshold=1 if manual else self.min_pending_runs,
            )
            _, experiences = self._learning(r, info.sources)
            scope = replace(scope, experience_sources=experiences)
        if experiences or r.request:
            return scope
        self._probe(r, bool(info.sources or sources or sessions or r.revisions))
        return None

    async def _after(self, r: _Resource, result: _Result) -> None:
        stages = result.results if isinstance(result, mem.MemoryCycleResult) else (result,)
        r.checked_revision = None
        if any(stage.status in {"failed", "cancelled", "conflict"} for stage in stages):
            r.ready_at = self._loop.time() + self.idle_seconds
            return
        b = r.binding
        if isinstance(b, MemoryMaintenanceBinding):
            info = await b.service.aread_learning_readiness(b.namespace)
            if not result.has_more:
                r.checked_revision = info.item_revision
            if (info.has_unsourced or info.has_pending_derived
                    or (b.service.mirror and info.projection_revision != info.item_revision)):
                r.dirty = True
        else:
            info = await b.service.aread_learning_readiness()
        _, admitted = self._learning(r, info.sources)
        if result.has_more or admitted or r.pending >= self.min_pending_runs:
            r.dirty = True
        if r.dirty:
            r.ready_at = self._loop.time() + self.idle_seconds
        else:
            backlog = bool(info.sources)
            if isinstance(b, ProjectEvolutionBinding):
                backlog = backlog or bool(await b.service.alist_pending_sources()
                                          or await b.service.alist_pending_sessions())
            self._probe(r, backlog)

    async def _cycle(self, worker: GenerationWorker, r: _Resource) -> _Result | None:
        lock = FileLock(r.lock_path, timeout=0)
        try:
            lock.acquire()
        except Timeout:
            r.dirty = r.lock_waiting = True
            r.ready_at = self._loop.time() + max(self.idle_seconds, 1)
            return None
        b, obs = r.binding, self.observability
        r.lock_waiting = False
        try:
            with obs.detached(), worker.bind():
                if isinstance(b, MemoryMaintenanceBinding):
                    scope = await self._memory_scope(r, b)
                    tags = {"iris.maintenance.kind": "memory",
                            "iris.maintenance.database": str(b.database_path),
                            "iris.maintenance.namespace": b.namespace}
                else:
                    scope = await self._project_scope(r, b.service)
                    tags = {"iris.maintenance.kind": "evolution",
                            "iris.maintenance.workspace": str(b.workspace_root)}
                if scope is None:
                    return None
                r.probe_only = False
                r.cycle_id = f"maintenance_cycle_{uuid4().hex}"
                self._refresh_snapshot()
                tags["iris.maintenance.cycle_id"] = r.cycle_id
                tags["iris.resource.ref"] = r.ref
                with obs.bind(tags), obs.scope("iris.maintenance.cycle") as span:
                    outcome = "failed"
                    try:
                        if isinstance(b, MemoryMaintenanceBinding):
                            result = await b.service.maintain_cycle(
                                b.namespace, scope=scope, cycle_id=r.cycle_id,
                            )
                        else:
                            result = await b.service.maintain_cycle(scope=scope)
                        await self._after(r, result)
                        outcome = "returned"
                        return result
                    except asyncio.CancelledError:
                        outcome = "cancelled"
                        raise
                    finally:
                        obs.attributes(span, {"iris.driver.outcome": outcome})
        finally:
            # 协程被抢占后仍须持锁，直到线程中的真实作业退出。
            await worker.wait_idle()
            lock.release()

    def _finished(self, lane: _Lane, r: _Resource, task: asyncio.Task[_Result | None]) -> None:
        lane.task = lane.active = r.cycle_id = None
        error = asyncio.CancelledError() if task.cancelled() else task.exception()
        if error:
            r.probe_only = False
            r.checked_revision = None
            r._fail(error)
            if not task.cancelled():
                logger.error("维护失败 %s", r.ref, exc_info=error)
        elif (result := task.result()) is not None:
            if isinstance(result, ev.EvolutionResult):
                r.last_result = result.revision_id
                if result.revision_id in r.revisions:
                    r.revisions.pop(result.revision_id)[0].set_result(result)
            elif result.results:
                r.last_result = result.results[-1].id
            if r.request and (isinstance(result, mem.MemoryCycleResult)
                              or result.stage == "experience"):
                r.request.set_result(result)
                r.request = r.request_id = None
        if not r.lock_waiting and (r.request or self._requested_revision(r)):
            r.dirty, r.probe_only, r.ready_at = True, False, 0
        self._schedule()

    async def aclose(self) -> None:
        """停止派发并排空作业，服务和 lifecycle reader 仍由宿主关闭。"""
        if self._closed:
            return
        self._closed = True
        self._schedule()
        for lane in self._lanes:
            lane._cancel()
        await self._drain()
        for lane in self._lanes:
            for r in lane.resources.values():
                await self._release(r, "维护协调器已关闭")
            await lane.worker.aclose()

@dataclass(slots=True)
class MaintenanceAttachment:
    """runner 的本地前台计数和借用关系。"""
    coordinator: MaintenanceCoordinator
    resource: _Resource | None
    project: _Resource | None
    _foreground: int = 0
    _detached: bool = False

    @property
    def foreground_active(self) -> bool:
        """当前 runner 是否正在执行。"""
        return self._foreground > 0

    def foreground_enter(self) -> None:
        """进入前台。"""
        self._foreground += 1
        self.coordinator._foreground_enter()

    def foreground_exit(self) -> None:
        """退出前台。"""
        self._foreground -= 1
        self.coordinator._foreground_exit()

    def detach(self) -> None:
        """解除借用，保留宿主注册。"""
        if not self._detached:
            for r in (self.resource, self.project):
                if r:
                    r.attachments -= 1
            self._detached = True
