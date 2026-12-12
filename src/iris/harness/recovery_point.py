"""Root 环境停写、整套快照发布与原路径恢复。"""

from __future__ import annotations

import asyncio
import platform
import shutil
import tarfile
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import UTC
from functools import partial, wraps
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, Concatenate, Literal, Protocol
from uuid import UUID, uuid4

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from ..command.docker import DockerCommandService
from ..command.models import CommandEnvironment, CommandMode
from ..command.service import CommandBinding
from ..evolution.materials import EvolutionMaterialStore
from ..exceptions import (
    IrisCommandCleanupError,
    IrisCommandError,
    IrisConfigError,
    IrisError,
    IrisRunPersistenceError,
    IrisRunRecoveryError,
    IrisRunStateError,
)
from ..lifecycle import RunPhase, RunSnapshot, ToolCallPhase
from ..memory.mirror import FileMemoryMirror
from ..sandbox.snapshot import DockerSnapshot
from ..store import SQLiteStore
from ..utils.files import atomic_write_text
from ._command_lifecycle import retrieve_exception, wait_for_cleanup
from .session_history import _iter_items

if TYPE_CHECKING:
    from ..agents import AgentConfig
    from ..evolution.service import EvolutionService
    from ..memory import MemoryConfig, MemoryService
    from .runner import AgentRunner

def _relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if ("\\" in value or ":" in value or path.is_absolute() or ".." in path.parts
            or path.as_posix() != value):
        raise ValueError(f"状态路径必须是 workspace 相对 POSIX 路径：{value}")
    return value

_Relative = Annotated[str, AfterValidator(_relative_path)]

class _Snapshot(BaseModel):
    """磁盘记录只接收当前格式。"""
    model_config = ConfigDict(extra="forbid", frozen=True)

class MemoryStateSnapshot(_Snapshot):
    """Memory 数据库、投影和写入空间。"""
    role: Literal["memory"] = "memory"
    database_path: _Relative
    projection_root: _Relative | None
    write_namespace: str

class EvolutionStateSnapshot(_Snapshot):
    """项目材料库与开放的发布目标。"""
    role: Literal["evolution"] = "evolution"
    database_path: _Relative
    skill_path: _Relative
    prompt_paths: dict[str, _Relative]
    config_path: _Relative | None

StateSnapshot = Annotated[MemoryStateSnapshot | EvolutionStateSnapshot, Field(discriminator="role")]

class LatestSnapshot(_Snapshot):
    """唯一发布指针。"""
    snapshot_id: UUID

class EnvironmentSnapshotManifest(LatestSnapshot):
    """同一停写区间发布的整套环境。"""
    format_version: Literal[1] = 1
    created_at: Annotated[AwareDatetime, AfterValidator(lambda value: value.astimezone(UTC))]
    source_id: str
    workspace_root: Path
    lifecycle_path: Path
    docker: DockerSnapshot
    states: tuple[StateSnapshot, ...] = ()

    @field_validator("workspace_root", "lifecycle_path")
    @classmethod
    def _absolute(cls, path: Path) -> Path:
        if not path.is_absolute():
            raise ValueError("恢复目标必须是绝对路径")
        return path

    @field_validator("states")
    @classmethod
    def _unique(cls, states: tuple[StateSnapshot, ...]) -> tuple[StateSnapshot, ...]:
        if len({s.role for s in states}) != len(states):
            raise ValueError("恢复状态角色不能重复")
        return states

@dataclass(frozen=True, slots=True)
class RestoredEnvironment:
    """供 Runner 装配的工作副本。"""
    manifest: EnvironmentSnapshotManifest
    store: SQLiteStore
    command_binding: CommandBinding

class SnapshotFiles:
    """候选目录内的固定路径。"""
    def __init__(self, directory: Path, snapshot_id: UUID) -> None:
        self.candidate_directory = root = directory / str(snapshot_id)
        self.manifest_path = root / "manifest.json"
        self.lifecycle_backup = root / "lifecycle.sqlite"
        self.workspace_archive = root / "workspace.tar"
        self.memory_backup = root / "state/memory.sqlite"
        self.evolution_backup = root / "state/evolution.sqlite"

    def backup(self, state: StateSnapshot) -> Path:
        """按持久资源角色选取备份。"""
        return self.memory_backup if state.role == "memory" else self.evolution_backup

@dataclass(frozen=True, slots=True)
class SnapshotStorage:
    """专用目录只以 latest.json 为发布依据。"""
    directory: Path

    def prepare_candidate(self, snapshot_id: UUID) -> SnapshotFiles:
        """新建候选目录。"""
        files = SnapshotFiles(self.directory, snapshot_id)
        try:
            files.candidate_directory.mkdir(parents=True)
            (files.candidate_directory / "state").mkdir()
        except OSError as exc:
            raise IrisRunPersistenceError("无法创建恢复点候选目录") from exc
        return files

    def load_latest(self) -> EnvironmentSnapshotManifest | None:
        """解析原子指针指定的清单。"""
        latest = self.directory / "latest.json"
        try:
            try:
                content = latest.read_bytes()
            except FileNotFoundError:
                return None
            key = LatestSnapshot.model_validate_json(content).snapshot_id
            path = SnapshotFiles(self.directory, key).manifest_path
            manifest = EnvironmentSnapshotManifest.model_validate_json(path.read_bytes())
            if key != manifest.snapshot_id:
                raise ValueError("manifest 身份与所在目录不一致")
            return manifest
        except (OSError, ValueError) as exc:
            raise IrisRunRecoveryError("无法读取最新环境恢复点", path=str(latest)) from exc

    def publish(self, manifest: EnvironmentSnapshotManifest) -> None:
        """最后原子切换指针。"""
        files = SnapshotFiles(self.directory, manifest.snapshot_id)
        try:
            atomic_write_text(files.manifest_path, manifest.model_dump_json(indent=2))
            atomic_write_text(self.directory / "latest.json",
                              manifest.model_dump_json(include={"snapshot_id"}))
        except OSError as exc:
            raise IrisRunPersistenceError("环境恢复点发布失败", operation="publish") from exc

    def list_candidates(self) -> tuple[UUID, ...]:
        """只列出当前目录下标准 UUID 命名的候选。"""
        candidates = []
        try:
            for path in self.directory.iterdir():
                with suppress(ValueError):
                    if path.is_dir() and str(key := UUID(path.name)) == path.name:
                        candidates.append(key)
        except FileNotFoundError:
            return ()
        except OSError as exc:
            raise IrisRunPersistenceError("恢复点目录读取失败") from exc
        return tuple(sorted(candidates))

    def remove_candidate(self, snapshot_id: UUID) -> None:
        """移除不再保留的候选。"""
        try:
            with suppress(FileNotFoundError):
                shutil.rmtree(self.directory / str(snapshot_id))
        except OSError as exc:
            raise IrisRunPersistenceError("恢复点清理失败", path=str(snapshot_id)) from exc

    def prune(self, latest: EnvironmentSnapshotManifest | None) -> None:
        """清理旧版本和中断留下的未发布目录。"""
        for key in self.list_candidates():
            if latest is None or key != latest.snapshot_id:
                self.remove_candidate(key)

def archive_workspace(workspace: Path, destination: Path, *,
                      excluded_files: frozenset[Path]) -> None:
    """只排除单独备份的 SQLite 文件及其辅助文件。"""
    excluded = {Path(f"{path}{suffix}").resolve() for path in excluded_files
                for suffix in ("", "-wal", "-shm", "-journal")}

    def include(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return None if (workspace / member.name).resolve() in excluded else member

    try:
        with tarfile.open(destination, "w") as archive:
            for entry in sorted(workspace.iterdir()):
                archive.add(entry, arcname=entry.name, filter=include)
    except (OSError, tarfile.TarError) as exc:
        raise IrisRunPersistenceError("workspace 归档失败", path=str(destination)) from exc

def restore_workspace(archive: Path, destination: Path) -> None:
    """使用标准 data 过滤器还原到空目录。"""
    try:
        destination.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r") as source:
            source.extractall(destination, filter="data")
    except (OSError, tarfile.TarError) as exc:
        raise IrisRunRecoveryError("workspace 还原失败", path=str(archive)) from exc

def restore_database(backup: Path, destination: Path) -> None:
    """创建独立工作数据库。"""
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(backup, destination)
    except OSError as exc:
        raise IrisRunRecoveryError("数据库还原失败", path=str(backup)) from exc

def _relative(path: Path, workspace: Path) -> str:
    try:
        return path.resolve().relative_to(workspace).as_posix()
    except ValueError as exc:
        raise IrisConfigError("环境恢复的状态路径必须位于 workspace", path=str(path)) from exc

def describe_memory_state(config: MemoryConfig, service: MemoryService | None,
                          workspace: Path) -> MemoryStateSnapshot:
    """注入服务采用实际路径，默认服务只解析配置，不提前创建数据库。"""
    if service is None:
        database, projection = workspace / config.path, workspace / config.root
    else:
        mirror = service.mirror
        if mirror is not None and not isinstance(mirror, FileMemoryMirror):
            raise IrisConfigError("环境恢复要求 FileMemoryMirror")
        database, projection = service.store.path, mirror.root if mirror else None
    return MemoryStateSnapshot.model_construct(
        database_path=_relative(database, workspace), write_namespace=config.write_namespace,
        projection_root=_relative(projection, workspace) if projection else None)

def _evolution(service: EvolutionService, workspace: Path) -> EvolutionStateSnapshot:
    if not isinstance(service.store, EvolutionMaterialStore):
        raise IrisConfigError("环境恢复要求 EvolutionMaterialStore")
    target = service.config_target
    return EvolutionStateSnapshot.model_construct(
        database_path=_relative(service.store.path, workspace),
        skill_path=_relative(service.skill_path, workspace),
        prompt_paths={p.name: _relative(service.prompt_source.root / f"{p.name}.j2", workspace)
                      for p in service.prompt_targets},
        config_path=_relative(target.path, workspace) if target else None)

def validate_memory_restore(config: MemoryConfig, injected: MemoryService | None, *,
                            workspace: Path, expected: MemoryStateSnapshot | None) -> None:
    """恢复文件前确认 Memory 绑定。"""
    if config.enabled and describe_memory_state(config, injected, workspace) != expected:
        raise IrisConfigError("Memory 持久绑定与环境恢复点不一致")

def validate_evolution_restore(service: EvolutionService, *, workspace: Path,
                               expected: EvolutionStateSnapshot | None) -> None:
    """首次绑定维护服务时核对项目发布目标。"""
    if _evolution(service, workspace) != expected:
        raise IrisConfigError("Evolution 持久绑定与环境恢复点不一致")

def _states(root: AgentRunner) -> tuple[StateSnapshot, ...]:
    env, attachment = root.runtime.environment, root._maintenance
    workspace = env.workspace_root
    states: list[StateSnapshot] = []
    if env.memory_service is not None:
        memory = describe_memory_state(env.agent_config.memory, env.memory_service, workspace)
        if attachment:
            resources = attachment.coordinator._memory.resources.values()
            database = workspace / memory.database_path
            if any(r.attachments > int(r is attachment.resource) for r in resources
                   if r.binding.database_path.resolve() == database):
                raise IrisConfigError("环境恢复要求本 root 独占 Memory 数据库")
        states.append(memory)
    if attachment and attachment.project:
        if attachment.project.attachments > 1:
            raise IrisConfigError("环境恢复要求本 root 独占 Evolution 服务")
        states.append(_evolution(attachment.project.binding.service, workspace))
    return tuple(states)

class _Participant(Protocol):
    """Runner、SessionManager 和 Goal 共用同一准入计数。"""
    @property
    def _recovery(self) -> RootRecoveryCoordinator | None: ...

def recovery_operation[O: _Participant, T, **P](
    operation: Callable[Concatenate[O, P], Awaitable[T]],
) -> Callable[Concatenate[O, P], Coroutine[Any, Any, T]]:
    """外部操作在第一次等待前取得准入。"""
    @wraps(operation)
    async def invoke(owner: O, *args: P.args, **kwargs: P.kwargs) -> T:
        with owner._recovery.operation() if owner._recovery else nullcontext():
            return await operation(owner, *args, **kwargs)
    return invoke

def recovery_mutation[O: _Participant, T, **P](
    operation: Callable[Concatenate[O, P], T],
) -> Callable[Concatenate[O, P], T]:
    """同步写入也参与停写。"""
    @wraps(operation)
    def invoke(owner: O, *args: P.args, **kwargs: P.kwargs) -> T:
        with owner._recovery.operation() if owner._recovery else nullcontext():
            return operation(owner, *args, **kwargs)
    return invoke

def recovery_internal_operation[O: _Participant, T, **P](
    operation: Callable[Concatenate[O, P], Awaitable[T]],
) -> Callable[Concatenate[O, P], Coroutine[Any, Any, T]]:
    """内部操作在申请自身锁之前等待快照释放。"""
    @wraps(operation)
    async def invoke(owner: O, *args: P.args, **kwargs: P.kwargs) -> T:
        async with owner._recovery.internal_operation() if owner._recovery else nullcontext():
            return await operation(owner, *args, **kwargs)
    return invoke

async def _drain[T](operation: Coroutine[Any, Any, T]) -> T:
    """撤销等待时也要等已派发的文件和镜像操作真正结束。"""
    task = asyncio.create_task(operation)
    if interrupted := await wait_for_cleanup(task):
        raise interrupted
    return task.result()

def _stable_runs(store: SQLiteStore) -> None:
    def visit(run: RunSnapshot) -> None:
        if run.phase == RunPhase.ACTIVE or any(
            tool.phase == ToolCallPhase.CLAIMED for tool in store.list_tool_calls(run.run_id)
        ):
            raise IrisRunStateError("保存前需要先恢复未结算 Run", run_id=run.run_id)
        for child in _iter_items(partial(store.list_child_runs, run.run_id)):
            visit(child.run)

    for session in _iter_items(store.list_sessions):
        for run in _iter_items(partial(store.list_runs, session.session_id)):
            visit(run)

class RootRecoveryCoordinator:
    """普通写入共享计数，仅保存时独占整个 root。"""
    def __init__(self, root: AgentRunner) -> None:
        self.root = root
        self._lock = asyncio.Lock()
        self._ready = asyncio.Event()
        self._ready.set()
        self._operations = 0
        self._blocked: IrisCommandCleanupError | None = None
        self._storage: SnapshotStorage | None = None

    @contextmanager
    def operation(self) -> Iterator[None]:
        """外部写入在副作用前报忙碌。"""
        if self._blocked:
            raise self._blocked
        if not self._ready.is_set():
            raise IrisRunStateError("环境快照正在保存")
        self._operations += 1
        try:
            yield
        finally:
            self._operations -= 1

    @asynccontextmanager
    async def internal_operation(self) -> AsyncIterator[None]:
        """内部调度等待停写结束。"""
        while not self._ready.is_set():
            await self._ready.wait()
        with self.operation():
            yield

    def track_task[T](self, task: asyncio.Task[T]) -> None:
        """以实际作业完成为准释放计数。"""
        self._operations += 1

        def done(completed: asyncio.Task[T]) -> None:
            self._operations -= 1
            retrieve_exception(completed)

        task.add_done_callback(done)

    def begin_snapshot(self) -> None:
        """仅在所有执行和收尾都已完成时停写。"""
        hooks = self.root._hook_lifecycle
        if error := self._blocked or hooks.admission_error:
            raise error
        if self.root._closed:
            raise IrisRunStateError("runner 已关闭")
        if self._operations or self.root._command_lifecycle.pending or hooks._finished:
            raise IrisRunStateError("root 仍有执行或资源收尾，不能保存环境")
        self._ready.clear()

    def release_execution(self) -> None:
        """允许普通作业继续。"""
        self._ready.set()

    def block_execution(self, error: IrisCommandCleanupError) -> None:
        """解除暂停失败时唤醒并拒绝等待者。"""
        self._blocked = error
        self._ready.set()

    async def wait_for_saves(self) -> None:
        """关闭前等待已入队的保存作业。"""
        async with self._lock:
            pass

    async def cleanup_files(self) -> None:
        """在资源关闭后回收旧目录。"""
        if storage := self._storage:
            await _drain(asyncio.to_thread(lambda: storage.prune(storage.load_latest())))

    async def save(self, directory: Path) -> EnvironmentSnapshotManifest:
        """锁持有到实际保存作业完成，调用方重复取消也不提前解锁。"""
        env, store = self.root.runtime.environment, self.root.store
        if not isinstance(store, SQLiteStore):
            raise IrisConfigError("环境快照要求专用 SQLiteStore")
        binding = env.command_binding
        if binding is None or not isinstance(binding.service, DockerCommandService):
            raise IrisConfigError("环境快照要求 DockerCommandService")
        storage = SnapshotStorage(directory.resolve())
        if storage.directory.is_relative_to(env.workspace_root):
            raise IrisConfigError("快照目录必须位于 workspace 外")
        async with self._lock:
            if self._storage and self._storage != storage:
                raise IrisConfigError("同一 root 必须使用同一个专用快照目录")
            self.root._check_maintenance_binding()
            states = _states(self.root)
            self.begin_snapshot()
            task = asyncio.create_task(self._save(storage, store, binding.service, states))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                task.cancel()
                await wait_for_cleanup(task)
                raise
            finally:
                self.release_execution()

    async def _save(self, storage: SnapshotStorage, store: SQLiteStore,
                    service: DockerCommandService,
                    states: tuple[StateSnapshot, ...]) -> EnvironmentSnapshotManifest:
        latest = await _drain(asyncio.to_thread(storage.load_latest))
        source = store.source_id
        if latest and latest.source_id != source:
            raise IrisConfigError("快照目录已属于另一个 lifecycle source")
        self._storage = storage

        async def prune() -> None:
            await _drain(service.prune_snapshot_images(
                source_id=source, keep_image_ref=latest.docker.image_ref if latest else None))
            await _drain(asyncio.to_thread(storage.prune, latest))

        await prune()
        key, attachment = uuid4(), self.root._maintenance
        env = self.root.runtime.environment
        try:
            files = await _drain(asyncio.to_thread(storage.prepare_candidate, key))
            pause = attachment.coordinator.suspend_for_snapshot() if attachment else nullcontext()
            async with pause:
                if self.root._capture:
                    await self.root._capture.drain_for_snapshot()
                if env.memory_service:
                    await env.memory_service.wait_pending_io()
                if attachment and attachment.project:
                    await attachment.project.binding.service.wait_pending_io()
                await _drain(asyncio.to_thread(_stable_runs, store))
                async with service.snapshot(source_id=source, snapshot_id=key) as docker:
                    await _drain(asyncio.to_thread(self._backup, store, files, states))
                    manifest = EnvironmentSnapshotManifest.model_construct(
                        snapshot_id=key, created_at=self.root._now(), source_id=source,
                        workspace_root=env.workspace_root, lifecycle_path=store.path.resolve(),
                        docker=docker, states=states)
                    # 一旦进入原子发布，必须收到回执再决定保留哪套镜像和文件。
                    await wait_for_cleanup(asyncio.create_task(
                        asyncio.to_thread(storage.publish, manifest)))
                    latest = manifest
                    service.adopt_snapshot_retention(
                        source_id=source, keep_image_ref=docker.image_ref)
            return manifest
        except IrisCommandCleanupError as error:
            self.block_execution(error)
            raise
        finally:
            await prune()

    def _backup(self, store: SQLiteStore, files: SnapshotFiles,
                states: tuple[StateSnapshot, ...]) -> None:
        env = self.root.runtime.environment
        store.backup(files.lifecycle_backup)
        excluded = {store.path.resolve()}
        for state in states:
            service = (env.memory_service if state.role == "memory"
                       else self.root._maintenance.project.binding.service)
            try:
                service.store.backup(files.backup(state))
            except IrisError as exc:
                raise IrisRunPersistenceError("环境恢复点状态库备份失败", role=state.role) from exc
            excluded.add(env.workspace_root / state.database_path)
        archive_workspace(env.workspace_root, files.workspace_archive,
                          excluded_files=frozenset(excluded))

async def restore_environment(config: AgentConfig, directory: Path, *,
                              memory_service: MemoryService | None) -> RestoredEnvironment:
    """先确认清单、绑定、还原目标和镜像，再写工作副本。"""
    if not config.environment_recovery.enabled:
        raise IrisConfigError("environment_recovery 未启用")
    storage = SnapshotStorage(directory.resolve())
    manifest = await _drain(asyncio.to_thread(storage.load_latest))
    if manifest is None:
        raise IrisRunRecoveryError("没有已发布的环境恢复点", path=str(directory))
    workspace, database = manifest.workspace_root, manifest.lifecycle_path
    memory = next((s for s in manifest.states if isinstance(s, MemoryStateSnapshot)), None)
    validate_memory_restore(config.memory, memory_service, workspace=workspace, expected=memory)
    files = SnapshotFiles(storage.directory, manifest.snapshot_id)
    databases = [(files.lifecycle_backup, database)]
    databases.extend((files.backup(s), workspace / s.database_path) for s in manifest.states)

    def check_targets() -> None:
        try:
            if storage.directory.is_relative_to(workspace):
                raise IrisRunRecoveryError("快照目录必须位于 workspace 外")
            if workspace.exists() and (not workspace.is_dir() or any(workspace.iterdir())):
                raise IrisRunRecoveryError("恢复 workspace 必须为空或不存在", path=str(workspace))
            if database.exists():
                raise IrisRunRecoveryError("恢复工作数据库路径必须已腾空", path=str(database))
            for path in [files.workspace_archive, *(src for src, _ in databases)]:
                if not path.is_file():
                    raise IrisRunRecoveryError("恢复点缺少必要产物", path=str(path))
        except OSError as exc:
            raise IrisRunRecoveryError("恢复目标不可用", path=str(workspace)) from exc

    def restore() -> SQLiteStore:
        restore_workspace(files.workspace_archive, workspace)
        for src, dest in databases:
            restore_database(src, dest)
        store = SQLiteStore(database)
        if store.source_id != manifest.source_id:
            raise IrisRunRecoveryError("恢复点数据库与 manifest 的 source_id 不一致")
        return store

    await _drain(asyncio.to_thread(check_targets))
    service = DockerCommandService.from_snapshot(workspace, manifest.docker)
    try:
        try:
            await service.prepare()
        except IrisCommandError as exc:
            raise IrisRunRecoveryError("恢复镜像或本地 Docker 引擎不可用", error=str(exc)) from exc
        store = await _drain(asyncio.to_thread(restore))
        command = config.command.model_copy(update={
            "mode": CommandMode.DOCKER, "docker": manifest.docker.config})
        env = CommandEnvironment(platform.system(), CommandMode.DOCKER, "Linux", "/bin/sh")
        return RestoredEnvironment(manifest, store, CommandBinding(command, service, env))
    except BaseException:
        await wait_for_cleanup(asyncio.create_task(service.aclose()))
        raise
