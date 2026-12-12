"""本地 Docker 资源准备与物理生命周期，不拥有调用或停止收据。"""
from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from ..exceptions import IrisSandboxError
from .config import DockerConfig
from .snapshot import DockerSnapshot

if TYPE_CHECKING:
    from aiodocker import Docker
    from aiodocker.containers import DockerContainer
    from aiohttp import ClientTimeout

CONTROL_SECONDS = 10.0

async def _control[T](operation: Awaitable[T]) -> T:
    async with asyncio.timeout(CONTROL_SECONDS):
        return await operation

class DockerSandbox:
    """单个 root 拥有的本地容器，调用方串行协调物理操作。"""
    def __init__(
        self, workspace_root: Path, config: DockerConfig, *, workspace_writable: bool,
        owner_id: str, restored_snapshot: DockerSnapshot | None = None,
    ) -> None:
        self._workspace_root, self._workspace_writable = workspace_root, workspace_writable
        self._config, self._restored_snapshot = config, restored_snapshot
        self._owner_id, self._container_name = owner_id, f"iris-command-{owner_id}"
        self._endpoint = config.endpoint or (
            "npipe:////./pipe/docker_engine" if os.name == "nt" else "unix:///var/run/docker.sock"
        )
        self._client: Docker | None = None
        self._image_environment: dict[str, str] = {}
        self._needs_stop = self._running = False
        self.container: DockerContainer | None = None
        self.user = "1000:1000"
        self.control_timeout: ClientTimeout | None = None
        self.driver_errors: tuple[type[Exception], ...] = (OSError, TimeoutError)

    @contextmanager
    def _errors(self, message: str, **details: str) -> Iterator[None]:
        try:
            yield
        except self.driver_errors as error:
            raise IrisSandboxError("Docker " + message, error=str(error), **details) from error

    async def prepare(self) -> None:
        """连接本机 Linux 引擎，检查现有镜像，不拉取或创建资源。"""
        try:
            from aiodocker import Docker
            from aiodocker.exceptions import DockerError
            from aiohttp import ClientError, ClientTimeout
        except ImportError as error:
            raise IrisSandboxError("Docker 模式需要安装 Iris 的 sandbox extra") from error
        self.driver_errors = (DockerError, ClientError, OSError, TimeoutError)
        self._docker_error = DockerError
        self.control_timeout = ClientTimeout(total=CONTROL_SECONDS)
        with self._errors("准备失败；请确认本地引擎可用并显式构建镜像", image=self._config.image):
            self._client = Docker(url=self._endpoint, timeout=self.control_timeout)
            async with asyncio.timeout(CONTROL_SECONDS):
                info = await self._client.system.info()
                if info["OSType"] != "linux":
                    raise IrisSandboxError("Docker 模式只支持 Linux containers")
                image = await self._client.images.inspect(self._config.image)
            self._image_id = image["Id"]
            self._image_environment = dict(e.split("=", 1) for e in image["Config"].get("Env", []))
            if self._restored_snapshot:
                self.user = self._restored_snapshot.user
            elif os.name != "nt" and "docker desktop" not in info["OperatingSystem"].lower():
                self.user = f"{os.getuid()}:{os.getgid()}"

    async def create(self) -> None:
        """创建响应丢失时保留按名称回收的责任，明确拒绝时清除。"""
        if self.container is not None:
            return
        self._needs_stop = True
        with self._errors("容器创建失败"):
            try:
                self.container = await _control(self._client.containers.create(
                    self._container_config(), name=self._container_name
                ))
            except self._docker_error as error:
                if 400 <= error.status < 500:
                    self._needs_stop = False
                raise

    async def start(self) -> None:
        """启动已创建的容器。"""
        if not self._running:
            self._needs_stop = True
            with self._errors("容器启动失败"):
                await _control(self.container.start())
                self._running = True

    async def stop(self) -> None:
        """停止本实例容器，响应不确定时查询实际运行状态。"""
        if not self._needs_stop:
            return
        with self._errors("容器停止未确认"):
            if self.container is None:
                self.container = await _control(self._client.containers.get(self._container_name))
            try:
                await _control(self.container.stop(t=0, timeout=self.control_timeout))
            except self.driver_errors as error:
                if (await _control(self.container.show()))["State"]["Running"]:
                    raise IrisSandboxError("Docker 容器仍运行，停止未确认") from error
            self._running = self._needs_stop = False

    async def aclose(self) -> None:
        """删除已停止的容器并关闭客户端。"""
        await self.delete_container()
        await self.close_client()

    async def delete_container(self) -> None:
        """删除本实例容器，保留客户端供镜像清理。"""
        if self.container is not None:
            with self._errors("容器删除未完成"):
                await _control(self.container.delete(timeout=self.control_timeout))
                self.container = None
                self._running = self._needs_stop = False

    async def close_client(self) -> None:
        """关闭本实例的客户端。"""
        if self._client is not None:
            with self._errors("资源关闭未完成"):
                await _control(self._client.close())
                self._client = None

    async def freeze_for_snapshot(self) -> bool:
        """只暂停运行中的容器，响应丢失时收回本次暂停。"""
        if self.container is None:
            return False
        with self._errors("快照暂停失败"):
            state = (await _control(self.container.show()))["State"]
            if not state["Running"] or state["Paused"]:
                return False
            try:
                await _control(self.container.pause())
            except self.driver_errors:
                with self._errors("快照暂停状态无法确认", operation="unpause"):
                    state = (await _control(self.container.show()))["State"]
                await self.release_snapshot(paused_here=state["Paused"])
                raise
            return True

    async def release_snapshot(self, *, paused_here: bool) -> None:
        """只撤销本次暂停。"""
        if paused_here:
            with self._errors("快照解除暂停失败", operation="unpause"):
                await _control(self.container.unpause())

    async def commit_snapshot(self, *, source_id: str, snapshot_id: UUID) -> DockerSnapshot:
        """提交冻结容器，尚未创建时给确切基础镜像增加自有引用。"""
        from aiohttp import ClientTimeout

        repository, tag = f"iris-recovery/{source_id}", str(snapshot_id)
        with self._errors("快照镜像保存失败"):
            if self.container is None:
                config = self._container_config()
                host, writable = config["HostConfig"], self._workspace_writable
                image = self._image_id
                await _control(self._client.images.tag(image, repository, tag=tag))
            else:
                state = await _control(self.container.show())
                config, host, mounts = state["Config"], state["HostConfig"], state["Mounts"]
                writable = next(m["RW"] for m in mounts if m["Destination"] == "/workspace")
                saved = await self.container.commit(
                    repository=repository, tag=tag, pause=False, timeout=ClientTimeout(total=None)
                )
                image = saved["Id"]
            return DockerSnapshot.model_construct(
                image_ref=f"{repository}:{tag}", user=config["User"], workspace_writable=writable,
                working_dir=config["WorkingDir"], entrypoint=tuple(config["Entrypoint"]),
                command=tuple(config["Cmd"]), config=DockerConfig.model_construct(
                    image=image, endpoint=self._endpoint, network=host["NetworkMode"],
                    cpus=host["NanoCpus"] / 1_000_000_000, memory_mb=host["Memory"] // 2**20,
                    pids_limit=host["PidsLimit"],
                    environment=dict(e.split("=", 1) for e in config["Env"]),
                ),
            )

    async def prune_snapshot_images(
        self, *, source_id: str, keep_image_ref: str | None
    ) -> tuple[str, ...]:
        """只清理本环境的旧引用，延期处理活动容器依赖的镜像。"""
        prefix, deferred = f"iris-recovery/{source_id}:", []
        with self._errors("快照引用清理失败"):
            async with asyncio.timeout(CONTROL_SECONDS):
                active = (await self.container.show())["Image"] if self.container else None
                images = self._client.images
                for image in await images.list(filters={"reference": [prefix + "*"]}):
                    for ref in image["RepoTags"] or ():
                        if not ref.startswith(prefix) or ref == keep_image_ref:
                            continue
                        if image["Id"] == active:
                            deferred.append(ref)
                        else:
                            await images.delete(ref, force=False, noprune=True)
        return tuple(sorted(deferred))

    def _container_config(self) -> dict[str, Any]:
        cfg, restored = self._config, self._restored_snapshot
        env = cfg.environment
        if restored is None:
            path = self._image_environment.get("PATH", "/usr/local/bin:/usr/bin:/bin")
            env = self._image_environment | {
                "HOME": "/tmp", "PYTHONUSERBASE": "/tmp/.local", "PATH": f"/tmp/.local/bin:{path}",
            } | env
        return {
            "Image": cfg.image, "User": self.user, "Env": [f"{k}={v}" for k, v in env.items()],
            "Entrypoint": list(restored.entrypoint) if restored else ["sleep"],
            "Cmd": list(restored.command) if restored else ["infinity"],
            "WorkingDir": restored.working_dir if restored else "/workspace",
            "Labels": {"iris.sandbox": "true", "iris.command.owner": self._owner_id},
            "HostConfig": {
                "Mounts": [{"Type": "bind", "Source": str(self._workspace_root),
                            "Target": "/workspace", "ReadOnly": not self._workspace_writable}],
                "Privileged": False, "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges:true"],
                "Init": True, "AutoRemove": False, "RestartPolicy": {"Name": "no"},
                "NetworkMode": cfg.network, "NanoCpus": int(cfg.cpus * 1_000_000_000),
                "Memory": cfg.memory_mb * 2**20, "PidsLimit": cfg.pids_limit,
            },
        }

__all__ = ["DockerSandbox"]
