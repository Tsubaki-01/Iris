"""共享 Docker 沙箱中的受控命令调用与停止结算。"""
from __future__ import annotations

import asyncio
import io
import logging
import tarfile
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .. import exceptions as errors
from ..sandbox import DockerConfig
from ..sandbox.docker import CONTROL_SECONDS, DockerSandbox
from ..sandbox.snapshot import DockerSnapshot
from . import models
from ._output import OutputBuffer
from ._python import PYTHON_LOADER_SOURCE
from .service import Backend, Call, failed, finish

if TYPE_CHECKING:
    from aiodocker.execs import Exec
    from aiodocker.stream import Stream

_POLL_SECONDS = 0.05
_READ_RESULT = "import pathlib,sys;sys.stdout.write(pathlib.Path(sys.argv[1]).read_text())"
_DELETE_RESULT = "import pathlib,sys;pathlib.Path(sys.argv[1]).unlink(missing_ok=True)"
_HELPER = files("iris.command").joinpath("_container_helper.py").read_text(encoding="utf-8")

class _CommandResult(BaseModel):
    """容器结果文件进入宿主时校验一次。"""
    model_config = ConfigDict(extra="forbid")
    reason: Literal["exited", "timed_out"]
    returncode: int = Field(strict=True)

@dataclass(slots=True, eq=False)
class _Call(Call):
    """开始接收输出流即表示命令已派发，此后失败需区分已知与未知结果。"""
    stream: Stream | None = None
    reader: asyncio.Task[None] | None = None
    source_path: str | None = None
    stdin_path: str | None = None

@contextmanager
def _translate(*, cleanup: bool = False, preparing: bool = False) -> Iterator[None]:
    try:
        yield
    except errors.IrisSandboxError as error:
        if cleanup or error.context.get("operation") == "unpause":
            raise errors.IrisCommandCleanupError(error.message, **error.context) from error
        details = {"started": False} if preparing else {}
        raise errors.IrisCommandError(error.message, **details, **error.context) from error

class DockerCommandService(Backend[_Call]):
    """一个 root 共享一个惰性容器，所有会话加入同一物理停止。"""
    mode = models.CommandMode.DOCKER
    _call_type = _Call

    def __init__(
        self, workspace_root: Path, config: DockerConfig, *, workspace_writable: bool
    ) -> None:
        super().__init__(workspace_root)
        self._sandbox = DockerSandbox(
            workspace_root, config, workspace_writable=workspace_writable, owner_id=self._service_id
        )
        self._prepare_task: asyncio.Task[None] | None = None
        self._control_lock = asyncio.Lock()
        self._snapshot_retention: tuple[str, str | None] | None = None

    @classmethod
    def from_snapshot(cls, workspace_root: Path, snapshot: DockerSnapshot) -> DockerCommandService:
        """使用已保存的环境参数，恢复时仍按需启动。"""
        writable = snapshot.workspace_writable
        service = cls(workspace_root, snapshot.config, workspace_writable=writable)
        service._sandbox = DockerSandbox(
            workspace_root, snapshot.config, workspace_writable=writable,
            owner_id=service._service_id, restored_snapshot=snapshot,
        )
        return service

    @asynccontextmanager
    async def snapshot(self, *, source_id: str, snapshot_id: UUID) -> AsyncIterator[DockerSnapshot]:
        """序列化冻结和发布，已派发的提交完成后才能解除暂停。"""
        await self.prepare()
        async with self._control_lock:
            self._check_open()
            self._snapshot_retention = self._snapshot_retention or (source_id, None)
            paused = False

            async def create() -> DockerSnapshot:
                nonlocal paused
                with _translate():
                    paused = await self._sandbox.freeze_for_snapshot()
                    return await self._sandbox.commit_snapshot(
                        source_id=source_id, snapshot_id=snapshot_id
                    )

            async def release() -> None:
                await asyncio.gather(task, return_exceptions=True)
                if isinstance(error := task.exception(), errors.IrisCommandCleanupError):
                    raise error
                with _translate(cleanup=True):
                    await self._sandbox.release_snapshot(paused_here=paused)

            task = asyncio.create_task(create())
            published = False
            try:
                yield await asyncio.shield(task)
                published = True
            finally:
                if await finish(asyncio.create_task(release())) and published:
                    raise asyncio.CancelledError

    def adopt_snapshot_retention(self, *, source_id: str, keep_image_ref: str) -> None:
        """记录上层已经发布的唯一镜像引用。"""
        self._snapshot_retention = (source_id, keep_image_ref)

    async def prune_snapshot_images(
        self, *, source_id: str, keep_image_ref: str | None
    ) -> tuple[str, ...]:
        """串行清理本环境的旧引用。"""
        await self.prepare()
        async with self._control_lock:
            with _translate():
                return await self._sandbox.prune_snapshot_images(
                    source_id=source_id, keep_image_ref=keep_image_ref
                )

    async def prepare(self) -> None:
        """只准备一次驱动和镜像。"""
        self._check_open()
        if self._prepare_task is None:
            self._prepare_task = asyncio.create_task(self._sandbox.prepare())
            self._prepare_task.add_done_callback(failed)
        with _translate(preparing=True):
            await asyncio.shield(self._prepare_task)

    async def _close(self) -> None:
        if self._prepare_task:
            await asyncio.gather(self._prepare_task, return_exceptions=True)
        await self.stop(models.CommandScope("", "")).wait_drained()
        with _translate(cleanup=True):
            await self._sandbox.delete_container()
            if self._snapshot_retention:
                source_id, keep = self._snapshot_retention
                await self._sandbox.prune_snapshot_images(source_id=source_id, keep_image_ref=keep)
            await self._sandbox.close_client()

    async def _physical_stop(self, calls: tuple[_Call, ...]) -> None:
        async with self._control_lock:
            with _translate(cleanup=True):
                await self._sandbox.stop()

    async def _admit(self, scope: models.CommandScope) -> None:
        # 持锁登记，启动完成后在 _execute_call 释放。排队期间不持有命令资源。
        while True:
            await super()._admit(scope)
            await self._control_lock.acquire()
            if not self._stops and self._close_task is None:
                return
            self._control_lock.release()

    async def _launch(self, call: _Call, result_path: str) -> Exec | None:
        sandbox, request = self._sandbox, call.request
        for action in (sandbox.create, sandbox.start):
            if call.stopping.done():
                return None
            await action()
        if call.stopping.done():
            return None
        container = sandbox.container
        payload = request.payload
        uploads: dict[str, bytes] = {}
        if isinstance(payload, models.PythonCode):
            call.source_path = f"/tmp/iris-python-{uuid4().hex}.py"
            uploads[call.source_path] = payload.code.encode()
            kind, value = "python", call.source_path
        else:
            kind, value = "shell", payload.command
        if request.stdin is not None:
            call.stdin_path = f"/tmp/iris-stdin-{uuid4().hex}.bin"
            uploads[call.stdin_path] = request.stdin
        if uploads:
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w") as archive:
                for path, content in uploads.items():
                    entry = tarfile.TarInfo(PurePosixPath(path).name)
                    entry.size, entry.mode = len(content), 0o444
                    entry.uid, entry.gid = map(int, sandbox.user.split(":"))
                    archive.addfile(entry, io.BytesIO(content))
            async with asyncio.timeout(CONTROL_SECONDS):
                await container.put_archive("/tmp", data.getvalue())
            if call.stopping.done():
                return None
        cwd = PurePosixPath("/workspace", request.cwd.relative_to(self._workspace_root).as_posix())
        async with asyncio.timeout(CONTROL_SECONDS):
            execution = await container.exec(
                ["python", "-c", _HELPER, PYTHON_LOADER_SOURCE, kind, value,
                 str(request.timeout_seconds), call.stdin_path or "", result_path],
                stdin=False, tty=False, workdir=str(cwd), user=sandbox.user,
            )
            if call.stopping.done():
                return None
            call.stream = execution.start(detach=False, timeout=sandbox.control_timeout)
            await call.stream.__aenter__()
        call.reader = asyncio.create_task(self._consume(call.stream, call.output))
        return execution

    async def _execute_call(self, call: _Call) -> models.CommandOutcome:
        path = f"/tmp/iris-command-{uuid4().hex}.json"
        try:
            try:
                execution = await self._launch(call, path)
            finally:
                self._control_lock.release()
            if execution is not None:
                await self._monitor(execution, call, path)
            await call.confirm_stop()
            await self._release_call(call)
        except (
            *self._sandbox.driver_errors, ValidationError,
            errors.IrisCommandError, errors.IrisSandboxError,
        ) as error:
            owns_stop = not call.stopping.done()
            if owns_stop:
                self.stop(call.scope)
            cleanup = None
            try:
                await call.confirm_stop()
            except errors.IrisCommandCleanupError as failure:
                if owns_stop:
                    cleanup = failure
            try:
                await self._release_call(call)
            except errors.IrisCommandCleanupError as failure:
                cleanup = failure
            if cleanup and (call.status is not None or call.stream is None):
                details = dict(cleanup.context)
                if call.stream is None:
                    details["started"] = False
                raise errors.IrisCommandCleanupError(
                    cleanup.message, command_outcome=self._outcome(call) if call.status else None,
                    **details,
                ) from cleanup
            if call.status is None:
                if call.stream is None:
                    raise errors.IrisCommandError(
                        "Docker 命令尚未启动，环境控制失败", started=False, error=str(error)
                    ) from error
                raise errors.IrisToolOutcomeUnknownError(
                    "Docker 命令执行结果无法确认", stop_receipt=call.receipt, error=str(error)
                ) from error
        return self._outcome(call)

    async def _monitor(self, execution: Exec, call: _Call, path: str) -> None:
        # 容器助手负责业务期限，宿主额外预留进程组与控制请求的收尾时间。
        async with asyncio.timeout(call.request.timeout_seconds + 1 + 2 * CONTROL_SECONDS):
            while not call.stopping.done():
                if call.reader.done():
                    call.reader.result()
                async with asyncio.timeout(CONTROL_SECONDS):
                    if not (await execution.inspect())["Running"]:
                        break
                await asyncio.sleep(_POLL_SECONDS)
        if call.stopping.done():
            return
        try:
            await asyncio.wait_for(call.reader, 1)
        except TimeoutError:
            call.output.mark_truncated("drain_timeout")
        if (payload := await self._control_exec(_READ_RESULT, path)) is not None:
            result = _CommandResult.model_validate_json(payload)
            call.status = models.CommandStatus(result.reason)
            if call.status is models.CommandStatus.EXITED:
                call.exit_code = result.returncode
            try:
                await self._control_exec(_DELETE_RESULT, path)
            except self._sandbox.driver_errors + (errors.IrisCommandError,):
                logging.getLogger(__name__).debug("临时结果文件删除失败", exc_info=True)

    async def _consume(self, stream: Stream, output: OutputBuffer) -> None:
        try:
            while (message := await stream.read_out()) is not None:
                output.append(message.stream, message.data)
        except self._sandbox.driver_errors:
            output.mark_truncated("stream_error")
            raise

    async def _control_exec(self, source: str, path: str) -> str | None:
        async with self._control_lock:
            if self._stops:
                return None
            stream = None
            try:
                async with asyncio.timeout(CONTROL_SECONDS):
                    execution = await self._sandbox.container.exec(
                        ["python", "-c", source, path], stdin=False, tty=False,
                        user=self._sandbox.user,
                    )
                    if self._stops:
                        return None
                    stream = execution.start(detach=False, timeout=self._sandbox.control_timeout)
                    await stream.__aenter__()
                    output = OutputBuffer()
                    await self._consume(stream, output)
                    while (state := await execution.inspect())["Running"]:
                        await asyncio.sleep(_POLL_SECONDS)
                    if state["ExitCode"]:
                        raise errors.IrisCommandError(
                            "Docker 临时结果控制失败", error=output.stderr
                        )
                    return output.stdout
            finally:
                if stream is not None:
                    async with asyncio.timeout(CONTROL_SECONDS):
                        await stream.close()

    async def _release_call(self, call: _Call) -> None:
        if call.reader is not None:
            if not call.reader.done():
                call.output.mark_truncated("stream_closed")
                call.reader.cancel()
            await asyncio.gather(call.reader, return_exceptions=True)
        if call.stream is not None:
            try:
                async with asyncio.timeout(CONTROL_SECONDS):
                    await call.stream.close()
            except self._sandbox.driver_errors as exc:
                raise errors.IrisCommandCleanupError(
                    "Docker 输出流关闭失败", error=str(exc)
                ) from exc
        self._calls.discard(call)

__all__ = ["DockerCommandService"]
