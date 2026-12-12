"""宿主命令、进程树停止与有限管道收尾。"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import sys
from collections.abc import Coroutine
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any, cast

from ..exceptions import IrisCommandCleanupError, IrisCommandError, IrisToolOutcomeUnknownError
from . import models
from ._python import PYTHON_LOADER_SOURCE, write_python_source
from .service import Backend, Call, failed

_CONTROL_SECONDS = 10.0
_TERM_GRACE_SECONDS = 0.5

@dataclass(slots=True, eq=False)
class _Call(Call, asyncio.SubprocessProtocol):
    """分开记录前台退出和管道关闭，后台进程继承管道时仍能及时返回。"""
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    exited: asyncio.Future[int] = field(default_factory=asyncio.Future)
    closed: asyncio.Future[None] = field(default_factory=asyncio.Future)
    transport: asyncio.SubprocessTransport | None = None
    termination: asyncio.Task[None] | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        """保存进程句柄。"""
        self.transport = cast(asyncio.SubprocessTransport, transport)

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        """持续排空输出。"""
        self.output.append(fd, data)

    def pipe_connection_lost(self, fd: int, exc: Exception | None) -> None:
        """记录异常关闭导致的输出不完整。"""
        if exc is not None:
            self.output.mark_truncated("stream_error")

    def process_exited(self) -> None:
        """以进程句柄记录实际退出码。"""
        self.exited.set_result(cast(int, self.transport.get_returncode()))

    def connection_lost(self, exc: Exception | None) -> None:
        """确认输出资源关闭。"""
        if exc is not None:
            self.output.mark_truncated("stream_error")
        self.closed.set_result(None)

async def _completed(event: asyncio.Future[Any], timeout: float) -> bool:
    done, _ = await asyncio.wait((event,), timeout=timeout)
    return bool(done)

async def _wait_all(*operations: Coroutine[Any, Any, object]) -> None:
    for result in await asyncio.gather(*operations, return_exceptions=True):
        if isinstance(result, BaseException):
            raise result

class NativeCommandService(Backend[_Call]):
    """宿主按会话停止，单条命令超时只终止自己的进程树。"""
    mode = models.CommandMode.NATIVE
    _call_type = _Call

    async def _close(self) -> None:
        sessions = {call.scope.session_id for call in self._calls} | self._stops.keys()
        await _wait_all(*(self.stop(models.CommandScope("", s)).wait_drained() for s in sessions))

    async def _execute_call(self, call: _Call) -> models.CommandOutcome:
        source = None
        try:
            try:
                payload = call.request.payload
                if isinstance(payload, models.PythonCode):
                    source = await asyncio.to_thread(write_python_source, payload.code)
                if not call.stopping.done():
                    await self._launch(call, source)
            except (OSError, NotImplementedError) as error:
                raise IrisCommandError(
                    "Native 程序无法准备或启动，请确认宿主支持 asyncio subprocess",
                    started=False, error=str(error),
                ) from error
            finally:
                call.ready.set()
            if call.transport is not None:
                done, _ = await asyncio.wait(
                    (call.exited, call.stopping), timeout=call.request.timeout_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    call.status = models.CommandStatus.TIMED_OUT
                    await self._terminate(call)
            await call.confirm_stop()
            if call.transport is not None and call.status is None:
                call.status, call.exit_code = models.CommandStatus.EXITED, call.exited.result()
            await self._release_call(call)
            return self._outcome(call)
        except IrisCommandCleanupError as error:
            raise IrisToolOutcomeUnknownError(
                "Native 前台或必要收尾状态无法确认", stop_receipt=call.receipt, **error.context
            ) from error
        finally:
            if call.transport is None:
                self._calls.discard(call)
            if source is not None:
                try:
                    await asyncio.to_thread(source.unlink, missing_ok=True)
                except OSError:
                    logging.getLogger(__name__).debug("Native 临时源码删除失败", exc_info=True)

    async def _launch(self, call: _Call, source: Path | None) -> None:
        loop = asyncio.get_running_loop()
        request = call.request
        with ExitStack() as stack:
            options: dict[str, Any] = {
                "cwd": request.cwd, "stdin": subprocess.DEVNULL,
                "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
            }
            if request.stdin is not None:
                stdin = stack.enter_context(TemporaryFile())
                stdin.write(request.stdin)
                stdin.seek(0)
                options["stdin"] = stdin
            if os.name == "nt":
                options["creationflags"] = subprocess.CREATE_NO_WINDOW
            else:
                options["start_new_session"] = True
            if isinstance(request.payload, models.PythonCode):
                args = [sys.executable, "-X", "utf8", "-u", "-c", PYTHON_LOADER_SOURCE, str(source)]
            elif os.name == "nt":
                # cmd /d 禁用 AutoRun，直接传原文避免 subprocess_exec 再次转义。
                exe = str(Path(os.environ["SystemRoot"]) / "System32" / "cmd.exe")
                await loop._make_subprocess_transport(  # type: ignore[attr-defined]
                    protocol=call, args=f'"{exe}" /d /s /c "{request.payload.command}"',
                    shell=False, bufsize=0, executable=exe, **options,
                )
                return
            else:
                args = ["/bin/sh", "-c", request.payload.command]
            await loop.subprocess_exec(lambda: call, *args, **options)

    async def _physical_stop(self, calls: tuple[_Call, ...]) -> None:
        async def stop(call: _Call) -> None:
            await call.ready.wait()
            if call.transport is not None and not call.exited.done():
                call.status = models.CommandStatus.CANCELLED
                await self._terminate(call)
        await _wait_all(*(stop(call) for call in calls))

    async def _terminate(self, call: _Call) -> None:
        if call.termination is None or failed(call.termination):
            call.termination = asyncio.create_task(self._terminate_process(call))
        try:
            await asyncio.shield(call.termination)
        except (OSError, TimeoutError) as error:
            raise IrisCommandCleanupError("Native 停止操作未完成", error=str(error)) from error

    async def _terminate_process(self, protocol: _Call) -> None:
        if protocol.exited.done():
            return
        pid = protocol.transport.get_pid()
        if os.name == "nt":
            with suppress(OSError, subprocess.TimeoutExpired):
                await asyncio.to_thread(
                    subprocess.run, ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW, timeout=_CONTROL_SECONDS,
                )
            if not protocol.exited.done():
                with suppress(ProcessLookupError):
                    protocol.transport.kill()
        else:
            now = asyncio.get_running_loop().time
            deadline = now() + _TERM_GRACE_SECONDS
            with suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGTERM)
            await _completed(protocol.exited, _TERM_GRACE_SECONDS)
            # shell 退出后仍给同组存活后代完整的 TERM 宽限期。
            with suppress(ProcessLookupError):
                os.killpg(pid, 0)
                await asyncio.sleep(max(0, deadline - now()))
                os.killpg(pid, signal.SIGKILL)
        if not await _completed(protocol.exited, _CONTROL_SECONDS):
            raise IrisCommandCleanupError("无法确认 Native 前台退出", pid=pid)

    async def _release_call(self, call: _Call) -> None:
        if call.transport is not None:
            # connection_lost 在前台退出且所有管道关闭后触发；超时主动关闭继承管道。
            if not await _completed(call.closed, 1):
                call.output.mark_truncated("drain_timeout")
            call.transport.close()
            if not await _completed(call.closed, _CONTROL_SECONDS):
                raise IrisCommandCleanupError("Native 输出 transport 无法关闭")
        self._calls.discard(call)

__all__ = ["NativeCommandService"]
