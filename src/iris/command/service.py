"""命令服务协议与两个后端共享的调用、停止、排空生命周期。"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from ..exceptions import IrisCommandError
from . import models
from ._output import OutputBuffer
from .config import CommandConfig


class StopOperation(Protocol):
    """一次停止的两个完成点，避免工具 body 等待自身排空。"""
    async def wait_stopped(self) -> models.CommandStopReceipt:
        """等待物理停止确认，不要求旧工具 body 全部返回。"""
    async def wait_drained(self) -> models.CommandStopReceipt:
        """等待物理停止与本次旧调用收尾，随后允许新的执行。"""

class CommandService(Protocol):
    """root 拥有的命令资源；不自行提交 run 或工具历史。"""
    async def prepare(self) -> None:
        """准备一次后端资源，Native 不探测 Docker。"""
    async def execute(
        self, scope: models.CommandScope, request: models.CommandRequest
    ) -> models.CommandOutcome:
        """执行已解析的 shell/Python 请求，返回确认事实或抛出 unknown。"""
    def stop(self, scope: models.CommandScope) -> StopOperation:
        """立即登记并调度/加入停止，返回可独立等待的操作。"""
    async def wait_drained(self, receipt: models.CommandStopReceipt) -> None:
        """等待既有停止操作排空，不能据此再次停止新环境。"""
    async def aclose(self) -> None:
        """清理本服务拥有的资源；失败后允许继续清理。"""

@dataclass(frozen=True, slots=True)
class CommandBinding:
    """root 选定的配置、资源服务与环境说明，不在工具内重新装配。"""
    config: CommandConfig
    service: CommandService
    environment: models.CommandEnvironment

def failed(task: asyncio.Task[Any]) -> bool:
    """消费后台异常，重试时区分进行中、成功和失败。"""
    return task.done() and not task.cancelled() and task.exception() is not None

async def finish(task: asyncio.Task[None]) -> bool:
    """不可中断地等待清理，返回等待期间是否收到取消。"""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    return cancelled

@dataclass(slots=True, eq=False)
class Call:
    """资源按调用实例持有，停止通知同时唤醒正在等待前台的调用。"""
    scope: models.CommandScope
    request: models.CommandRequest
    started: float = field(default_factory=lambda: asyncio.get_running_loop().time())
    output: OutputBuffer = field(default_factory=OutputBuffer)
    body: asyncio.Task[models.CommandOutcome] = field(init=False)
    stopping: asyncio.Future[StopOperation] = field(default_factory=asyncio.Future)
    cancelled: bool = False
    receipt: models.CommandStopReceipt | None = None
    status: models.CommandStatus | None = None
    exit_code: int | None = None

    async def confirm_stop(self) -> None:
        """只等待物理停止，排空依赖本次调用自身退出。"""
        if self.stopping.done():
            self.receipt = await self.stopping.result().wait_stopped()

class _Stop[C: Call]:
    """停止登记时冻结调用集合，重复等待或重试沿用原收据。"""
    def __init__(self, owner: Backend[C], key: str) -> None:
        self.owner, self.key = owner, key
        self.receipt = models.CommandStopReceipt(owner._service_id, uuid4().hex)
        self.calls = tuple(c for c in owner._calls if owner._group(c.scope) == key)
        for call in self.calls:
            call.stopping.set_result(self)
        self._stopped = asyncio.create_task(owner._physical_stop(self.calls))
        self._drained = asyncio.create_task(self._drain())
        self._drained.add_done_callback(failed)

    def retry(self) -> None:
        """只重试失败的步骤，不重复已确认的物理停止。"""
        if failed(self._drained):
            if failed(self._stopped):
                self._stopped = asyncio.create_task(self.owner._physical_stop(self.calls))
            self._drained = asyncio.create_task(self._drain())
            self._drained.add_done_callback(failed)

    async def _drain(self) -> None:
        await self.wait_stopped()
        await asyncio.gather(*(call.body for call in self.calls), return_exceptions=True)
        for call in self.calls:
            if call in self.owner._calls:
                await self.owner._release_call(call)
        del self.owner._stops[self.key]

    async def wait_stopped(self) -> models.CommandStopReceipt:
        """等待进程或容器停止。"""
        await asyncio.shield(self._stopped)
        return self.receipt

    async def wait_drained(self) -> models.CommandStopReceipt:
        """等待所有旧调用和资源收尾。"""
        await asyncio.shield(self._drained)
        return self.receipt

class Backend[C: Call](ABC):
    """共享调用生命周期，具体后端决定准入时点与物理停止范围。"""
    mode: models.CommandMode
    _call_type: type[C]

    def __init__(self, workspace_root: Path) -> None:
        self._workspace_root = workspace_root
        self._service_id = uuid4().hex
        self._calls: set[C] = set()
        self._stops: dict[str, _Stop[C]] = {}
        self._close_task: asyncio.Task[None] | None = None

    def _check_open(self) -> None:
        if self._close_task is not None:
            raise IrisCommandError(f"{self.mode.title()} 执行服务正在关闭", started=False)

    def _group(self, scope: models.CommandScope) -> str:
        return scope.session_id if self.mode is models.CommandMode.NATIVE else ""

    def _outcome(self, call: C, stderr: str = "") -> models.CommandOutcome:
        output = call.output
        status = models.CommandStatus
        stopped = status.CANCELLED if call.cancelled else status.ENVIRONMENT_INTERRUPTED
        return models.CommandOutcome(
            self.mode, call.status or stopped, call.exit_code,
            output.stdout, stderr or output.stderr, output.stats,
            asyncio.get_running_loop().time() - call.started,
            call.request.cwd.relative_to(self._workspace_root).as_posix(), call.receipt,
        )

    async def prepare(self) -> None:
        """原生后端只需确认服务仍开放。"""
        self._check_open()

    async def _admit(self, scope: models.CommandScope) -> None:
        while pending := self._stops.get(self._group(scope)):
            await pending.wait_drained()
        self._check_open()

    async def execute(
        self, scope: models.CommandScope, request: models.CommandRequest
    ) -> models.CommandOutcome:
        """排队可取消，登记后的启动和收尾由后端保护。"""
        call = self._call_type(scope, request)
        await self.prepare()
        try:
            await self._admit(scope)
        except asyncio.CancelledError:
            call.status = models.CommandStatus.CANCELLED
            native = self.mode is models.CommandMode.NATIVE
            return self._outcome(call, "命令尚未启动，等待停止时被取消" if native else "")
        self._calls.add(call)
        call.body = asyncio.create_task(self._execute_call(call))
        while not call.body.done():
            try:
                await asyncio.shield(call.body)
            except asyncio.CancelledError:
                if not call.body.done() and call in self._calls:
                    self.stop(call.scope)
        return call.body.result()

    def stop(self, scope: models.CommandScope) -> StopOperation:
        """同组只启动一次停止，区分主动取消和连带中断。"""
        key = self._group(scope)
        if (operation := self._stops.get(key)) is None:
            operation = self._stops[key] = _Stop(self, key)
        else:
            operation.retry()
        for call in operation.calls:
            if call.scope.session_id == scope.session_id:
                call.cancelled = True
        return operation

    async def wait_drained(self, receipt: models.CommandStopReceipt) -> None:
        """旧收据只关联原操作，不能停止后续调用。"""
        for operation in self._stops.values():
            if operation.receipt == receipt:
                operation.retry()
                await operation.wait_drained()
                return

    async def aclose(self) -> None:
        """关闭准入并共享收尾任务，失败可再次关闭。"""
        if self._close_task is None or failed(self._close_task):
            self._close_task = asyncio.create_task(self._close())
        await finish(self._close_task)

    @abstractmethod
    async def _execute_call(self, call: C) -> models.CommandOutcome: ...
    @abstractmethod
    async def _physical_stop(self, calls: tuple[C, ...]) -> None: ...
    @abstractmethod
    async def _release_call(self, call: C) -> None: ...
    @abstractmethod
    async def _close(self) -> None: ...

__all__ = ["CommandService", "CommandBinding", "StopOperation"]
