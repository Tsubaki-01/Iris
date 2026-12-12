"""同进程的流式事件及发布接口。"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from ..goal.models import GoalChanged
from ..lifecycle import RunErrorInfo, RunEvent
from ..lifecycle.history import RunLineage
from ..runtime import RuntimeEventSink, RuntimeStreamEvent
from .maintenance import MaintenanceChanged

if TYPE_CHECKING:
    from .session_manager import SubmissionEvent


@dataclass(frozen=True, slots=True)
class SessionSubmissionEvent:
    """为输入事件附上所属会话。"""
    session_id: str
    event: SubmissionEvent

@dataclass(frozen=True, slots=True)
class CommandCleanupFailed:
    """执行环境清理失败，Run 仍等待结算。"""
    run_id: str
    session_id: str
    error: RunErrorInfo

@dataclass(frozen=True, slots=True)
class SubagentLinked:
    """子任务准入时已提交的父子关系。"""
    lineage: RunLineage


type UnscopedLiveFact = (
    RuntimeStreamEvent | RunEvent | SessionSubmissionEvent | CommandCleanupFailed
    | GoalChanged | SubagentLinked | MaintenanceChanged
)

@dataclass(frozen=True, slots=True)
class LineagedLiveFact:
    """原事实及固定 lineage；不改写原 run/session 身份。"""
    fact: UnscopedLiveFact
    lineage: RunLineage


type LiveFact = UnscopedLiveFact | LineagedLiveFact

class LivePublisher(Protocol):
    """同步接收运行或会话事件。"""
    def publish(self, fact: LiveFact) -> None:
        """发布一条事件。"""

@dataclass(frozen=True, slots=True)
class _RuntimeLiveSink(RuntimeEventSink):
    """把 runtime sink 调用直接委托给 harness publisher。"""
    publish: Callable[[LiveFact], None]

    def emit(self, event: RuntimeStreamEvent) -> None:
        """把 runtime live event 原样发布。"""
        self.publish(event)

@dataclass(frozen=True, slots=True)
class _LineagePublisher:
    """Child 借用的 publisher，在发布时补充已固定的关系。"""
    publisher: LivePublisher
    lineage: RunLineage

    def publish(self, fact: LiveFact) -> None:
        """嵌套 child 已携带自身关系时原样转交。"""
        self.publisher.publish(
            fact if isinstance(fact, LineagedLiveFact) else LineagedLiveFact(fact, self.lineage)
        )

logger = logging.getLogger(__name__)

class RunEventObserver(Protocol):
    """接收已经由权威 store 提交的 ordered run event。"""
    async def on_event(self, event: RunEvent) -> None:
        """处理一个不可变 committed event。"""

class _RunEventCollector:
    """供 runner 与 commit port 共享的唯一事件去重 owner。"""
    def __init__(self, callback: Callable[[RunEvent], None] | None = None) -> None:
        self.events: list[RunEvent] = []
        self._keys: set[tuple[str, int]] = set()
        self._delivery_offset = 0
        self._callback = callback

    def take_pending_events(self) -> list[RunEvent]:
        """把尚未交给异步 observer 的部分移交一次，重试不重送旧批次。"""
        pending = self.events[self._delivery_offset :]
        self._delivery_offset = len(self.events)
        return pending

    def record(self, events: Sequence[RunEvent], *, relay: bool = True) -> None:
        """仅检查本批事件的键，并在首次收集时隔离执行同步回调。"""
        for event in events:
            key = (event.run_id, event.sequence)
            if key in self._keys:
                continue
            self._keys.add(key)
            self.events.append(event)
            if relay and self._callback is not None:
                try:
                    self._callback(event)
                except Exception:
                    logger.exception(
                        "durable event callback 处理失败",
                        extra={"run_id": event.run_id, "sequence": event.sequence},
                    )
