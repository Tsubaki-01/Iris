"""Runtime live streaming 事件与工具 effect guard 适配。"""

from dataclasses import dataclass
from typing import Literal, Protocol

from ..message import ModelStreamEvent
from ..tools import ToolResult

_RuntimeStreamEventKind = Literal[
    "context.compaction.started", "context.compaction.completed", "context.compaction.failed",
    "model.step.started", "model.event", "tool.preparing", "tool.started", "tool.completed",
]

@dataclass(frozen=True, slots=True)
class RuntimeStreamEvent:
    """Runtime 顺序产生的一条同进程 live fact。"""
    kind: _RuntimeStreamEventKind
    run_id: str
    session_id: str
    activation_id: str
    step_index: int
    model_event: ModelStreamEvent | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_ordinal: int | None = None
    tool_result: ToolResult | None = None

class RuntimeEventSink(Protocol):
    """同步接收 runtime live event 的最小协议。"""

    def emit(self, event: RuntimeStreamEvent) -> None:
        """同步发布一条 live event。"""
