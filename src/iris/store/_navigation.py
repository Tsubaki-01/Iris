"""两种后端共用的有限导航页投影，不负责查询与过滤。"""

from ..exceptions import IrisRunStateError
from ..lifecycle.history import (
    ChildRunPage,
    ChildRunSummary,
    RunCursor,
    RunPage,
    SessionCursor,
    SessionPage,
    SessionSummary,
)
from ..lifecycle.models import RunSnapshot


def validate_event_cursor(after_sequence: int, limit: int | None) -> None:
    """检查事件起点和可选的严格正整数页长。"""
    if after_sequence < 0:
        raise IrisRunStateError("after_sequence 不能小于 0", after_sequence=after_sequence)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise IrisRunStateError("limit 必须是正整数", limit=limit)


def session_page(items: list[SessionSummary], limit: int) -> SessionPage:
    """将至多 limit+1 个候选投影为会话页。"""
    selected = tuple(items[:limit])
    cursor = (
        SessionCursor(selected[-1].latest_run_at, selected[-1].session_id)
        if len(items) > limit
        else None
    )
    return SessionPage(selected, cursor)


def run_page(items: list[RunSnapshot], limit: int) -> RunPage:
    """将至多 limit+1 个运行快照投影为运行页。"""
    selected = tuple(items[:limit])
    cursor = RunCursor(selected[-1].created_at, selected[-1].run_id) if len(items) > limit else None
    return RunPage(selected, cursor)


def child_run_page(items: list[ChildRunSummary], limit: int) -> ChildRunPage:
    """保留 child 身份与父工具关系，并生成下一页位置。"""
    selected = tuple(items[:limit])
    cursor = (
        RunCursor(selected[-1].run.created_at, selected[-1].run.run_id)
        if len(items) > limit
        else None
    )
    return ChildRunPage(selected, cursor)
