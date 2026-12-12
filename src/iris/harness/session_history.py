"""基于 lifecycle store 的会话历史查询与独立分支。"""

from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from ..lifecycle import (
    ForkPointCursor,
    ForkPointPage,
    ForkSession,
    LifecycleStore,
    RunHistorySnapshot,
    SessionSnapshot,
)
from ..lifecycle.history import ChildRunPage, RunPage, SessionPage


def _iter_items(read: Callable[..., RunPage | ChildRunPage | SessionPage]) -> Iterator[Any]:
    """按存储游标遍历会话、运行或直接子运行。"""
    cursor = None
    while True:
        page = read(after=cursor)
        yield from page.items
        if (cursor := page.next_cursor) is None:
            return


class SessionHistory:
    """绑定 host 管理的 store，提供跨 run 的历史查询与 session 创建。"""
    def __init__(self, store: LifecycleStore) -> None:
        """复用与 runner 相同的 store，不接管其资源生命周期。"""
        self._store = store

    def list_fork_points(
        self, session_id: str, *, after: ForkPointCursor | None = None, limit: int = 50,
    ) -> ForkPointPage:
        """按创建时间与 run ID 升序分页查询终态顶层 run。"""
        return self._store.list_fork_points(session_id, after=after, limit=limit)

    def get_at_run(self, source_run_id: str) -> RunHistorySnapshot:
        """读取指定分支点末尾的已提交历史，不提供当前会话的 CAS revision。"""
        return self._store.load_session_at_run(source_run_id)

    def fork(self, source_run_id: str) -> SessionSnapshot:
        """自动生成新 session ID 并原子复制指定 run 的历史前缀。"""
        return self._store.fork_session(
            ForkSession(
                source_run_id=source_run_id, target_session_id=f"session_{uuid4().hex}",
                now=datetime.now(UTC),
            )
        )
