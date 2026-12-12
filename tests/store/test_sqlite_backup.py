"""Lifecycle 整库备份保留身份和独立可写副本。"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from iris.exceptions import IrisRunPersistenceError
from iris.store import InMemoryLifecycleStore, SQLiteStore

from .test_lifecycle_store_contract import _complete_history_turn


@pytest.mark.parametrize("memory", [False, True])
def test_backup_preserves_complete_runs_and_source(tmp_path: Path, memory: bool) -> None:
    store = InMemoryLifecycleStore() if memory else SQLiteStore(tmp_path / "live.sqlite")
    first = _complete_history_turn(store, run_id="a", session_id="first")
    second = _complete_history_turn(store, run_id="b", session_id="second")
    backup = tmp_path / "snapshot/lifecycle.sqlite"
    store.backup(backup)
    saved = SQLiteStore(backup)
    assert saved.source_id == store.source_id
    assert saved.load_run("a") == first
    assert saved.load_run("b") == second
    assert saved.load_session("first") == store.load_session("first")
    _complete_history_turn(store, run_id="c", session_id="first")
    assert saved.load_session("first").revision < store.load_session("first").revision


def test_backup_rejects_source_path(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "live.sqlite")
    with pytest.raises(IrisRunPersistenceError):
        store.backup(store.path)


@pytest.mark.parametrize("factory", [InMemoryLifecycleStore, lambda: SQLiteStore(":memory:")])
def test_shared_memory_connection_serializes_transactions(
    factory: Callable[[], InMemoryLifecycleStore | SQLiteStore],
) -> None:
    """不同线程共用同一内存实例，所有会话均可从主线程读回。"""
    store = factory()

    def turn(i: int) -> str:
        return _complete_history_turn(store, run_id=str(i), session_id=str(i)).run_id

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(turn, range(12)))
    assert {item.session_id for item in store.list_sessions().items} == set(ids)
    assert all(store.load_session_header(sid).message_count == 2 for sid in ids)
