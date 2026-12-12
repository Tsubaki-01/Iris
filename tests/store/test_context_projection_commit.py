"""正文投影在发送前原子采用，保持原文、窗口背景和模型 reservation。"""

import sqlite3
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from iris.exceptions import IrisRunConflictError, IrisRunPersistenceError, IrisRunStateError
from iris.lifecycle import (
    CommitContextProjection,
    FinishRun,
    ForkSession,
    LifecycleStore,
    ReserveModelStep,
    RunCheckpoint,
    RunCommit,
    RunErrorInfo,
    RunStopReason,
    SessionContextWindow,
    SessionToolResultProjection,
)
from iris.message import Msg, ToolUseBlock
from iris.store import InMemoryLifecycleStore, SQLiteStore

from .test_run_input_commit import NOW, _input_command


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> LifecycleStore:
    """两个后端执行相同的投影采用契约。"""
    return (
        SQLiteStore(tmp_path / "projection.db")
        if request.param == "sqlite"
        else InMemoryLifecycleStore()
    )


def _ready(store: LifecycleStore) -> RunCommit:
    command = replace(
        _input_command(store),
        message_delta=[
            Msg.user("input"),
            Msg.assistant([ToolUseBlock(id="read", name="read")]),
            Msg.tool_result(tool_use_id="read", name="read", content="original" * 100),
        ],
    )
    current = store.commit_run_input(command)
    return store.reserve_model_step(
        ReserveModelStep(
            run_id=current.run.run_id,
            expected_run_revision=current.run.revision,
            activation_id=command.activation_id,
            now=NOW,
        )
    ).commit


def _command(current: RunCommit) -> CommitContextProjection:
    checkpoint = cast(RunCheckpoint, current.checkpoint)
    return CommitContextProjection(
        run_id=current.run.run_id,
        expected_run_revision=current.run.revision,
        activation_id=cast(str, current.run.current_activation_id),
        expected_session_revision=checkpoint.session_revision,
        additions=(SessionToolResultProjection(message_index=2, block_index=0, text="result:2:0"),),
        checkpoint=checkpoint.model_copy(
            update={
                "sequence": checkpoint.sequence + 1,
                "session_revision": checkpoint.session_revision + 1,
            }
        ),
        now=NOW,
    )


def test_projection_commit_preserves_history_usage_and_memory(store: LifecycleStore) -> None:
    """同一事务只采用替换记录与对应版本，重开 SQLite 后保持一致。"""
    ready = _ready(store)
    before = store.load_session("session")
    events = store.list_events(ready.run.run_id)
    command = _command(ready)
    committed = store.commit_context_projection(command)
    after = store.load_session("session")
    assert after.messages == before.messages
    assert after.compaction == before.compaction
    assert after.context_window == before.context_window.model_copy(
        update={"result_projections": command.additions}
    )
    assert after.revision == before.revision + 1 == committed.session_revision
    assert committed.run.revision == ready.run.revision + 1
    assert committed.run.usage == ready.run.usage
    assert committed.checkpoint == command.checkpoint
    assert committed.checkpoint.engine_cursor == ready.checkpoint.engine_cursor
    assert committed.run.checkpoint_sequence == command.checkpoint.sequence
    assert store.list_events(ready.run.run_id) == events
    if isinstance(store, SQLiteStore):
        assert SQLiteStore(store.path).load_session("session") == after

    with pytest.raises(IrisRunStateError, match="投影"):
        store.commit_context_projection(_command(committed))
    assert store.load_session("session") == after


@pytest.mark.parametrize("mismatch", ["session", "fence", "checkpoint"])
def test_failed_projection_commit_preserves_all_state(store: LifecycleStore, mismatch: str) -> None:
    """旧快照和无效 checkpoint 均不能发布候选投影。"""
    ready = _ready(store)
    before = store.load_session("session")
    command = _command(ready)
    if mismatch == "session":
        command = replace(command, expected_session_revision=0)
    elif mismatch == "fence":
        command = replace(command, activation_id="stale")
    else:
        command = replace(
            command, checkpoint=command.checkpoint.model_copy(update={"sequence": 99})
        )
    with pytest.raises(IrisRunConflictError):
        store.commit_context_projection(command)
    assert store.load_session("session") == before
    assert store.load_run(ready.run.run_id) == ready.run
    assert store.load_checkpoint(ready.run.run_id) == ready.checkpoint


def test_fork_starts_its_own_projection_window(store: LifecycleStore) -> None:
    """分支复制原始前缀，首建窗口由分支独立采用。"""
    committed = store.commit_context_projection(_command(_ready(store)))
    store.finish_run(
        FinishRun(
            run_id=committed.run.run_id,
            expected_run_revision=committed.run.revision,
            activation_id=committed.run.current_activation_id,
            stop_reason=RunStopReason.FAILED,
            error=RunErrorInfo(code="PROVIDER_ERROR", message="failed", source="provider"),
            now=NOW,
        )
    )
    fork = store.fork_session(
        ForkSession(source_run_id=committed.run.run_id, target_session_id="branch", now=NOW)
    )
    assert fork.context_window is None
    assert fork.messages == store.load_session("session").messages


def test_window_parses_unique_projection_addresses() -> None:
    """加载边界拒绝同一结果的两种表示。"""
    entry = {"message_index": 2, "block_index": 0, "text": "preview"}
    with pytest.raises(ValidationError, match="投影"):
        SessionContextWindow.model_validate({"result_projections": [entry, entry]})


def test_sqlite_projection_and_run_updates_roll_back_with_checkpoint_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """窗口和 run 已写入而 checkpoint 写入失败时，事务整体回滚。"""
    store = SQLiteStore(tmp_path / "rollback.db")
    ready = _ready(store)
    before = store.load_session("session")

    def fail_checkpoint(
        connection: sqlite3.Connection,
        current: RunCheckpoint,
        updated: RunCheckpoint,
        updated_at: datetime,
    ) -> None:
        raise sqlite3.OperationalError("injected checkpoint failure")

    monkeypatch.setattr(store, "_update_checkpoint", fail_checkpoint)
    with pytest.raises(IrisRunPersistenceError):
        store.commit_context_projection(_command(ready))
    assert store.load_session("session") == before
    assert store.load_run(ready.run.run_id) == ready.run
    assert store.load_checkpoint(ready.run.run_id) == ready.checkpoint
