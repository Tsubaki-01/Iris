"""Lifecycle SQLite command transaction 的 rollback 测试。"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import iris.store.sqlite as sqlite_module
from iris.exceptions import IrisRunPersistenceError
from iris.hitl import (
    HumanInteraction,
    HumanInteractionRequest,
    InteractionStatus,
    QuestionPrompt,
    ToolCallSnapshot,
)
from iris.lifecycle import (
    AgentRunOptions,
    AgentRunRequest,
    ClaimToolCall,
    CommitCompaction,
    CommitModelStep,
    CreateRun,
    ForkSession,
    RecoverActiveRun,
    RecoveryDisposition,
    ReserveModelStep,
    RunCheckpoint,
    RunCommit,
    RunToolCallRecord,
    RunUsage,
    SessionCompaction,
    SessionContextWindow,
    SuspendRun,
)
from iris.message import Msg, ToolUseBlock
from iris.store import InMemoryLifecycleStore, SQLiteStore

from .test_lifecycle_store_contract import _complete_history_turn
from .test_lifecycle_store_contract import _create_command as _create_history_command
from .test_session_projection import _assert_session_projection

_NOW = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)
_TOOL_FINGERPRINT = "a" * 64
_INTERACTION_ID = "int_" + "1" * 32


def test_statement_failure_rolls_back_the_complete_create_aggregate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = sqlite_module._execute
    statement_count = 0

    def count_statements(
        connection: sqlite3.Connection,
        sql: str,
        params: tuple[object, ...] = (),
    ) -> sqlite3.Cursor:
        nonlocal statement_count
        statement_count += 1
        return original(connection, sql, params)

    count_path = tmp_path / "count.db"
    count_store = SQLiteStore(count_path)
    with monkeypatch.context() as patcher:
        patcher.setattr(sqlite_module, "_execute", count_statements)
        count_store.create_run(_create_command())

    for fail_at in range(1, statement_count + 1):
        path = tmp_path / f"failure-{fail_at}.db"
        store = SQLiteStore(path)
        before = path.read_bytes()
        calls = 0

        def fail_statement(
            connection: sqlite3.Connection,
            sql: str,
            params: tuple[object, ...] = (),
            failure_point: int = fail_at,
        ) -> sqlite3.Cursor:
            nonlocal calls
            calls += 1
            if calls == failure_point:
                raise sqlite3.OperationalError("injected statement failure")
            return original(connection, sql, params)

        with monkeypatch.context() as patcher:
            patcher.setattr(sqlite_module, "_execute", fail_statement)
            with pytest.raises(IrisRunPersistenceError):
                store.create_run(_create_command())

        assert path.read_bytes() == before
        reopened = SQLiteStore(path)
        assert reopened.load_run("run-1") is None
        assert reopened.load_session("session-1").revision == 0


def test_statement_failure_rolls_back_the_complete_suspend_aggregate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Suspend 任一 mutation statement 失败都不能暴露半提交 facts。"""
    original = sqlite_module._execute
    statement_count = 0
    count_store = SQLiteStore(tmp_path / "count-suspend.db")
    created = count_store.create_run(_create_command())

    def count_statements(
        connection: sqlite3.Connection,
        sql: str,
        params: tuple[object, ...] = (),
    ) -> sqlite3.Cursor:
        nonlocal statement_count
        statement_count += 1
        return original(connection, sql, params)

    with monkeypatch.context() as patcher:
        patcher.setattr(sqlite_module, "_execute", count_statements)
        count_store.suspend_run(_suspend_command(created.run.revision))

    for fail_at in range(1, statement_count + 1):
        path = tmp_path / f"suspend-failure-{fail_at}.db"
        store = SQLiteStore(path)
        created = store.create_run(_create_command())
        run_before = store.load_run("run-1")
        session_before = store.load_session("session-1")
        events_before = store.list_events("run-1")
        before = path.read_bytes()
        calls = 0

        def fail_statement(
            connection: sqlite3.Connection,
            sql: str,
            params: tuple[object, ...] = (),
            failure_point: int = fail_at,
        ) -> sqlite3.Cursor:
            nonlocal calls
            calls += 1
            if calls == failure_point:
                raise sqlite3.OperationalError("injected statement failure")
            return original(connection, sql, params)

        with monkeypatch.context() as patcher:
            patcher.setattr(sqlite_module, "_execute", fail_statement)
            with pytest.raises(IrisRunPersistenceError):
                store.suspend_run(_suspend_command(created.run.revision))

        assert path.read_bytes() == before
        reopened = SQLiteStore(path)
        assert reopened.load_run("run-1") == run_before
        assert reopened.load_session("session-1") == session_before
        assert reopened.load_interaction(_INTERACTION_ID) is None
        assert reopened.list_tool_calls("run-1") == []
        assert reopened.list_events("run-1") == events_before


def test_statement_failure_rolls_back_outcome_unknown_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovery 任一写入失败都必须保留旧 fence、claim、lane 与 events。"""
    original = sqlite_module._execute
    statement_count = 0
    count_store = SQLiteStore(tmp_path / "count-recovery.db")
    count_store.create_run(_create_command())
    claimed = _prepare_claimed_tool(count_store)

    def count_statements(
        connection: sqlite3.Connection, sql: str, params: tuple[object, ...] = ()
    ) -> sqlite3.Cursor:
        nonlocal statement_count
        statement_count += 1
        return original(connection, sql, params)

    with monkeypatch.context() as patcher:
        patcher.setattr(sqlite_module, "_execute", count_statements)
        count_store.recover_active_run(_recovery_command(claimed.run.revision, 2))

    for fail_at in range(1, statement_count + 1):
        path = tmp_path / f"recovery-failure-{fail_at}.db"
        store = SQLiteStore(path)
        store.create_run(_create_command())
        claimed = _prepare_claimed_tool(store)
        run_before = store.load_run("run-1")
        session_before = store.load_session("session-1")
        checkpoint_before = store.load_checkpoint("run-1")
        calls_before = store.list_tool_calls("run-1")
        events_before = store.list_events("run-1")
        _assert_session_projection(store, "run-1")
        before = path.read_bytes()
        calls = 0

        def fail_statement(
            connection: sqlite3.Connection,
            sql: str,
            params: tuple[object, ...] = (),
            failure_point: int = fail_at,
        ) -> sqlite3.Cursor:
            nonlocal calls
            calls += 1
            if calls == failure_point:
                raise sqlite3.OperationalError("injected statement failure")
            return original(connection, sql, params)

        with monkeypatch.context() as patcher:
            patcher.setattr(sqlite_module, "_execute", fail_statement)
            with pytest.raises(IrisRunPersistenceError):
                store.recover_active_run(
                    _recovery_command(claimed.run.revision, claimed.checkpoint.sequence)
                )

        assert path.read_bytes() == before
        reopened = SQLiteStore(path)
        assert reopened.load_run("run-1") == run_before
        assert reopened.load_session("session-1") == session_before
        assert reopened.load_checkpoint("run-1") == checkpoint_before
        assert reopened.list_tool_calls("run-1") == calls_before
        assert reopened.list_events("run-1") == events_before
        _assert_session_projection(reopened, "run-1")
        with sqlite3.connect(path) as connection:
            activation = connection.execute(
                "SELECT status, json_extract(payload_json, '$.outcome') FROM run_activations "
                "WHERE activation_id = ?",
                ("act-1",),
            ).fetchone()
            lane = connection.execute(
                "SELECT run_id FROM session_run_lanes WHERE session_id = ?", ("session-1",)
            ).fetchone()
        assert activation == ("active", None)
        assert lane == ("run-1",)


def test_partial_session_message_insert_rolls_back_complete_model_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delta 中途插入失败时 metadata、history、run、checkpoint 与 event 一起回滚。"""
    path = tmp_path / "message-insert-failure.db"
    store = SQLiteStore(path)
    created = store.create_run(_create_command())
    reserved = store.reserve_model_step(
        ReserveModelStep(
            run_id="run-1",
            expected_run_revision=created.run.revision,
            activation_id="act-1",
            now=_NOW,
        )
    ).commit
    run_before = store.load_run("run-1")
    session_before = store.load_session("session-1")
    checkpoint_before = store.load_checkpoint("run-1")
    events_before = store.list_events("run-1")
    _assert_session_projection(store, "run-1")
    command = CommitModelStep(
        run_id="run-1",
        expected_run_revision=reserved.run.revision,
        activation_id="act-1",
        expected_session_revision=0,
        message_delta=[Msg.user("one"), Msg.assistant("two")],
        usage=RunUsage(model_steps_reserved=1, model_steps_committed=1),
        checkpoint=RunCheckpoint(
            run_id="run-1",
            sequence=2,
            activation_id="act-1",
            engine_cursor={"position": "after_model", "step_index": 1, "visible_tool_names": []},
            session_revision=1,
            model_steps_reserved=1,
            model_steps_committed=1,
        ),
        assistant_message=Msg.assistant("two"),
        now=_NOW,
    )
    original = sqlite_module._executemany

    def insert_one_then_fail(
        connection: sqlite3.Connection,
        sql: str,
        params: list[tuple[object, ...]],
    ) -> sqlite3.Cursor:
        first, *_ = params
        connection.execute(sql, first)
        raise sqlite3.OperationalError("injected session message insert failure")

    monkeypatch.setattr(sqlite_module, "_executemany", insert_one_then_fail)
    with pytest.raises(IrisRunPersistenceError):
        store.commit_model_step(command)
    monkeypatch.setattr(sqlite_module, "_executemany", original)

    assert store.load_run("run-1") == run_before
    assert store.load_session("session-1") == session_before
    assert store.load_checkpoint("run-1") == checkpoint_before
    assert store.list_events("run-1") == events_before
    _assert_session_projection(store, "run-1")
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM session_messages").fetchone() == (0,)


def test_fork_second_message_failure_rolls_back_session_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """复制第二条消息失败必须撤销目标和首条消息，并保留正确的持久化错误。"""
    store = SQLiteStore(tmp_path / "fork-copy-failure.db")
    _complete_history_turn(store, run_id="source", session_id="main")
    source_before = store.load_session("main")
    run_before = store.load_run("source")
    events_before = store.list_events("source")
    original_connect = store._open
    injected_connections: list[sqlite3.Connection] = []

    def connect_with_copy_failure() -> sqlite3.Connection:
        """在实际 fork 连接上注入第二条消息失败。"""
        connection = original_connect()
        connection.execute(
            """CREATE TEMP TRIGGER fail_fork_message
            BEFORE INSERT ON session_messages
            WHEN NEW.session_id = 'branch-failed' AND NEW.ordinal = 2
            BEGIN
                SELECT RAISE(ABORT, 'injected fork copy failure');
            END"""
        )
        injected_connections.append(connection)
        return connection

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(store, "_open", connect_with_copy_failure)
            with pytest.raises(IrisRunPersistenceError) as captured:
                store.fork_session(
                    ForkSession(source_run_id="source", target_session_id="branch-failed", now=_NOW)
                )
        assert captured.value.context["operation"] == "fork_session"
        assert isinstance(captured.value.__cause__, sqlite3.IntegrityError)
        assert "injected fork copy failure" in str(captured.value.__cause__)
    finally:
        for connection in injected_connections:
            connection.close()

    with sqlite3.connect(store.path) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM sessions WHERE session_id = 'branch-failed'"
        ).fetchone() == (0,)
        assert connection.execute(
            "SELECT COUNT(*) FROM session_messages WHERE session_id = 'branch-failed'"
        ).fetchone() == (0,)
    assert store.load_session("main") == source_before
    assert store.load_run("source") == run_before
    assert store.list_events("source") == events_before


def test_compaction_write_failures_roll_back_projection_checkpoint_and_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """摘要事务每个写入点失败均保留旧投影、原文及 pending 主步骤。"""
    original = sqlite_module._execute
    statement_count = 0

    def prepare(path: Path) -> tuple[SQLiteStore, CommitCompaction]:
        store = SQLiteStore(path)
        _complete_history_turn(store, run_id="previous", session_id="main")
        session = store.load_session("main")
        created = store.create_run(
            _create_history_command(
                run_id="current",
                session_id="main",
                activation_id="current-act",
                session_revision=session.revision,
            )
        )
        reserved = store.reserve_model_step(
            ReserveModelStep(
                run_id="current",
                expected_run_revision=created.run.revision,
                activation_id="current-act",
                now=_NOW,
            )
        ).commit
        checkpoint = reserved.checkpoint
        assert checkpoint is not None
        command = CommitCompaction(
            run_id="current",
            expected_run_revision=reserved.run.revision,
            activation_id="current-act",
            expected_session_revision=session.revision,
            compaction=SessionCompaction(summary="之前已完成", covered_message_count=2),
            context_window=SessionContextWindow(memory_overview="新版概览", mode="full"),
            checkpoint=checkpoint.model_copy(
                update={
                    "sequence": checkpoint.sequence + 1,
                    "session_revision": session.revision + 1,
                }
            ),
            before_input_tokens=90_000,
            after_input_tokens=50_000,
            now=_NOW,
        )
        return store, command

    def count_statements(
        connection: sqlite3.Connection, sql: str, params: tuple[object, ...] = ()
    ) -> sqlite3.Cursor:
        nonlocal statement_count
        statement_count += 1
        return original(connection, sql, params)

    count_store, count_command = prepare(tmp_path / "compaction-count.db")
    with monkeypatch.context() as patcher:
        patcher.setattr(sqlite_module, "_execute", count_statements)
        count_store.commit_compaction(count_command)

    for fail_at in range(1, statement_count + 1):
        store, command = prepare(tmp_path / f"compaction-failure-{fail_at}.db")
        before_run = store.load_run("current")
        before_session = store.load_session("main")
        before_checkpoint = store.load_checkpoint("current")
        before_events = store.list_events("current")
        calls = 0

        def fail_statement(
            connection: sqlite3.Connection,
            sql: str,
            params: tuple[object, ...] = (),
            failure_point: int = fail_at,
        ) -> sqlite3.Cursor:
            nonlocal calls
            calls += 1
            if calls == failure_point:
                raise sqlite3.OperationalError("injected compaction failure")
            return original(connection, sql, params)

        with monkeypatch.context() as patcher:
            patcher.setattr(sqlite_module, "_execute", fail_statement)
            with pytest.raises(IrisRunPersistenceError):
                store.commit_compaction(command)

        reopened = SQLiteStore(store.path)
        assert reopened.load_run("current") == before_run
        assert reopened.load_session("main") == before_session
        assert reopened.load_checkpoint("current") == before_checkpoint
        assert reopened.list_events("current") == before_events

        # 失败事务不推进 revision，原命令可重新成功提交。
        committed = store.commit_compaction(command)
        assert committed.session_revision == before_session.revision + 1
        assert store.load_session("main").compaction == command.compaction
        assert store.load_session("main").context_window == command.context_window


def _create_command() -> CreateRun:
    checkpoint = RunCheckpoint(
        run_id="run-1",
        sequence=1,
        activation_id="act-1",
        engine_cursor={"position": "before_model", "step_index": 0, "visible_tool_names": []},
        session_revision=0,
        model_steps_reserved=0,
        model_steps_committed=0,
    )
    return CreateRun(
        request=AgentRunRequest(
            input="start",
            session_id="session-1",
            run_id="run-1",
        ),
        options=AgentRunOptions(),
        agent_id="agent-1",
        start_activation_id="act-1",
        initial_checkpoint=checkpoint,
        now=_NOW,
    )


def _suspend_command(run_revision: int) -> SuspendRun:
    prepared = RunToolCallRecord(
        run_id="run-1",
        step_index=0,
        ordinal=1,
        tool_call_id="call-question",
        tool_name="ask_question",
        arguments={"question": "继续吗？"},
        fingerprint=_TOOL_FINGERPRINT,
        phase="prepared",
        version=1,
        created_at=_NOW,
        updated_at=_NOW,
    )
    interaction = HumanInteraction(
        interaction_id=_INTERACTION_ID,
        session_id="session-1",
        run_id="run-1",
        step_index=0,
        tool_call_id="call-question",
        status=InteractionStatus.PENDING,
        request=HumanInteractionRequest(
            tool_call=ToolCallSnapshot(
                tool_call_id="call-question",
                tool_name="ask_question",
                arguments={"question": "继续吗？"},
                workspace_root="workspace",
                fingerprint=_TOOL_FINGERPRINT,
            ),
            prompt=QuestionPrompt(question="继续吗？"),
        ),
        expires_at=_NOW + timedelta(minutes=5),
        created_at=_NOW,
    )
    checkpoint = RunCheckpoint(
        run_id="run-1",
        sequence=2,
        activation_id="act-1",
        engine_cursor={"position": "after_model", "step_index": 0, "visible_tool_names": []},
        session_revision=0,
        model_steps_reserved=0,
        model_steps_committed=0,
    )
    return SuspendRun(
        run_id="run-1",
        expected_run_revision=run_revision,
        activation_id="act-1",
        expected_session_revision=0,
        prepared_tool_calls=[prepared],
        checkpoint=checkpoint,
        pending_interaction=interaction,
        usage=RunUsage(),
        now=_NOW,
    )


def _prepare_claimed_tool(store: SQLiteStore) -> RunCommit:
    run = store.load_run("run-1")
    assert run is not None
    reserved = store.reserve_model_step(
        ReserveModelStep(
            run_id="run-1",
            expected_run_revision=run.revision,
            activation_id="act-1",
            now=_NOW,
        )
    ).commit
    assistant = Msg.assistant([ToolUseBlock(id="call-tool", name="probe", input={"value": "A"})])
    prepared = RunToolCallRecord(
        run_id="run-1",
        step_index=0,
        ordinal=1,
        tool_call_id="call-tool",
        tool_name="probe",
        arguments={"value": "A"},
        fingerprint=_TOOL_FINGERPRINT,
        phase="prepared",
        version=1,
        created_at=_NOW,
        updated_at=_NOW,
    )
    committed = store.commit_model_step(
        CommitModelStep(
            run_id="run-1",
            expected_run_revision=reserved.run.revision,
            activation_id="act-1",
            expected_session_revision=0,
            message_delta=[assistant],
            usage=RunUsage(model_steps_reserved=1, model_steps_committed=1),
            prepared_tool_calls=[prepared],
            checkpoint=RunCheckpoint(
                run_id="run-1",
                sequence=2,
                activation_id="act-1",
                engine_cursor={
                    "position": "after_model",
                    "step_index": 1,
                    "visible_tool_names": [],
                },
                session_revision=1,
                model_steps_reserved=1,
                model_steps_committed=1,
            ),
            assistant_message=assistant,
            now=_NOW,
        )
    )
    return store.claim_tool_call(
        ClaimToolCall(
            run_id="run-1",
            expected_run_revision=committed.run.revision,
            activation_id="act-1",
            tool_call_id="call-tool",
            fingerprint=_TOOL_FINGERPRINT,
            expected_tool_version=1,
            now=_NOW,
        )
    )


def _recovery_command(run_revision: int, checkpoint_sequence: int) -> RecoverActiveRun:
    return RecoverActiveRun(
        run_id="run-1",
        expected_run_revision=run_revision,
        expected_activation_id="act-1",
        expected_checkpoint_sequence=checkpoint_sequence,
        recovery_disposition=RecoveryDisposition.OUTCOME_UNKNOWN,
        new_activation_id="act-recovered",
        now=_NOW,
    )


@pytest.mark.parametrize("memory", [True, False])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), object()])
def test_checkpoint_encoding_failure_rolls_back_create(
    tmp_path: Path, value: object, memory: bool
) -> None:
    """在 run、lane 和 activation 插入后，检查点编码失败必须回滚整个事务。"""
    store = InMemoryLifecycleStore() if memory else SQLiteStore(tmp_path / "encoding.db")
    command = _create_command()
    command.initial_checkpoint.engine_cursor["bad"] = value
    with pytest.raises(IrisRunPersistenceError):
        store.create_run(command)
    assert store.load_run(command.request.run_id) is None
    assert store.load_session_lane(command.request.session_id) is None
    assert store.create_run(_create_command()).run.revision == 1


def test_corrupt_interaction_and_activation_are_rejected(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "broken.db")
    created = store.create_run(_create_command())
    command = _suspend_command(created.run.revision)
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE run_activations SET payload_json = 'invalid'")
    with pytest.raises(IrisRunPersistenceError):
        store.suspend_run(command)
    assert store.list_tool_calls("run-1") == []

    store = SQLiteStore(tmp_path / "interaction.db")
    store.create_run(_create_command())
    store.suspend_run(command)
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE run_interactions SET payload_json = 'invalid'")
    with pytest.raises(IrisRunPersistenceError):
        store.load_interaction(command.pending_interaction.interaction_id)
