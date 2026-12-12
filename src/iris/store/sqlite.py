"""Lifecycle 与 Goal 共用的 SQLite 事务和历史读取。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from sqlite3 import Connection, Row
from threading import RLock
from typing import Annotated, cast

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter
from pydantic_core import from_json

from ..exceptions import (
    IrisGoalConflictError,
    IrisGoalNotFoundError,
    IrisGoalPersistenceError,
    IrisGoalStateError,
    IrisRunConflictError,
    IrisRunNotFoundError,
    IrisRunPersistenceError,
    IrisRunStateError,
)
from ..goal.models import GoalAdmission, GoalRunBinding, GoalSettlement, GoalSnapshot
from ..goal.settlement import GoalRunEvidence, decide_settlement
from ..goal.store import AdmitGoalRun, ClearGoal, CreateGoal, GoalUpdate, ResumeGoal
from ..goal.transitions import (
    admit_goal_snapshot,
    apply_goal_update,
    create_goal_snapshot,
    require_current_goal,
    require_goal_creation,
)
from ..hitl.models import HumanInteraction, InteractionStatus
from ..lifecycle import history
from ..lifecycle import store as cmd
from ..lifecycle.models import (
    ActivationKind,
    ActivationOutcome,
    ActivationRecord,
    ActivationStatus,
    RecoveryDisposition,
    RunCheckpoint,
    RunControlSnapshot,
    RunEvent,
    RunEventKind,
    RunPhase,
    RunRecord,
    RunResult,
    RunToolCallRecord,
    SessionCompaction,
    SessionContextWindow,
    SessionReadState,
    SessionSnapshot,
    SessionToolDiscovery,
    SubagentRunLink,
    ToolCallPhase,
    project_result,
    snapshot_run,
)
from ..lifecycle.store import ModelStepReservationResult, RunCommit
from ..message.message import Msg
from . import _transitions as tr
from ._session_projection import advance_session_read_state, protected_run_indices
from ._sqlite_schema import create_schema, require_exact_schema

_Count = Annotated[int, Field(ge=0, strict=True)]
_COUNT = TypeAdapter(_Count)
_INDEX = TypeAdapter(_Count | None)
_SUMMARY = TypeAdapter(history.SessionSummary)


class _SessionMetadata(BaseModel):
    """消息体以外的会话快照。"""

    model_config = ConfigDict(frozen=True)
    session_id: str = Field(pattern=r"\S")
    revision: _Count = 0
    message_count: _Count = 0
    updated_at: AwareDatetime | None = None
    forked_from_run_id: str | None = None
    compaction: SessionCompaction | None = None
    context_window: SessionContextWindow | None = None


def _dump_json(value: object) -> str:
    # 保留嵌套浮点数供 allow_nan 检查，JSON 模式会提前把非有限值变成 null。
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="python")
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=_encode_scalar)


def _encode_scalar(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"无法持久化 {type(value).__name__}")


def _decode_model[T: BaseModel](model: type[T], raw_json: str) -> T:
    # 默认 JSON 解析器允许非有限数。含这些字样时严格区分数字与合法的消息文本。
    if "NaN" in raw_json or "Infinity" in raw_json:
        return model.model_validate(from_json(raw_json, allow_inf_nan=False))
    return model.model_validate_json(raw_json)


def _optional[T: BaseModel](model: type[T], raw: str | None) -> T | None:
    return None if raw is None else _decode_model(model, raw)


def _payload[T: BaseModel](model: type[T], row: Row) -> T:
    """索引列与正文必须描述同一条事实，尤其是恢复所用的身份和版本。"""
    value = _decode_model(model, row["payload_json"])
    for key in row.keys():
        field = "revision" if key == "run_revision" else key
        if field not in model.model_fields:
            continue
        actual = getattr(value, field)
        indexed = row[key]
        if isinstance(actual, datetime):
            indexed = datetime.fromisoformat(indexed)
        if actual != indexed:
            raise ValueError(f"{model.__name__} 的 {key} 与索引不一致")
    return value


def _one[T: BaseModel](db: Connection, model: type[T], sql: str, *args: object) -> T | None:
    row = db.execute(sql, args).fetchone()
    return _payload(model, row) if row else None


def _execute(db: Connection, sql: str, params: tuple[object, ...] = ()) -> sqlite3.Cursor:
    return db.execute(sql, params)


def _executemany(db: Connection, sql: str, params: list[tuple[object, ...]]) -> sqlite3.Cursor:
    return db.executemany(sql, params)


def _cas(db: Connection, sql: str, params: tuple[object, ...]) -> None:
    if _execute(db, sql, params).rowcount != 1:
        raise IrisRunConflictError("记录版本或所有权已变化")


def _messages(db: Connection, session_id: str, start: int, end: int) -> list[Row]:
    return db.execute("SELECT ordinal, message_json FROM session_messages WHERE session_id = ? "
                      "AND ordinal > ? AND ordinal <= ? ORDER BY ordinal",
                      (session_id, start, end)).fetchall()


def decode_session_message(row: Row, *, path: Path, operation: str) -> Msg:
    """解码已离开读取事务的消息。"""
    try:
        return _decode_model(Msg, row["message_json"])
    except (ValueError, TypeError) as exc:
        raise IrisRunPersistenceError("原文解析失败", path=str(path), operation=operation) from exc


def decode_session_messages(rows: Sequence[Row], *, expected_count: int, path: Path, operation: str,
                            start_count: int = 0) -> list[Msg]:
    """验证原文区间完整连续，序号从一开始。"""
    if len(rows) != expected_count or any(
        row["ordinal"] != i for i, row in enumerate(rows, start_count + 1)
    ):
        raise IrisRunPersistenceError("原文区间不完整", path=str(path), operation=operation)
    return [decode_session_message(row, path=path, operation=operation) for row in rows]


class _SQLiteLifecycleStore:
    """按事务打开文件库，内存库在实例内复用同一连接。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = RLock()
        self._memory: Connection | None = None
        try:
            if str(path) == ":memory:":
                self._memory = self._open()
                self._source_id = create_schema(self._memory)
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fresh = not self.path.exists() or self.path.stat().st_size == 0
            if not fresh:
                self._source_id = require_exact_schema(self.path)
            with self._connect() as db:
                db.execute("PRAGMA journal_mode = WAL")
                if fresh:
                    self._source_id = create_schema(db)
        except (OSError, sqlite3.Error) as exc:
            raise IrisRunPersistenceError("无法初始化 SQLite", path=str(path)) from exc

    def _open(self) -> Connection:
        db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        db.row_factory = Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA busy_timeout = 5000")
        return db

    def _connect(self) -> AbstractContextManager[Connection]:
        return nullcontext(self._memory) if self._memory is not None else closing(self._open())

    @contextmanager
    def _transaction(self, operation: str, *, write: bool = False,
                     goal: bool = False) -> Iterator[Connection]:
        try:
            with self._lock, self._connect() as db, db:
                _execute(db, "BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        except (sqlite3.Error, ValueError, TypeError, IrisRunPersistenceError) as exc:
            if isinstance(exc, sqlite3.IntegrityError) and exc.sqlite_errorcode in (
                sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY, sqlite3.SQLITE_CONSTRAINT_UNIQUE,
            ):
                conflict = IrisGoalConflictError if goal else IrisRunConflictError
                raise conflict("记录已存在", path=str(self.path), operation=operation) from exc
            error = IrisGoalPersistenceError if goal else IrisRunPersistenceError
            raise error("SQLite 读写失败", path=str(self.path), operation=operation) from exc

    @property
    def source_id(self) -> str:
        """返回创建数据库时保存的来源身份。"""
        return self._source_id

    def backup(self, destination: Path) -> None:
        """导出保留来源身份的独立副本。"""
        if destination.resolve() == self.path.resolve():
            raise IrisRunPersistenceError("备份目标不能是当前数据库", path=str(destination))
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with (
                self._lock, self._connect() as source, closing(sqlite3.connect(destination)) as out,
            ):
                source.backup(out)
        except (OSError, sqlite3.Error) as exc:
            raise IrisRunPersistenceError(
                "备份失败", path=str(destination), operation="backup"
            ) from exc

    def _select_run(self, db: Connection, run_id: str) -> RunRecord | None:
        return _one(db, RunRecord, "SELECT * FROM agent_runs WHERE run_id = ?", run_id)

    def _run(self, db: Connection, run_id: str) -> RunRecord:
        run = self._select_run(db, run_id)
        if run is None:
            raise IrisRunNotFoundError("run 不存在", run_id=run_id)
        return run

    def load_run(self, run_id: str) -> RunRecord | None:
        """读取单条运行记录。"""
        with self._transaction("load_run") as db:
            return self._select_run(db, run_id)

    def load_run_control(self, run_id: str) -> RunControlSnapshot | None:
        """从单条已验证记录投影控制状态。"""
        with self._transaction("load_run_control") as db:
            run = self._select_run(db, run_id)
            if run is None:
                return None
            return RunControlSnapshot.model_construct(
                **{name: getattr(run, name) for name in RunControlSnapshot.model_fields}
            )

    def _select_session_metadata(self, db: Connection, session_id: str) -> _SessionMetadata | None:
        row = db.execute(
            "SELECT session_id, revision, message_count, updated_at, forked_from_run_id, "
            "compaction_json, context_window_json FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not row:
            return None
        return _SessionMetadata(
            session_id=row[0], revision=row[1], message_count=row[2], updated_at=row[3],
            forked_from_run_id=row[4], compaction=_optional(SessionCompaction, row[5]),
            context_window=_optional(SessionContextWindow, row[6]),
        )

    def _session(self, db: Connection, run: RunRecord) -> _SessionMetadata:
        session = self._select_session_metadata(db, run.session_id)
        if session is None:
            raise IrisRunPersistenceError("run 缺少 session", run_id=run.run_id)
        return session

    def load_session(self, session_id: str) -> SessionSnapshot:
        """在同一快照取出全部原文行，释放锁后解码。"""
        with self._transaction("load_session") as db:
            session = self._select_session_metadata(db, session_id)
            if session is None:
                return SessionSnapshot(session_id=session_id)
            rows = db.execute("SELECT ordinal, message_json FROM session_messages "
                              "WHERE session_id = ? ORDER BY ordinal", (session_id,)).fetchall()
        messages = decode_session_messages(
            rows, expected_count=session.message_count, path=self.path, operation="load_session"
        )
        try:
            return SessionSnapshot(session_id=session_id, revision=session.revision,
                                   messages=messages, compaction=session.compaction,
                                   context_window=session.context_window,
                                   forked_from_run_id=session.forked_from_run_id)
        except ValueError as exc:
            raise IrisRunPersistenceError(
                "会话损坏", path=str(self.path), operation="load_session"
            ) from exc

    def load_session_revision(self, session_id: str) -> int:
        """仅读取会话版本。"""
        with self._transaction("load_session_revision") as db:
            sql = "SELECT revision FROM sessions WHERE session_id = ?"
            row = db.execute(sql, (session_id,)).fetchone()
            return _COUNT.validate_python(row[0]) if row else 0

    def load_session_header(self, session_id: str) -> history.SessionHeader:
        """读取会话版本、消息数和窗口。"""
        with self._transaction("load_session_header") as db:
            row = db.execute("SELECT revision, message_count, context_window_json FROM sessions "
                             "WHERE session_id = ?", (session_id,)).fetchone()
            if not row:
                return history.SessionHeader(session_id, 0, 0, None)
            return history.SessionHeader(
                session_id, _COUNT.validate_python(row[0]), _COUNT.validate_python(row[1]),
                _optional(SessionContextWindow, row[2]),
            )

    def load_run_context(self, run_id: str, *,
                         include_tool_discovery: bool) -> history.SessionContextSnapshot:
        """只读取有效后缀和最多三个候选前缀锚点。"""
        operation = "load_run_context"
        with self._transaction(operation) as db:
            row = db.execute(
                "SELECT session_id, json_extract(payload_json, '$.initial_session_message_count') "
                "FROM agent_runs WHERE run_id = ?", (run_id,),
            ).fetchone()
            if not row:
                raise IrisRunNotFoundError("run 不存在", run_id=run_id)
            sid, initial = row[0], _COUNT.validate_python(row[1])
            meta = self._select_session_metadata(db, sid)
            if meta is None:
                raise IrisRunPersistenceError("run 缺少 session", run_id=run_id)
            fields = "last_ordinary_user_index"
            if include_tool_discovery:
                fields += ", tool_discovery_json"
            sql = f"SELECT {fields} FROM sessions WHERE session_id = ?"
            state = db.execute(sql, (sid,)).fetchone()
            last = _INDEX.validate_python(state[0])
            raw = state[1] if include_tool_discovery else None
            discovery = _optional(SessionToolDiscovery, raw)
            start = meta.compaction.covered_message_count if meta.compaction else 0
            rows = _messages(db, sid, start, meta.message_count)
            indices = {initial, initial + 1}
            if last is not None and last >= initial:
                indices.add(last)
            prefix = {i: _messages(db, sid, i, i + 1) for i in indices if i < start}
        tail = tuple(
            decode_session_messages(rows, expected_count=meta.message_count - start, path=self.path,
                                    operation=operation, start_count=start)
        )
        decoded: dict[int, Msg] = {}

        def message_at(index: int) -> Msg:
            if index >= start:
                return tail[index - start]
            if index not in decoded:
                if not prefix[index]:
                    raise IrisRunPersistenceError(
                        "保护消息缺失", path=str(self.path), operation=operation
                    )
                decoded[index] = decode_session_message(
                    prefix[index][0], path=self.path, operation=operation
                )
            return decoded[index]

        first = message_at(initial) if initial < meta.message_count else None
        protected = protected_run_indices(initial, meta.message_count, first, last)
        return history.SessionContextSnapshot(
            history.SessionHeader(sid, meta.revision, meta.message_count, meta.context_window),
            meta.compaction, tail, protected,
            tuple((i, message_at(i)) for i in protected if i < start), discovery,
        )

    def read_session_messages(self, session_id: str, *, start: int,
                              limit: int) -> history.SessionMessagePage:
        """读取指定原文页并保留绝对序号。"""
        if start < 0 or limit <= 0:
            raise IrisRunStateError("消息分页要求 start >= 0 且 limit > 0")
        with self._transaction("read_session_messages") as db:
            sql = "SELECT message_count FROM sessions WHERE session_id = ?"
            row = db.execute(sql, (session_id,)).fetchone()
            total = _COUNT.validate_python(row[0]) if row else 0
            end = min(start + limit, total)
            rows = _messages(db, session_id, start, end)
        messages = decode_session_messages(
            rows, expected_count=max(0, end - start), start_count=start, path=self.path,
            operation="read_session_messages",
        )
        return history.SessionMessagePage(
            tuple(enumerate(messages, start)), end if end < total else None, total
        )

    def load_run_message_slice(self, run_id: str, after_count: int = 0, *,
                               limit: int = 128) -> history.RunMessageSlice:
        """按运行边界读取增量，释放事务后解码。"""
        with self._transaction("load_run_message_slice") as db:
            run = self._run(db, run_id)
            start, end = tr.run_message_slice_bounds(
                run, session_message_count=self._session(db, run).message_count,
                after_count=after_count, limit=limit,
            )
            rows = _messages(db, run.session_id, start, end)
        messages = decode_session_messages(
            rows, expected_count=end - start, start_count=start, path=self.path,
            operation="load_run_message_slice",
        )
        return history.RunMessageSlice(self.source_id, run_id, run.session_id,
                                       run.initial_session_message_count, start, end,
                                       run.terminal_session_message_count, run.stop_reason,
                                       tuple(messages))

    def list_sessions(self, *, after: history.SessionCursor | None = None,
                      limit: int = 50) -> history.SessionPage:
        """按最新运行时间降序读取根会话，仅查询导航字段。"""
        if limit <= 0:
            raise IrisRunStateError("limit 必须大于 0", limit=limit)
        query = """SELECT s.session_id, s.revision, s.message_count, s.forked_from_run_id,
            lane.run_id AS current_run_id, latest.run_id AS latest_run_id,
            latest.created_at AS latest_run_at
            FROM sessions s LEFT JOIN session_run_lanes lane USING (session_id)
            LEFT JOIN agent_runs latest ON latest.run_id = (
                SELECT r.run_id FROM agent_runs r WHERE r.session_id = s.session_id
                ORDER BY r.created_at DESC, r.run_id DESC LIMIT 1)
            WHERE NOT EXISTS (SELECT 1 FROM subagent_run_links link
                JOIN agent_runs child ON child.run_id = link.child_run_id
                WHERE child.session_id = s.session_id)"""
        params: tuple[object, ...] = ()
        if after:
            query += " AND (COALESCE(latest.created_at, ''), s.session_id) < (?, ?)"
            time = after.latest_run_at.isoformat() if after.latest_run_at else ""
            params = (time, after.session_id)
        query += " ORDER BY latest.created_at DESC, s.session_id DESC LIMIT ?"
        with self._transaction("list_sessions") as db:
            rows = db.execute(query, (*params, limit + 1))
            items = [_SUMMARY.validate_python(dict(row)) for row in rows]
        last = items[limit - 1] if len(items) > limit else None
        cursor = history.SessionCursor(last.latest_run_at, last.session_id) if last else None
        return history.SessionPage(tuple(items[:limit]), cursor)

    def _page(
        self, db: Connection, query: str, key: str,
        after: history.RunCursor | history.ForkPointCursor | None, limit: int,
    ) -> tuple[list[Row], history.RunCursor | None]:
        if limit <= 0:
            raise IrisRunStateError("limit 必须大于 0", limit=limit)
        params: tuple[object, ...] = (key,)
        if after:
            query += " AND (r.created_at, r.run_id) > (?, ?)"
            params += (after.created_at.isoformat(), after.run_id)
        query += " ORDER BY r.created_at, r.run_id LIMIT ?"
        rows = db.execute(query, (*params, limit + 1)).fetchall()
        if len(rows) <= limit:
            return rows, None
        last = rows[limit - 1]
        cursor = history.RunCursor(datetime.fromisoformat(last["created_at"]), last["run_id"])
        return rows[:limit], cursor

    def list_runs(self, session_id: str, *, after: history.RunCursor | None = None,
                  limit: int = 50) -> history.RunPage:
        """按创建顺序分页读取运行。"""
        with self._transaction("list_runs") as db:
            rows, cursor = self._page(
                db, "SELECT r.* FROM agent_runs r WHERE r.session_id = ?", session_id, after, limit
            )
            items = tuple(snapshot_run(_payload(RunRecord, row)) for row in rows)
            return history.RunPage(items, cursor)

    def list_child_runs(self, parent_run_id: str, *, after: history.RunCursor | None = None,
                        limit: int = 50) -> history.ChildRunPage:
        """读取直接子运行及对应父工具。"""
        with self._transaction("list_child_runs") as db:
            rows, cursor = self._page(
                db,
                "SELECT r.*, link.parent_tool_call_id, link.agent_selector "
                "FROM subagent_run_links link "
                "JOIN agent_runs r ON r.run_id=link.child_run_id WHERE link.parent_run_id = ?",
                parent_run_id, after, limit,
            )
            items = tuple(
                history.ChildRunSummary(snapshot_run(_payload(RunRecord, row)), parent_run_id,
                                        row["parent_tool_call_id"], row["agent_selector"])
                for row in rows
            )
            return history.ChildRunPage(items, cursor)

    def list_fork_points(self, session_id: str, *, after: history.ForkPointCursor | None = None,
                         limit: int = 50) -> history.ForkPointPage:
        """在分页前筛选顶层终态运行。"""
        with self._transaction("list_fork_points") as db:
            rows, cursor = self._page(
                db,
                "SELECT r.* FROM agent_runs r WHERE r.session_id = ? AND r.phase = 'terminal' "
                "AND NOT EXISTS (SELECT 1 FROM subagent_run_links WHERE child_run_id = r.run_id)",
                session_id, after, limit,
            )
            return history.ForkPointPage(
                tuple(tr.project_fork_point(_payload(RunRecord, row)) for row in rows),
                history.ForkPointCursor(cursor.created_at, cursor.run_id) if cursor else None,
            )

    def _fork_source(self, db: Connection, run_id: str) -> RunRecord:
        run = self._run(db, run_id)
        if run.phase is not RunPhase.TERMINAL:
            raise IrisRunStateError("fork 来源必须是 terminal run", run_id=run_id)
        sql = "SELECT 1 FROM subagent_run_links WHERE child_run_id = ?"
        if db.execute(sql, (run_id,)).fetchone():
            raise IrisRunStateError("fork 来源必须是顶层 run", run_id=run_id)
        return run

    def load_session_at_run(self, source_run_id: str) -> history.RunHistorySnapshot:
        """只读取终态截点以内的消息。"""
        with self._transaction("load_session_at_run") as db:
            point = tr.project_fork_point(self._fork_source(db, source_run_id))
            rows = _messages(db, point.session_id, 0, point.message_count)
        messages = decode_session_messages(
            rows, expected_count=point.message_count, path=self.path,
            operation="load_session_at_run",
        )
        return history.RunHistorySnapshot(point, tuple(messages))

    def fork_session(self, command: cmd.ForkSession) -> SessionSnapshot:
        """同事务复制终态前缀与摘要，并按复制内容建立发现状态。"""
        with self._transaction("fork_session", write=True) as db:
            run = self._fork_source(db, command.source_run_id)
            count = cast(int, run.terminal_session_message_count)
            sid = command.target_session_id
            messages = decode_session_messages(
                _messages(db, run.session_id, 0, count), expected_count=count, path=self.path,
                operation="fork_session",
            )
            state = advance_session_read_state(SessionReadState(), 0, messages)
            summary = _dump_json(run.terminal_compaction) if run.terminal_compaction else None
            _execute(db, "INSERT INTO sessions(session_id,message_count,updated_at,"
                     "forked_from_run_id,"
                     "compaction_json,tool_discovery_json,last_ordinary_user_index) "
                     "VALUES (?,?,?,?,?,?,?)", (sid, count, command.now.isoformat(), run.run_id,
                     summary, _dump_json(state.tool_discovery), state.last_ordinary_user_index))
            _execute(db, "INSERT INTO session_messages SELECT ?, ordinal, message_json "
                     "FROM session_messages WHERE session_id = ? AND ordinal <= ?",
                     (sid, run.session_id, count))
            return SessionSnapshot(session_id=sid, messages=messages,
                                   compaction=run.terminal_compaction,
                                   forked_from_run_id=run.run_id)

    def _lane(self, db: Connection, session_id: str) -> str | None:
        sql = "SELECT run_id FROM session_run_lanes WHERE session_id = ?"
        row = db.execute(sql, (session_id,)).fetchone()
        return str(row[0]) if row else None

    def load_session_lane(self, session_id: str) -> str | None:
        """读取会话当前运行。"""
        with self._transaction("load_session_lane") as db:
            return self._lane(db, session_id)

    def _interaction(self, db: Connection, interaction_id: str | None) -> HumanInteraction | None:
        return _one(db, HumanInteraction, "SELECT * FROM run_interactions WHERE interaction_id = ?",
                    interaction_id)

    def _require_interaction(self, db: Connection, interaction_id: str | None) -> HumanInteraction:
        interaction = self._interaction(db, interaction_id)
        if interaction is None:
            raise IrisRunConflictError("interaction 不存在或已变化", interaction_id=interaction_id)
        return interaction

    def load_interaction(self, interaction_id: str) -> HumanInteraction | None:
        """按身份读取交互。"""
        with self._transaction("load_interaction") as db:
            return self._interaction(db, interaction_id)

    def _checkpoint(self, db: Connection, run_id: str) -> RunCheckpoint | None:
        return _one(db, RunCheckpoint, "SELECT * FROM run_checkpoints WHERE run_id = ?", run_id)

    def _require_checkpoint(self, db: Connection, run_id: str) -> RunCheckpoint:
        checkpoint = self._checkpoint(db, run_id)
        if checkpoint is None:
            raise IrisRunStateError("run 缺少 checkpoint", run_id=run_id)
        return checkpoint

    def load_checkpoint(self, run_id: str) -> RunCheckpoint | None:
        """读取当前检查点。"""
        with self._transaction("load_checkpoint") as db:
            return self._checkpoint(db, run_id)

    def _tool(self, db: Connection, run_id: str, tool_call_id: str) -> RunToolCallRecord | None:
        sql = "SELECT * FROM run_tool_calls WHERE run_id = ? AND tool_call_id = ?"
        return _one(db, RunToolCallRecord, sql, run_id, tool_call_id)

    def _require_tool(self, db: Connection, run_id: str, tool_call_id: str) -> RunToolCallRecord:
        tool = self._tool(db, run_id, tool_call_id)
        if tool is None:
            raise IrisRunNotFoundError("tool call 不存在", run_id=run_id, tool_call_id=tool_call_id)
        return tool

    def load_tool_call(self, run_id: str, tool_call_id: str) -> RunToolCallRecord | None:
        """按复合主键读取工具调用。"""
        with self._transaction("load_tool_call") as db:
            return self._tool(db, run_id, tool_call_id)

    def _tools(self, db: Connection, run_id: str,
               step_index: int | None = None) -> list[RunToolCallRecord]:
        query = "SELECT * FROM run_tool_calls WHERE run_id = ?"
        params: tuple[object, ...] = (run_id,)
        if step_index is not None:
            query += " AND step_index = ?"
            params += (step_index,)
        rows = db.execute(query + " ORDER BY step_index, ordinal", params)
        return [_payload(RunToolCallRecord, row) for row in rows]

    def list_tool_calls(self, run_id: str, *,
                        step_index: int | None = None) -> list[RunToolCallRecord]:
        """按步骤和序号读取工具调用。"""
        with self._transaction("list_tool_calls") as db:
            self._run(db, run_id)
            return self._tools(db, run_id, step_index)

    def load_result(self, run_id: str) -> RunResult | None:
        """从同一快照的运行和交互投影结果。"""
        with self._transaction("load_result") as db:
            run = self._select_run(db, run_id)
            if run is None or run.phase is RunPhase.ACTIVE:
                return None
            pending = run.pending_interaction_id
            interaction = self._interaction(db, pending) if pending else None
            return RunResult(run=snapshot_run(run), assistant_message=run.assistant_message,
                             pending_interaction=interaction, error=run.error)

    def _events(self, db: Connection, run_id: str, after: int = 0,
                limit: int | None = None) -> list[RunEvent]:
        rows = db.execute("SELECT * FROM run_events WHERE run_id = ? AND sequence > ? "
                          "ORDER BY sequence LIMIT ?", (run_id, after, limit or -1))
        return [_payload(RunEvent, row) for row in rows]

    def list_events(self, run_id: str, after_sequence: int = 0, *,
                    limit: int | None = None) -> list[RunEvent]:
        """按事件序号读取增量。"""
        tr.validate_event_cursor(after_sequence, limit)
        with self._transaction("list_events") as db:
            self._run(db, run_id)
            return self._events(db, run_id, after_sequence, limit)

    def _current_goal(self, db: Connection, session_id: str) -> GoalSnapshot | None:
        sql = "SELECT * FROM goals WHERE session_id = ? AND is_current = 1"
        return _one(db, GoalSnapshot, sql, session_id)

    def _goal(self, db: Connection, goal_id: str) -> tuple[GoalSnapshot, bool]:
        row = db.execute("SELECT * FROM goals WHERE goal_id = ?", (goal_id,)).fetchone()
        if not row:
            raise IrisGoalNotFoundError("目标不存在", goal_id=goal_id)
        return _payload(GoalSnapshot, row), bool(row["is_current"])

    def _binding(self, db: Connection, run_id: str) -> GoalRunBinding | None:
        return _one(db, GoalRunBinding, "SELECT * FROM goal_runs WHERE run_id = ?", run_id)

    def get_current_goal(self, session_id: str) -> GoalSnapshot | None:
        """读取当前目标。"""
        with self._transaction("get_current_goal", goal=True) as db:
            return self._current_goal(db, session_id)

    def get_goal(self, goal_id: str) -> GoalSnapshot:
        """按身份读取目标，包括已清除的目标。"""
        with self._transaction("get_goal", goal=True) as db:
            return self._goal(db, goal_id)[0]

    def get_goal_run(self, run_id: str) -> GoalRunBinding | None:
        """读取自动运行的目标绑定。"""
        with self._transaction("get_goal_run", goal=True) as db:
            return self._binding(db, run_id)

    def list_unsettled_goal_runs(self, session_id: str) -> tuple[GoalRunBinding, ...]:
        """列出整个会话尚未结算的轮次。"""
        with self._transaction("list_unsettled_goal_runs", goal=True) as db:
            sql = """SELECT b.* FROM goal_runs b JOIN goals g USING (goal_id)
                WHERE g.session_id = ? AND b.settled_at IS NULL
                ORDER BY json_extract(g.payload_json, '$.created_at'), g.goal_id, b.round_no"""
            rows = db.execute(sql, (session_id,))
            return tuple(_payload(GoalRunBinding, row) for row in rows)

    def _save_goal(self, db: Connection, current: GoalSnapshot, goal: GoalSnapshot, *,
                   active: bool = True) -> None:
        sql = ("UPDATE goals SET revision = ?, is_current = ?, payload_json = ? "
               "WHERE goal_id = ? AND revision = ? AND is_current = 1")
        params = (goal.revision, active, _dump_json(goal), current.goal_id, current.revision)
        changed = _execute(db, sql, params)
        if changed.rowcount != 1:
            raise IrisGoalConflictError("目标已变化", goal_id=current.goal_id)

    def create_goal(self, command: CreateGoal) -> GoalSnapshot:
        """同事务创建缺失会话和当前目标。"""
        with self._transaction("create_goal", write=True, goal=True) as db:
            current = self._current_goal(db, command.session_id)
            require_goal_creation(current)
            goal = create_goal_snapshot(command)
            if current:
                self._save_goal(db, current, current, active=False)
            _execute(db, "INSERT INTO sessions(session_id,updated_at) VALUES (?,?) "
                     "ON CONFLICT(session_id) DO NOTHING",
                     (goal.session_id, command.now.isoformat()))
            _execute(db, "INSERT INTO goals VALUES (?,?,?,1,?)",
                     (goal.goal_id, goal.session_id, goal.revision, _dump_json(goal)))
            return goal

    def update_goal(self, command: GoalUpdate) -> GoalSnapshot | None:
        """按版本更新或清除目标。"""
        with self._transaction("update_goal", write=True, goal=True) as db:
            if isinstance(command, ClearGoal):
                current = self._current_goal(db, command.session_id)
                if current is None and command.expected is None:
                    return None
                if current is None or command.expected is None:
                    raise IrisGoalConflictError("当前目标已变化", session_id=command.session_id)
                goal, active = current, True
            else:
                goal, active = self._goal(db, command.expected.goal_id)
            require_current_goal(goal, command.expected, is_current=active)
            resumable = False
            if isinstance(command, ResumeGoal):
                sql = ("SELECT 1 FROM goal_runs JOIN agent_runs USING (run_id) "
                       "WHERE goal_id = ? AND phase != 'terminal' LIMIT 1")
                resumable = db.execute(sql, (goal.goal_id,)).fetchone() is not None
            updated = apply_goal_update(goal, command, has_resumable_run=resumable)
            if updated.revision != goal.revision:
                self._save_goal(db, goal, updated, active=not isinstance(command, ClearGoal))
            return updated

    def admit_goal_run(self, command: AdmitGoalRun) -> GoalAdmission:
        """原子写入普通运行、目标绑定与轮次。"""
        with self._transaction("admit_goal_run", write=True, goal=True) as db:
            goal, active = self._goal(db, command.expected.goal_id)
            require_current_goal(goal, command.expected, is_current=active)
            if db.execute(
                "SELECT 1 FROM goal_runs WHERE goal_id = ? AND settled_at IS NULL", (goal.goal_id,)
            ).fetchone():
                raise IrisGoalStateError("上一轮目标执行尚未结算", goal_id=goal.goal_id)
            updated, binding = admit_goal_snapshot(goal, command)
            commit = self._create_run(db, command.create_run)
            _execute(db, "INSERT INTO goal_runs VALUES (?,?,?,NULL,?)",
                     (binding.run_id, binding.goal_id, binding.round_no, _dump_json(binding)))
            self._save_goal(db, goal, updated)
            return GoalAdmission(commit=commit, goal=updated, binding=binding)

    def settle_goal_run(self, run_id: str, *, now: datetime) -> GoalSettlement:
        """根据本轮历史、工具与事件原子结算。"""
        with self._transaction("settle_goal_run", write=True, goal=True) as db:
            binding = self._binding(db, run_id)
            if binding is None:
                raise IrisGoalStateError("Run 没有目标绑定", run_id=run_id)
            bound, active = self._goal(db, binding.goal_id)
            current = bound if active else self._current_goal(db, bound.session_id)
            if binding.settled_at is not None:
                return GoalSettlement(binding=binding, goal=current, goal_changed=False)
            run = self._run(db, run_id)
            if run.phase is not RunPhase.TERMINAL:
                raise IrisGoalStateError("只能结算终态目标 Run", run_id=run_id)
            start = run.initial_session_message_count
            end = cast(int, run.terminal_session_message_count)
            messages = decode_session_messages(
                _messages(db, run.session_id, start, end), expected_count=end - start,
                start_count=start, path=self.path, operation="settle_goal_run",
            )
            evidence = GoalRunEvidence(result=project_result(run), messages=tuple(messages),
                                       calls=tuple(self._tools(db, run_id)),
                                       events=tuple(self._events(db, run_id)))
            result = decide_settlement(binding, current, evidence, now=now)
            if result.goal_changed:
                self._save_goal(db, bound, cast(GoalSnapshot, result.goal))
            _execute(db, "UPDATE goal_runs SET settled_at = ?, payload_json = ? WHERE run_id = ?",
                     (now.isoformat(), _dump_json(result.binding), run_id))
            return result

    def _check_lane(self, db: Connection, run: RunRecord) -> None:
        if self._lane(db, run.session_id) != run.run_id:
            raise IrisRunConflictError("session lane owner 已变化", run_id=run.run_id)

    def _active(self, db: Connection, command: cmd._ActiveCommand) -> RunRecord:
        run = self._run(db, command.run_id)
        tr.validate_active(run, command)
        self._check_lane(db, run)
        return run

    def _ordinal(self, db: Connection, run_id: str) -> int:
        sql = "SELECT MAX(ordinal) FROM run_activations WHERE run_id = ?"
        row = db.execute(sql, (run_id,)).fetchone()
        return int(row[0]) + 1

    def _activation(self, db: Connection, activation_id: str | None) -> ActivationRecord:
        sql = "SELECT * FROM run_activations WHERE activation_id = ?"
        activation = _one(db, ActivationRecord, sql, activation_id)
        if activation is None:
            raise IrisRunConflictError("activation fence 已变化", activation_id=activation_id)
        return activation

    def _suspend_activation(self, db: Connection, item: ActivationRecord, now: datetime) -> None:
        settled = tr.settle_activation(item, outcome=ActivationOutcome.SUSPENDED, ended_at=now)
        self._end_activation(db, settled)

    def _insert_activation(self, db: Connection, item: ActivationRecord) -> None:
        _execute(db, "INSERT INTO run_activations VALUES (?,?,?,?,?)",
                 (item.activation_id, item.run_id, item.ordinal, item.status, _dump_json(item)))

    def _end_activation(self, db: Connection, item: ActivationRecord) -> None:
        _cas(db, "UPDATE run_activations SET status = ?, payload_json = ? "
             "WHERE activation_id = ? AND run_id = ? AND status = 'active'",
             (item.status, _dump_json(item), item.activation_id, item.run_id))

    def _insert_interaction(self, db: Connection, item: HumanInteraction) -> None:
        _execute(db, "INSERT INTO run_interactions VALUES (?,?,?,?,?)",
                 (item.interaction_id, item.run_id, item.status, item.version, _dump_json(item)))

    def _update_interaction(self, db: Connection, old: HumanInteraction,
                            new: HumanInteraction) -> None:
        _cas(db, "UPDATE run_interactions SET status = ?, version = ?, payload_json = ? "
             "WHERE interaction_id = ? AND version = ?",
             (new.status, new.version, _dump_json(new), old.interaction_id, old.version))

    def _prepare(self, db: Connection, run: RunRecord, calls: list[RunToolCallRecord]) -> None:
        for call in calls:
            if call.run_id != run.run_id or call.phase is not ToolCallPhase.PREPARED:
                raise IrisRunStateError("prepared tool call 的 run/phase 不一致")
            _execute(db, "INSERT INTO run_tool_calls VALUES (?,?,?,?,?,?)",
                     (run.run_id, call.tool_call_id, call.step_index, call.ordinal,
                      call.version, _dump_json(call)))

    def _update_tool(self, db: Connection, old: RunToolCallRecord, new: RunToolCallRecord) -> None:
        _cas(db, "UPDATE run_tool_calls SET version = ?, payload_json = ? "
             "WHERE run_id = ? AND tool_call_id = ? AND version = ?",
             (new.version, _dump_json(new), old.run_id, old.tool_call_id, old.version))

    def _update_checkpoint(self, db: Connection, old: RunCheckpoint, new: RunCheckpoint) -> None:
        _cas(db, "UPDATE run_checkpoints SET sequence = ?, payload_json = ? "
             "WHERE run_id = ? AND sequence = ?",
             (new.sequence, _dump_json(new), old.run_id, old.sequence))

    def _touch(self, db: Connection, sid: str, revision: int, now: datetime) -> None:
        _cas(db, "UPDATE sessions SET updated_at = MAX(updated_at, ?) "
             "WHERE session_id = ? AND revision = ?", (now.isoformat(), sid, revision))

    def _append(
        self, db: Connection, session: _SessionMetadata, delta: list[Msg], now: datetime,
        window: SessionContextWindow | None = None,
    ) -> int | None:
        sid = session.session_id
        if not delta and window is None:
            self._touch(db, sid, session.revision, now)
            return None
        extra = ""
        values: list[object] = []
        if delta:
            row = db.execute("SELECT tool_discovery_json,last_ordinary_user_index FROM sessions "
                             "WHERE session_id = ?", (sid,)).fetchone()
            old = SessionReadState.model_construct(
                tool_discovery=_decode_model(SessionToolDiscovery, row[0]),
                last_ordinary_user_index=_INDEX.validate_python(row[1]),
            )
            state = advance_session_read_state(old, session.message_count, delta)
            if state.tool_discovery is not old.tool_discovery:
                extra += ", tool_discovery_json = ?"
                values.append(_dump_json(state.tool_discovery))
            if state.last_ordinary_user_index != old.last_ordinary_user_index:
                extra += ", last_ordinary_user_index = ?"
                values.append(state.last_ordinary_user_index)
        _cas(db, "UPDATE sessions SET revision = revision + 1, message_count = message_count + ?, "
             f"updated_at = ?, context_window_json = COALESCE(?, context_window_json){extra} "
             "WHERE session_id = ? AND revision = ? AND message_count = ?",
             (len(delta), now.isoformat(), _dump_json(window) if window else None,
              *values, sid, session.revision, session.message_count))
        _executemany(
            db, "INSERT INTO session_messages VALUES (?,?,?)",
            [(sid, i, _dump_json(msg)) for i, msg in enumerate(delta, session.message_count + 1)],
        )
        return session.revision + 1

    def _insert_events(self, db: Connection, events: tuple[RunEvent, ...]) -> None:
        for event in events:
            _execute(db, "INSERT INTO run_events VALUES (?,?,?)",
                     (event.run_id, event.sequence, _dump_json(event)))

    def _commit(
        self, db: Connection, run: RunRecord, updated: RunRecord, checkpoint: RunCheckpoint,
        events: tuple[RunEvent, ...] = (), *, previous: RunCheckpoint | None = None,
        revision: int | None = None, interaction: HumanInteraction | None = None,
        result: RunResult | None = None,
    ) -> RunCommit:
        _cas(db, "UPDATE agent_runs SET phase = ?, run_revision = ?, payload_json = ? "
             "WHERE run_id = ? AND run_revision = ?",
             (updated.phase, updated.revision, _dump_json(updated), run.run_id, run.revision))
        if previous is not None:
            self._update_checkpoint(db, previous, checkpoint)
        self._insert_events(db, events)
        return RunCommit(run=updated, checkpoint=checkpoint, events=events,
                         session_revision=revision, interaction=interaction, result=result)

    def create_run(self, command: cmd.CreateRun) -> RunCommit:
        """原子创建运行、会话占用、激活和初始检查点。"""
        with self._transaction("create_run", write=True) as db:
            return self._create_run(db, command)

    def _create_run(self, db: Connection, command: cmd.CreateRun) -> RunCommit:
        sid = command.request.session_id
        owner = self._lane(db, sid)
        if owner is not None:
            raise IrisRunConflictError("session lane 已被占用", session_id=sid, owner_run_id=owner)
        session = self._select_session_metadata(db, sid)
        revision = session.revision if session else 0
        run, activation, events = tr.build_initial_run(
            command, revision, session.message_count if session else 0
        )
        if session:
            self._touch(db, sid, revision, command.now)
        else:
            _execute(db, "INSERT INTO sessions(session_id,updated_at) VALUES (?,?)",
                     (sid, command.now.isoformat()))
        _execute(
            db, "INSERT INTO agent_runs VALUES (?,?,?,?,?,?)",
            (run.run_id, sid, run.phase, run.revision, run.created_at.isoformat(), _dump_json(run)),
        )
        _execute(db, "INSERT INTO session_run_lanes VALUES (?,?,?,?)",
                 (sid, run.run_id, run.revision, command.now.isoformat()))
        self._insert_activation(db, activation)
        checkpoint = command.initial_checkpoint
        _execute(db, "INSERT INTO run_checkpoints VALUES (?,?,?)",
                 (run.run_id, checkpoint.sequence, _dump_json(checkpoint)))
        self._insert_events(db, events)
        return RunCommit(run=run, checkpoint=checkpoint, events=events)

    def _history(self, db: Connection, run: RunRecord, expected: int) -> _SessionMetadata:
        session = self._session(db, run)
        if session.revision != expected:
            raise IrisRunConflictError("session revision 已变化", session_id=run.session_id,
                                       expected=expected, actual=session.revision)
        return session

    def _step(self, db: Connection,
              command: cmd._HistoryCommand) -> tuple[RunRecord, _SessionMetadata, RunCheckpoint]:
        run = self._active(db, command)
        session = self._history(db, run, command.expected_session_revision)
        old = self._require_checkpoint(db, run.run_id)
        if isinstance(command, (cmd.CommitModelStep, cmd.SuspendRun)):
            tr.validate_checkpoint_replacement(
                run, old, command.checkpoint, command.activation_id,
                session.revision + bool(command.message_delta), command.usage,
            )
        return run, session, old

    def reserve_model_step(self, command: cmd.ReserveModelStep) -> ModelStepReservationResult:
        """检查预算并原子预留一次模型调用。"""
        with self._transaction("reserve_model_step", write=True) as db:
            run = self._active(db, command)
            checkpoint = self._require_checkpoint(db, run.run_id)
            if run.usage.model_steps_reserved >= run.options.limits.max_model_steps:
                return ModelStepReservationResult(
                    granted=False, commit=RunCommit(run=run, checkpoint=checkpoint)
                )
            updated, new, event = tr.build_reservation(run, checkpoint, command)
            self._touch(db, run.session_id, checkpoint.session_revision, command.now)
            commit = self._commit(db, run, updated, new, (event,), previous=checkpoint)
            return ModelStepReservationResult(granted=True, commit=commit)

    def record_compaction_usage(self, command: cmd.RecordCompactionUsage) -> RunCommit:
        """仅累加摘要调用用量。"""
        with self._transaction("record_compaction_usage", write=True) as db:
            run = self._active(db, command)
            updated = tr.advance(
                run, command.now, usage=tr.add_compaction_usage(run.usage, command.usage)
            )
            return self._commit(db, run, updated, self._require_checkpoint(db, run.run_id))

    def commit_context_projection(self, command: cmd.CommitContextProjection) -> RunCommit:
        """在模型边界追加正文投影。"""
        return self._project("commit_context_projection", command)

    def commit_compaction(self, command: cmd.CommitCompaction) -> RunCommit:
        """推进摘要截点和窗口。"""
        return self._project("commit_compaction", command)

    def _project(self, operation: str,
                 command: cmd.CommitContextProjection | cmd.CommitCompaction) -> RunCommit:
        with self._transaction(operation, write=True) as db:
            run, session, old = self._step(db, command)
            tr.validate_context_commit(run, old, command.checkpoint)
            revision = session.revision + 1
            tr.validate_checkpoint_replacement(
                run, old, command.checkpoint, command.activation_id, revision, run.usage
            )
            events: tuple[RunEvent, ...] = ()
            if isinstance(command, cmd.CommitCompaction):
                count = command.compaction.covered_message_count
                previous = session.compaction.covered_message_count if session.compaction else 0
                if not previous < count <= session.message_count:
                    raise IrisRunStateError("摘要覆盖必须前移且不能超过原文消息数")
                window = command.context_window
                payload = {"covered_message_count": count,
                           "before_input_tokens": command.before_input_tokens,
                           "after_input_tokens": command.after_input_tokens}
                event = tr.make_event(run, RunEventKind.CONTEXT_COMPACTED, command.now,
                                      sequence=run.last_event_sequence + 1,
                                      activation_id=command.activation_id, payload=payload)
                events = (event,)
                summary = _dump_json(command.compaction)
            else:
                current = cast(SessionContextWindow, session.context_window)
                window = tr.append_result_projections(current, command.additions)
                summary = None
            _cas(db, "UPDATE sessions SET revision = ?, compaction_json = "
                 "COALESCE(?, compaction_json), "
                 "context_window_json = ?, updated_at = ? WHERE session_id = ? AND revision = ?",
                 (revision, summary, _dump_json(window), command.now.isoformat(),
                  session.session_id, session.revision))
            updated = tr.advance(run, command.now, checkpoint_sequence=command.checkpoint.sequence,
                                 last_event_sequence=run.last_event_sequence + len(events))
            return self._commit(db, run, updated, command.checkpoint, events,
                                previous=old, revision=revision)

    def commit_run_input(self, command: cmd.CommitRunInput) -> RunCommit:
        """提交输入并初始化首轮窗口。"""
        with self._transaction("commit_run_input", write=True) as db:
            run, session, old = self._step(db, command)
            tr.validate_run_input_transition(old, command.checkpoint)
            window = command.initial_context_window
            tr.validate_context_window_initialization(session.context_window, window)
            changed = bool(command.message_delta or window is not None)
            tr.validate_checkpoint_replacement(
                run, old, command.checkpoint, command.activation_id, session.revision + changed,
                run.usage,
            )
            updated = tr.advance(run, command.now, checkpoint_sequence=command.checkpoint.sequence)
            revision = None
            if changed:
                revision = self._append(db, session, command.message_delta, command.now, window)
            return self._commit(db, run, updated, command.checkpoint,
                                previous=old, revision=revision)

    def commit_model_step(self, command: cmd.CommitModelStep) -> RunCommit:
        """提交模型响应及本步工具意图。"""
        with self._transaction("commit_model_step", write=True) as db:
            run, session, old = self._step(db, command)
            tr.validate_step_usage(run, command.usage)
            self._prepare(db, run, command.prepared_tool_calls)
            updated, event = tr.build_model_step(run, command)
            revision = self._append(db, session, command.message_delta, command.now)
            return self._commit(db, run, updated, command.checkpoint, (event,),
                                previous=old, revision=revision)

    def claim_tool_call(self, command: cmd.ClaimToolCall) -> RunCommit:
        """在执行副作用前占用工具调用。"""
        with self._transaction("claim_tool_call", write=True) as db:
            run = self._active(db, command)
            call = self._require_tool(db, run.run_id, command.tool_call_id)
            tr.validate_claim(run, call, command)
            checkpoint = self._require_checkpoint(db, run.run_id)
            claimed = tr.update_call(call, ToolCallPhase.CLAIMED, command.now,
                                     claim_activation_id=command.activation_id,
                                     claimed_at=command.now)
            self._update_tool(db, call, claimed)
            self._touch(db, run.session_id, checkpoint.session_revision, command.now)
            updated = tr.advance(run, command.now, last_event_sequence=run.last_event_sequence + 1)
            event = tr.make_event(updated, RunEventKind.TOOL_CALL_CLAIMED, command.now,
                                  sequence=updated.last_event_sequence,
                                  activation_id=command.activation_id, step_index=call.step_index,
                                  correlation_id=call.tool_call_id)
            return self._commit(db, run, updated, checkpoint, (event,))

    def commit_tool_result(self, command: cmd.CommitToolResult) -> RunCommit:
        """核对调用身份和执行授权，提交工具结果。"""
        with self._transaction("commit_tool_result", write=True) as db:
            run, session, old = self._step(db, command)
            call = self._require_tool(db, run.run_id, command.tool_call_id)
            tr.validate_tool_result(call, command, lambda key: self._interaction(db, key))
            tr.validate_checkpoint_replacement(
                run, old, command.checkpoint, command.activation_id,
                session.revision + bool(command.message_delta), run.usage,
            )
            self._update_tool(
                db, call, tr.commit_tool_call(call, result=command.result, now=command.now)
            )
            updated = tr.advance(run, command.now, usage=tr.commit_tool_usage(run.usage),
                                 checkpoint_sequence=command.checkpoint.sequence,
                                 last_event_sequence=run.last_event_sequence + 1)
            event = tr.make_event(updated, RunEventKind.TOOL_CALL_COMMITTED, command.now,
                                  sequence=updated.last_event_sequence,
                                  activation_id=command.activation_id, step_index=call.step_index,
                                  correlation_id=call.tool_call_id)
            revision = self._append(db, session, command.message_delta, command.now)
            return self._commit(db, run, updated, command.checkpoint, (event,),
                                previous=old, revision=revision)

    def suspend_run(self, command: cmd.SuspendRun) -> RunCommit:
        """将当前工具绑定到唯一待处理交互，结束当前激活。"""
        with self._transaction("suspend_run", write=True) as db:
            run, session, old = self._step(db, command)
            interaction = command.pending_interaction
            tr.validate_pending_interaction(run, interaction)
            self._prepare(db, run, command.prepared_tool_calls)
            tool = self._tool(db, run.run_id, interaction.tool_call_id)
            bound = tr.bind_interaction_tool(interaction, tool)
            self._update_tool(db, cast(RunToolCallRecord, tool), bound)
            self._insert_interaction(db, interaction)
            activation = self._activation(db, command.activation_id)
            self._suspend_activation(db, activation, command.now)
            updated = tr.advance(run, command.now, phase=RunPhase.WAITING,
                                 current_activation_id=None,
                                 pending_interaction_id=interaction.interaction_id,
                                 usage=command.usage, assistant_message=command.assistant_message,
                                 checkpoint_sequence=command.checkpoint.sequence,
                                 last_event_sequence=run.last_event_sequence + 1)
            event = tr.make_event(updated, RunEventKind.INTERACTION_SUSPENDED, command.now,
                                  sequence=updated.last_event_sequence,
                                  activation_id=command.activation_id,
                                  step_index=interaction.step_index,
                                  correlation_id=interaction.interaction_id)
            revision = self._append(db, session, command.message_delta, command.now)
            return self._commit(db, run, updated, command.checkpoint, (event,), previous=old,
                                revision=revision, interaction=interaction,
                                result=project_result(updated, interaction))

    def resolve_interaction(self, command: cmd.ResolveInteraction) -> RunCommit:
        """按版本保存首次响应，重复响应须一致。"""
        with self._transaction("resolve_interaction", write=True) as db:
            run = self._run(db, command.run_id)
            if run.phase is not RunPhase.WAITING:
                raise IrisRunStateError("只有 waiting run 可以回答交互")
            interaction = self._require_interaction(db, command.interaction_id)
            tr.validate_resolution(run, interaction, command)
            checkpoint = self._require_checkpoint(db, run.run_id)
            if interaction.status is InteractionStatus.RESOLVED:
                if interaction.response != command.response:
                    raise IrisRunConflictError("interaction 已保存不同 response")
                return RunCommit(run=run, checkpoint=checkpoint, interaction=interaction,
                                 result=project_result(run, interaction))
            updated, resolved, event = tr.build_resolution(run, interaction, command)
            self._touch(db, run.session_id, checkpoint.session_revision, command.now)
            self._update_interaction(db, interaction, resolved)
            return self._commit(db, run, updated, checkpoint, (event,), interaction=resolved,
                                result=project_result(updated, resolved))

    def resume_waiting_run(self, command: cmd.ResumeWaitingRun) -> RunCommit:
        """从已回答交互建立新的激活。"""
        with self._transaction("resume_waiting_run", write=True) as db:
            run = self._run(db, command.run_id)
            tr.require_revision(run, command.expected_run_revision)
            if run.phase is not RunPhase.WAITING:
                raise IrisRunStateError("只有 waiting run 可以恢复")
            old = self._require_checkpoint(db, run.run_id)
            if old.sequence != command.expected_checkpoint_sequence:
                raise IrisRunConflictError("checkpoint sequence 已变化", run_id=run.run_id)
            interaction = self._require_interaction(db, run.pending_interaction_id)
            if interaction.status is not InteractionStatus.RESOLVED:
                raise IrisRunStateError("interaction 尚未回答")
            self._check_lane(db, run)
            updated, activation, new, closed, event = tr.build_resume(
                run, old, interaction, command, self._ordinal(db, run.run_id)
            )
            self._touch(db, run.session_id, old.session_revision, command.now)
            self._insert_activation(db, activation)
            self._update_interaction(db, interaction, closed)
            return self._commit(db, run, updated, new, (event,), previous=old, interaction=closed)

    def request_cancellation(self, command: cmd.RequestCancellation) -> RunCommit:
        """记录取消意图，保留会话占用和工具事实。"""
        with self._transaction("request_cancellation", write=True) as db:
            run = self._run(db, command.run_id)
            if run.phase is RunPhase.TERMINAL:
                raise IrisRunStateError("terminal run 不接受取消请求")
            tr.validate_fence(run, command.activation_id)
            checkpoint = self._require_checkpoint(db, run.run_id)
            pending = run.pending_interaction_id
            interaction = self._require_interaction(db, pending) if pending else None
            if run.cancellation_requested_at is not None:
                if run.cancellation_reason != command.reason:
                    raise IrisRunConflictError("已请求其他取消原因", run_id=run.run_id)
                return RunCommit(run=run, checkpoint=checkpoint, interaction=interaction,
                                 result=project_result(run, interaction) if interaction else None)
            tr.require_revision(run, command.expected_run_revision)
            updated, event = tr.build_cancellation(run, command)
            self._touch(db, run.session_id, checkpoint.session_revision, command.now)
            return self._commit(
                db, run, updated, checkpoint, (event,),
                result=project_result(updated, interaction) if interaction else None,
            )

    def _close_tools(
        self, db: Connection, run: RunRecord, checkpoint: RunCheckpoint,
        calls: list[RunToolCallRecord], now: datetime,
    ) -> tuple[_SessionMetadata, RunCheckpoint, list[RunToolCallRecord], int | None]:
        session = self._session(db, run)
        unknown: list[RunToolCallRecord] = []
        messages: list[Msg] = []
        for call in calls:
            if call.phase in (ToolCallPhase.CLAIMED, ToolCallPhase.PREPARED):
                updated, message = tr.build_terminal_tool_closure(call, now=now)
                messages.append(message)
                if call.phase is ToolCallPhase.CLAIMED:
                    self._update_tool(db, call, updated)
                    unknown.append(updated)
        if messages:
            revision = self._append(db, session, messages, now)
            checkpoint = checkpoint.model_copy(update={"session_revision": revision})
            count = session.message_count + len(messages)
            session = session.model_copy(update={"message_count": count})
        else:
            self._touch(db, run.session_id, checkpoint.session_revision, now)
            revision = None
        _cas(db, "DELETE FROM session_run_lanes WHERE session_id = ? AND run_id = ?",
             (run.session_id, run.run_id))
        return session, checkpoint, unknown, revision

    def finish_run(self, command: cmd.FinishRun) -> RunCommit:
        """关闭激活或交互，结算未完成工具并固定终态截点。"""
        with self._transaction("finish_run", write=True) as db:
            run = self._run(db, command.run_id)
            tr.require_revision(run, command.expected_run_revision)
            if run.phase is RunPhase.TERMINAL:
                raise IrisRunStateError("terminal run 不接受进一步 mutation", run_id=run.run_id)
            tr.validate_finish(run, command)
            old = self._require_checkpoint(db, run.run_id)
            closed = None
            if run.phase is RunPhase.WAITING:
                interaction = self._require_interaction(db, run.pending_interaction_id)
                closed = tr.closed_interaction(
                    interaction, command.now,
                    command.interaction_close_reason or command.stop_reason.value,
                )
                self._update_interaction(db, interaction, closed)
            else:
                activation = self._activation(db, run.current_activation_id)
                self._end_activation(db, tr.settle_activation(activation,
                                     outcome=tr.activation_outcome(command.stop_reason),
                                     ended_at=command.now))
            session, new, unknown, revision = self._close_tools(
                db, run, old, self._tools(db, run.run_id), command.now
            )
            updated, events = tr.build_finish(
                run, command, unknown, session.message_count, session.compaction
            )
            return self._commit(db, run, updated, new, events, previous=old if revision else None,
                                revision=revision, interaction=closed,
                                result=project_result(updated))

    def recover_active_run(self, command: cmd.RecoverActiveRun) -> RunCommit:
        """接管旧激活，保留未决副作用或结算已知结果。"""
        with self._transaction("recover_active_run", write=True) as db:
            run = self._run(db, command.run_id)
            tr.validate_recovery(run, command)
            self._check_lane(db, run)
            old = self._require_checkpoint(db, run.run_id)
            if old.sequence != command.expected_checkpoint_sequence:
                raise IrisRunConflictError("checkpoint sequence 已变化", run_id=run.run_id)
            activation = self._activation(db, command.expected_activation_id)
            calls = self._tools(db, run.run_id)
            claimed = any(call.phase is ToolCallPhase.CLAIMED for call in calls)
            abandoned, event = tr.build_abandonment(run, activation, command, claimed)
            self._end_activation(db, abandoned)
            if command.recovery_disposition is RecoveryDisposition.FINALIZE:
                session, new, _, revision = self._close_tools(db, run, old, calls, command.now)
                updated, terminal = tr.finalize_recovery(
                    run, old, command, claimed, session.message_count, session.compaction
                )
                return self._commit(db, run, updated, new, (event, terminal),
                                    previous=old if revision else None, revision=revision,
                                    result=project_result(updated))
            updated, fresh, new, started = tr.restart_recovery(
                run, old, command, cast(str, command.new_activation_id),
                self._ordinal(db, run.run_id),
            )
            self._touch(db, run.session_id, old.session_revision, command.now)
            self._insert_activation(db, fresh)
            return self._commit(db, run, updated, new, (event, started), previous=old)

    def _link(self, db: Connection, run_id: str, tool_id: str) -> SubagentRunLink | None:
        row = db.execute(
            "SELECT * FROM subagent_run_links WHERE parent_run_id = ? AND parent_tool_call_id = ?",
            (run_id, tool_id),
        ).fetchone()
        return SubagentRunLink.model_validate(dict(row)) if row else None

    def load_subagent_link(self, parent_run_id: str,
                           parent_tool_call_id: str) -> SubagentRunLink | None:
        """按父工具定位子运行。"""
        with self._transaction("load_subagent_link") as db:
            return self._link(db, parent_run_id, parent_tool_call_id)

    def load_parent_link(self, child_run_id: str) -> SubagentRunLink | None:
        """按子运行定位父工具。"""
        with self._transaction("load_parent_link") as db:
            sql = "SELECT * FROM subagent_run_links WHERE child_run_id = ?"
            row = db.execute(sql, (child_run_id,)).fetchone()
            return SubagentRunLink.model_validate(dict(row)) if row else None

    def _parent(
        self, db: Connection,
        command: cmd.AdmitChildRun | cmd.RebindSubagentProxy | cmd.FinalizeSubagentResult,
        now: datetime,
    ) -> tuple[RunRecord, RunToolCallRecord]:
        run = self._run(db, command.parent_run_id)
        tr.require_revision(run, command.expected_parent_run_revision)
        self._check_lane(db, run)
        tool = self._require_tool(db, run.run_id, command.parent_tool_call_id)
        tr.validate_parent_tool(run, tool, activation_id=command.parent_activation_id,
                                tool_version=command.expected_parent_tool_version, now=now)
        return run, tool

    def admit_child_run(self, command: cmd.AdmitChildRun) -> SubagentRunLink:
        """复用已有关系，或在同一事务创建并绑定子运行。"""
        with self._transaction("admit_child_run", write=True) as db:
            link = self._link(db, command.parent_run_id, command.parent_tool_call_id)
            if link:
                return link
            run, tool = self._parent(db, command, command.child_create.now)
            child = self._create_run(db, command.child_create)
            _execute(db, "INSERT INTO subagent_run_links VALUES (?,?,?,?)",
                     (run.run_id, tool.tool_call_id, child.run.run_id, command.agent_selector))
            return SubagentRunLink.model_construct(
                parent_run_id=run.run_id, parent_tool_call_id=tool.tool_call_id,
                child_run_id=child.run.run_id, agent_selector=command.agent_selector,
            )

    def _linked(
        self, db: Connection, command: cmd.RebindSubagentProxy | cmd.FinalizeSubagentResult
    ) -> tuple[RunRecord, RunToolCallRecord, SubagentRunLink, RunRecord]:
        run, tool = self._parent(db, command, command.now)
        link = self._link(db, run.run_id, tool.tool_call_id)
        if link is None:
            raise IrisRunConflictError("父工具缺少子运行", run_id=run.run_id)
        return run, tool, link, self._run(db, link.child_run_id)

    def rebind_subagent_proxy(self, command: cmd.RebindSubagentProxy) -> RunCommit:
        """将父工具绑定到子运行当前的待回答交互。"""
        with self._transaction("rebind_subagent_proxy", write=True) as db:
            run, tool, link, child = self._linked(db, command)
            if child.phase is not RunPhase.WAITING:
                raise IrisRunStateError("子运行必须处于等待状态")
            pending = self._require_interaction(db, child.pending_interaction_id)
            proxy = command.pending_proxy
            tr.validate_proxy_binding(run, tool, link, child, pending, proxy)
            if command.parent_activation_id is not None:
                if command.replaced_proxy_interaction_id is not None:
                    raise IrisRunStateError("活动父运行不能替换代理交互")
                activation = self._activation(db, command.parent_activation_id)
                self._suspend_activation(db, activation, command.now)
            else:
                current = self._require_interaction(db, run.pending_interaction_id)
                tr.validate_current_proxy(
                    run, tool, link, current, command.replaced_proxy_interaction_id
                )
                if current.status is not InteractionStatus.RESOLVED:
                    raise IrisRunStateError("只能替换已回答的代理交互")
                self._update_interaction(
                    db, current, tr.closed_interaction(current, command.now, "subagent_rebind")
                )
            old = self._require_checkpoint(db, run.run_id)
            updated, new, event = tr.build_rebind(run, tool, old, command)
            self._insert_interaction(db, proxy)
            self._update_tool(
                db, tool, tool.model_copy(update={"interaction_id": proxy.interaction_id})
            )
            return self._commit(db, run, updated, new, (event,), previous=old, interaction=proxy,
                                result=project_result(updated, proxy))

    def finalize_subagent_result(self, command: cmd.FinalizeSubagentResult) -> RunCommit:
        """子运行终态后提交父工具结果，必要时恢复父运行。"""
        with self._transaction("finalize_subagent_result", write=True) as db:
            run, tool, link, child = self._linked(db, command)
            tr.validate_final_result(command, tool, child)
            session = self._history(db, run, command.expected_parent_session_revision)
            old = self._require_checkpoint(db, run.run_id)
            activation_id = command.parent_activation_id or cast(str, command.resume_activation_id)
            tr.validate_checkpoint_replacement(
                run, old, command.checkpoint, activation_id,
                session.revision + bool(command.message_delta), run.usage,
            )
            closed = None
            if command.parent_activation_id is None:
                proxy = self._require_interaction(db, run.pending_interaction_id)
                tr.validate_current_proxy(run, tool, link, proxy, command.proxy_interaction_id)
                tr.validate_final_proxy(proxy, command.now)
                closed = tr.closed_interaction(proxy, command.now, "subagent_finalized")
                self._update_interaction(db, proxy, closed)
                self._insert_activation(
                    db, ActivationRecord(activation_id=activation_id, run_id=run.run_id,
                                     ordinal=self._ordinal(db, run.run_id),
                                     kind=ActivationKind.RESUME, status=ActivationStatus.ACTIVE,
                                     started_at=command.now),
                )
            updated, committed, events = tr.build_finalization(run, tool, command, activation_id)
            self._update_tool(db, tool, committed)
            revision = None
            if command.message_delta:
                revision = self._append(db, session, command.message_delta, command.now)
            return self._commit(db, run, updated, command.checkpoint, tuple(events), previous=old,
                                revision=revision, interaction=closed)


class SQLiteStore(_SQLiteLifecycleStore):
    """基于 SQLite 的持久化生命周期与目标存储。"""

