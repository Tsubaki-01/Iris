"""精确 lifecycle schema v12 的同步 SQLite store。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Annotated, Any, Protocol, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from ..exceptions import (
    IrisGoalConflictError,
    IrisGoalNotFoundError,
    IrisGoalPersistenceError,
    IrisGoalStateError,
    IrisLifecycleSchemaError,
    IrisRunConflictError,
    IrisRunNotFoundError,
    IrisRunPersistenceError,
    IrisRunRecoveryError,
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
from ..hitl.models import (
    HumanInteraction,
    HumanInteractionRequest,
    HumanInteractionResponse,
    InteractionStatus,
    PermissionInteractionResponse,
    QuestionInteractionResponse,
)
from ..lifecycle.history import (
    ChildRunPage,
    ChildRunSummary,
    ForkPointCursor,
    ForkPointPage,
    RunCursor,
    RunHistorySnapshot,
    RunMessageSlice,
    RunPage,
    SessionContextSnapshot,
    SessionCursor,
    SessionHeader,
    SessionMessagePage,
    SessionPage,
    SessionSummary,
)
from ..lifecycle.models import (
    ActivationKind,
    ActivationOutcome,
    ActivationRecord,
    ActivationStatus,
    AgentRunOptions,
    AgentRunRequest,
    CheckpointResumability,
    RecoveryDisposition,
    RunCheckpoint,
    RunControlSnapshot,
    RunErrorInfo,
    RunEvent,
    RunEventKind,
    RunPhase,
    RunRecord,
    RunResult,
    RunStopReason,
    RunToolCallRecord,
    RunUsage,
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
from ..lifecycle.store import (
    AdmitChildRun,
    ClaimToolCall,
    CommitCompaction,
    CommitContextProjection,
    CommitModelStep,
    CommitRunInput,
    CommitToolResult,
    CreateRun,
    FinalizeSubagentResult,
    FinishRun,
    ForkSession,
    ModelStepReservationResult,
    RebindSubagentProxy,
    RecordCompactionUsage,
    RecoverActiveRun,
    RequestCancellation,
    ReserveModelStep,
    ResolveInteraction,
    ResumeWaitingRun,
    RunCommit,
    SuspendRun,
)
from ..lifecycle.transitions import (
    abandon_activation,
    add_model_failure_usage,
    claim_tool_call,
    commit_tool_call,
    commit_tool_usage,
    replace_run,
    reserve_model_step,
    settle_activation,
    validate_run_input_transition,
)
from ..message.message import Msg, TextBlock
from ..tools.base import ToolErrorInfo, ToolResult
from ._compaction import add_compaction_usage, validate_compaction_commit
from ._context_projection import append_result_projections, validate_context_commit
from ._navigation import child_run_page, run_page, session_page
from ._serialization import jsonable as _jsonable
from ._session_history import (
    build_fork_point_page,
    project_fork_point,
    run_message_slice_bounds,
    validate_context_window_initialization,
    validate_fork_source,
)
from ._session_projection import advance_session_read_state, protected_run_indices
from ._sqlite_messages import decode_session_message, decode_session_messages
from ._sqlite_schema import create_schema, require_exact_schema
from ._subagent import (
    validate_current_proxy,
    validate_final_proxy,
    validate_final_result,
    validate_parent_tool,
    validate_proxy_binding,
)
from ._terminal_closure import build_terminal_tool_closure
from ._tool_results import is_preflight_result

_CommandT = TypeVar("_CommandT")
_MutationT = TypeVar("_MutationT")
_ReadT = TypeVar("_ReadT")
_RESPONSE_ADAPTER = TypeAdapter(HumanInteractionResponse)
_SESSION_REVISION_ADAPTER = TypeAdapter(Annotated[int, Field(ge=0, strict=True)])
_OPTIONAL_INDEX_ADAPTER = TypeAdapter(Annotated[int, Field(ge=0, strict=True)] | None)


class _ActiveCommand(Protocol):
    """Active mutation 共用的 CAS 与 activation fence 输入。"""

    run_id: str
    expected_run_revision: int
    activation_id: str


class _SessionMetadata(BaseModel):
    """SQLite session aggregate 的私有 CAS metadata。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str
    revision: int = Field(ge=0, strict=True)
    message_count: int = Field(ge=0, strict=True)
    updated_at: datetime | None
    forked_from_run_id: str | None = None
    compaction: SessionCompaction | None = None
    context_window: SessionContextWindow | None = None

    @field_validator("session_id")
    @classmethod
    def _validate_session_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("session_id 不能为空")
        return value

    @field_validator("updated_at")
    @classmethod
    def _validate_updated_at(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.utcoffset() is None:
            raise ValueError("updated_at 必须包含时区")
        return value


class SQLiteStore:
    """使用一个 SQLite 文件持久化完整 ``LifecycleStore`` aggregate。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = RLock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            is_empty = not self.path.exists() or self.path.stat().st_size == 0
            if is_empty:
                with closing(self._connect()) as connection, connection:
                    create_schema(connection)
            self._source_id = require_exact_schema(self.path)
        except IrisLifecycleSchemaError:
            raise
        except (OSError, sqlite3.Error) as exc:
            raise IrisRunPersistenceError(
                "无法初始化 lifecycle SQLite store",
                path=str(self.path),
            ) from exc

    @property
    def source_id(self) -> str:
        """返回数据库创建时保存的来源身份，重开数据库保持不变。"""
        return self._source_id

    def backup(self, destination: Path) -> None:
        """导出完整一致副本，保留来源身份和所有 lifecycle 关联。"""
        if destination.resolve() == self.path.resolve():
            raise IrisRunPersistenceError("备份目标不能是当前数据库", path=str(destination))
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, closing(self._connect()) as source:
                with closing(sqlite3.connect(destination)) as target:
                    source.backup(target)
        except (OSError, sqlite3.Error) as exc:
            raise IrisRunPersistenceError(
                "lifecycle 备份失败", path=str(destination), operation="backup"
            ) from exc

    def get_current_goal(self, session_id: str) -> GoalSnapshot | None:
        """读取会话当前目标，不触发结算或执行。"""
        return self._goal_transaction(
            "get_current_goal",
            lambda connection: self._select_current_goal(connection, session_id),
        )

    def get_goal(self, goal_id: str) -> GoalSnapshot:
        """按身份读取目标，包含已清除的历史目标。"""
        return self._goal_transaction(
            "get_goal", lambda connection: self._require_goal(connection, goal_id)[0]
        )

    def get_goal_run(self, run_id: str) -> GoalRunBinding | None:
        """读取自动 Run 的目标绑定，普通 Run 返回空。"""

        def read(connection: sqlite3.Connection) -> GoalRunBinding | None:
            row = connection.execute(
                "SELECT * FROM goal_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            return None if row is None else _row_to_goal_run(row)

        return self._goal_transaction("get_goal_run", read)

    def list_unsettled_goal_runs(self, session_id: str) -> tuple[GoalRunBinding, ...]:
        """列出整个会话未结算绑定，保留已清除目标的待结算事实。"""
        return self._goal_transaction(
            "list_unsettled_goal_runs",
            lambda connection: tuple(
                _row_to_goal_run(row)
                for row in connection.execute(
                    "SELECT goal_runs.* FROM goal_runs JOIN goals USING (goal_id) "
                    "WHERE goals.session_id = ? AND goal_runs.settled_at IS NULL "
                    "ORDER BY goals.created_at, goals.goal_id, goal_runs.round_no",
                    (session_id,),
                )
            ),
        )

    def create_goal(self, command: CreateGoal) -> GoalSnapshot:
        """在同一事务中创建缺失的空 session 和唯一当前目标。"""

        def create(connection: sqlite3.Connection) -> GoalSnapshot:
            current = self._select_current_goal(connection, command.session_id)
            require_goal_creation(current)
            goal = create_goal_snapshot(command)
            if current is not None:
                _execute(
                    connection,
                    "UPDATE goals SET is_current = 0 WHERE goal_id = ?",
                    (current.goal_id,),
                )
            _execute(
                connection,
                "INSERT INTO sessions(session_id, revision, message_count, updated_at) "
                "VALUES (?, 0, 0, ?) ON CONFLICT(session_id) DO NOTHING",
                (command.session_id, command.now.isoformat()),
            )
            _execute(
                connection,
                "INSERT INTO goals(goal_id, session_id, revision, objective, status, reason_json, "
                "max_rounds, rounds_started, run_options_json, created_at, updated_at, is_current) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                _goal_values(goal),
            )
            return goal

        return self._goal_transaction("create_goal", create, write=True)

    def update_goal(self, command: GoalUpdate) -> GoalSnapshot | None:
        """按 Goal CAS 更新目标，不修改会话历史或 Run。"""

        def update(connection: sqlite3.Connection) -> GoalSnapshot | None:
            if isinstance(command, ClearGoal):
                current = self._select_current_goal(connection, command.session_id)
                if current is None and command.expected is None:
                    return None
                if current is None or command.expected is None:
                    raise IrisGoalConflictError("当前目标已变化", session_id=command.session_id)
                goal = current
                is_current = True
            else:
                goal, is_current = self._require_goal(connection, command.expected.goal_id)
            require_current_goal(goal, command.expected, is_current=is_current)
            resumable = False
            if isinstance(command, ResumeGoal):
                resumable = (
                    connection.execute(
                        "SELECT 1 FROM goal_runs JOIN agent_runs USING (run_id) "
                        "WHERE goal_runs.goal_id = ? AND agent_runs.phase != 'terminal' LIMIT 1",
                        (goal.goal_id,),
                    ).fetchone()
                    is not None
                )
            updated = apply_goal_update(goal, command, has_resumable_run=resumable)
            if updated.revision != goal.revision:
                self._persist_goal_update(
                    connection, goal, updated, is_current=not isinstance(command, ClearGoal)
                )
            return updated

        return self._goal_transaction("update_goal", update, write=True)

    def admit_goal_run(self, command: AdmitGoalRun) -> GoalAdmission:
        """同事务完成普通 Run 准入、目标绑定和轮数推进。"""

        def admit(connection: sqlite3.Connection) -> GoalAdmission:
            goal, is_current = self._require_goal(connection, command.expected.goal_id)
            require_current_goal(goal, command.expected, is_current=is_current)
            if (
                connection.execute(
                    "SELECT 1 FROM goal_runs WHERE goal_id = ? AND settled_at IS NULL LIMIT 1",
                    (goal.goal_id,),
                ).fetchone()
                is not None
            ):
                raise IrisGoalStateError("上一轮目标执行尚未结算", goal_id=goal.goal_id)
            updated, binding = admit_goal_snapshot(goal, command)
            commit = self._create_run(connection, command.create_run)
            _execute(
                connection,
                "INSERT INTO goal_runs(run_id, goal_id, round_no, admission_revision, "
                "settled_at, applied_report_call_id) VALUES (?, ?, ?, ?, NULL, NULL)",
                (binding.run_id, binding.goal_id, binding.round_no, binding.admission_revision),
            )
            self._persist_goal_update(connection, goal, updated, is_current=True)
            return GoalAdmission(commit=commit, goal=updated, binding=binding)

        return self._goal_transaction("admit_goal_run", admit, write=True)

    def settle_goal_run(self, run_id: str, *, now: datetime) -> GoalSettlement:
        """同事务读取终态、工具、事件和本轮有界历史，并结算目标及绑定。"""
        operation = "settle_goal_run"

        def settle(connection: sqlite3.Connection) -> GoalSettlement:
            row = connection.execute(
                "SELECT * FROM goal_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise IrisGoalStateError("Run 没有目标绑定", run_id=run_id)
            binding = _row_to_goal_run(row)
            bound_goal, _ = self._require_goal(connection, binding.goal_id)
            current = self._select_current_goal(connection, bound_goal.session_id)
            if binding.settled_at is not None:
                return GoalSettlement(binding=binding, goal=current, goal_changed=False)
            run = self._require_run(connection, run_id, operation=operation)
            if run.phase is not RunPhase.TERMINAL:
                raise IrisGoalStateError("只能结算终态目标 Run", run_id=run_id)
            start = run.initial_session_message_count
            end = cast(int, run.terminal_session_message_count)
            rows = connection.execute(
                "SELECT ordinal, message_json FROM session_messages "
                "WHERE session_id = ? AND ordinal > ? AND ordinal <= ? ORDER BY ordinal",
                (run.session_id, start, end),
            ).fetchall()
            messages = decode_session_messages(
                rows,
                expected_count=end - start,
                start_count=start,
                path=self.path,
                operation=operation,
            )
            evidence = GoalRunEvidence(
                result=project_result(run, None),
                messages=tuple(messages),
                calls=tuple(
                    _row_to_tool_call(row)
                    for row in connection.execute(
                        "SELECT * FROM run_tool_calls WHERE run_id = ? "
                        "ORDER BY step_index, ordinal",
                        (run_id,),
                    )
                ),
                events=tuple(
                    _row_to_event(row)
                    for row in connection.execute(
                        "SELECT * FROM run_events WHERE run_id = ? ORDER BY sequence",
                        (run_id,),
                    )
                ),
            )
            settlement = decide_settlement(binding, current, evidence, now=now)
            if settlement.goal_changed:
                self._persist_goal_update(connection, current, settlement.goal, is_current=True)
            _execute(
                connection,
                "UPDATE goal_runs SET settled_at = ?, applied_report_call_id = ? WHERE run_id = ?",
                (
                    settlement.binding.settled_at.isoformat(),
                    settlement.binding.applied_report_call_id,
                    run_id,
                ),
            )
            return settlement

        return self._goal_transaction(operation, settle, write=True)

    def _goal_transaction(
        self,
        operation: str,
        handler: Callable[[sqlite3.Connection], _MutationT],
        *,
        write: bool = False,
    ) -> _MutationT:
        """在 Goal 存储边界归一化 SQL、编码与 durable row 解析错误。"""
        with self._lock:
            try:
                with closing(self._connect()) as connection, connection:
                    _execute(connection, "BEGIN IMMEDIATE" if write else "BEGIN")
                    result = handler(connection)
                    connection.commit()
                    return result
            except sqlite3.IntegrityError as exc:
                raise IrisGoalConflictError(
                    "Goal SQLite constraint 冲突", path=str(self.path), operation=operation
                ) from exc
            except (sqlite3.Error, IrisRunPersistenceError, ValueError, TypeError) as exc:
                raise IrisGoalPersistenceError(
                    "Goal SQLite 读写或持久化解析失败", path=str(self.path), operation=operation
                ) from exc

    def _select_current_goal(
        self, connection: sqlite3.Connection, session_id: str
    ) -> GoalSnapshot | None:
        row = connection.execute(
            "SELECT * FROM goals WHERE session_id = ? AND is_current = 1", (session_id,)
        ).fetchone()
        return None if row is None else _row_to_goal(row)

    def _require_goal(
        self, connection: sqlite3.Connection, goal_id: str
    ) -> tuple[GoalSnapshot, bool]:
        row = connection.execute("SELECT * FROM goals WHERE goal_id = ?", (goal_id,)).fetchone()
        if row is None:
            raise IrisGoalNotFoundError("目标不存在", goal_id=goal_id)
        return _row_to_goal(row), row["is_current"] == 1

    def _persist_goal_update(
        self,
        connection: sqlite3.Connection,
        current: GoalSnapshot,
        updated: GoalSnapshot,
        *,
        is_current: bool,
    ) -> None:
        cursor = _execute(
            connection,
            "UPDATE goals SET revision = ?, objective = ?, status = ?, reason_json = ?, "
            "max_rounds = ?, rounds_started = ?, run_options_json = ?, updated_at = ?, "
            "is_current = ? WHERE goal_id = ? AND revision = ? AND is_current = 1",
            (
                updated.revision,
                updated.objective,
                updated.status.value,
                _dump_json(updated.reason) if updated.reason is not None else None,
                updated.max_rounds,
                updated.rounds_started,
                _dump_json(updated.run_options),
                updated.updated_at.isoformat(),
                int(is_current),
                current.goal_id,
                current.revision,
            ),
        )
        if cursor.rowcount != 1:
            raise IrisGoalConflictError("目标已变化", goal_id=current.goal_id)

    def load_subagent_link(
        self, parent_run_id: str, parent_tool_call_id: str
    ) -> SubagentRunLink | None:
        """读取 exact parent key 对应的三字段 link。"""
        return self._read(
            "load_subagent_link",
            lambda connection: self._select_subagent_link(
                connection,
                parent_run_id,
                parent_tool_call_id,
                operation="load_subagent_link",
            ),
        )

    def _select_subagent_link(
        self, connection: sqlite3.Connection, run_id: str, tool_call_id: str, *, operation: str
    ) -> SubagentRunLink | None:
        """从 durable row 的解析边界加载 link。"""
        row = connection.execute(
            "SELECT * FROM subagent_run_links WHERE parent_run_id = ? AND parent_tool_call_id = ?",
            (run_id, tool_call_id),
        ).fetchone()
        return (
            None
            if row is None
            else _decode_row(
                _subagent_link_from_row,
                row,
                path=self.path,
                operation=operation,
            )
        )

    def _require_subagent_link(
        self, connection: sqlite3.Connection, run_id: str, tool_call_id: str, *, operation: str
    ) -> SubagentRunLink:
        """要求 exact parent key 已有 child，不扫描或创建替代。"""
        link = self._select_subagent_link(connection, run_id, tool_call_id, operation=operation)
        if link is None:
            raise IrisRunConflictError("parent tool 缺少 Sub Agent link", run_id=run_id)
        return link

    def _require_subagent_parent(
        self,
        connection: sqlite3.Connection,
        command: AdmitChildRun | RebindSubagentProxy | FinalizeSubagentResult,
        now: datetime,
        *,
        operation: str,
    ) -> tuple[RunRecord, RunToolCallRecord]:
        """在当前事务中核对 parent mutation 的 CAS 与操作边界。"""
        run = self._require_run(connection, command.parent_run_id, operation=operation)
        self._require_revision(run, command.expected_parent_run_revision)
        self._require_lane(connection, run)
        tool = self._require_tool_call(
            connection, run.run_id, command.parent_tool_call_id, operation=operation
        )
        validate_parent_tool(
            run,
            tool,
            activation_id=command.parent_activation_id,
            tool_version=command.expected_parent_tool_version,
            now=now,
        )
        return run, tool

    def load_parent_link(self, child_run_id: str) -> SubagentRunLink | None:
        """利用 child 唯一索引读取持久父关系。"""

        def read(connection: sqlite3.Connection) -> SubagentRunLink | None:
            row = connection.execute(
                "SELECT * FROM subagent_run_links WHERE child_run_id = ?", (child_run_id,)
            ).fetchone()
            return (
                None
                if row is None
                else _decode_row(
                    _subagent_link_from_row, row, path=self.path, operation="load_parent_link"
                )
            )

        return self._read("load_parent_link", read)

    def admit_child_run(self, command: AdmitChildRun) -> SubagentRunLink:
        """在一个 IMMEDIATE transaction 中创建 child 与 link；重入优先复用 link。"""
        with self._lock:
            try:
                with closing(self._connect()) as connection, connection:
                    _execute(connection, "BEGIN IMMEDIATE")
                    link = self._select_subagent_link(
                        connection,
                        command.parent_run_id,
                        command.parent_tool_call_id,
                        operation="admit_child_run",
                    )
                    if link is not None:
                        return link
                    self._require_subagent_parent(
                        connection,
                        command,
                        command.child_create.now,
                        operation="admit_child_run",
                    )
                    child = self._create_run(connection, command.child_create)
                    link = SubagentRunLink.model_construct(
                        parent_run_id=command.parent_run_id,
                        parent_tool_call_id=command.parent_tool_call_id,
                        child_run_id=child.run.run_id,
                        agent_selector=command.agent_selector,
                    )
                    _execute(
                        connection,
                        "INSERT INTO subagent_run_links "
                        "(parent_run_id, parent_tool_call_id, child_run_id, agent_selector) "
                        "VALUES (?, ?, ?, ?)",
                        (
                            link.parent_run_id,
                            link.parent_tool_call_id,
                            link.child_run_id,
                            link.agent_selector,
                        ),
                    )
                    connection.commit()
                    return link
            except sqlite3.IntegrityError as exc:
                raise IrisRunConflictError(
                    "lifecycle SQLite constraint 冲突",
                    path=str(self.path),
                    operation="admit_child_run",
                ) from exc
            except sqlite3.Error as exc:
                raise IrisRunPersistenceError(
                    "lifecycle SQLite transaction 失败",
                    path=str(self.path),
                    operation="admit_child_run",
                ) from exc

    def rebind_subagent_proxy(self, command: RebindSubagentProxy) -> RunCommit:
        """原子绑定 parent proxy 并返回完整 WAITING facts。"""
        return self._mutate("rebind_subagent_proxy", command, self._rebind_subagent_proxy)

    def finalize_subagent_result(self, command: FinalizeSubagentResult) -> RunCommit:
        """原子提交 parent tool，并按需建立 RESUME activation。"""
        return self._mutate("finalize_subagent_result", command, self._finalize_subagent_result)

    def _rebind_subagent_proxy(
        self,
        connection: sqlite3.Connection,
        command: RebindSubagentProxy,
    ) -> RunCommit:
        """复用事务中的 typed parent/child facts，保持 history/usage/cursor 不变。"""
        operation = "rebind_subagent_proxy"
        run, tool = self._require_subagent_parent(
            connection, command, command.now, operation=operation
        )
        link = self._require_subagent_link(
            connection, run.run_id, tool.tool_call_id, operation=operation
        )
        child = self._require_run(connection, link.child_run_id, operation=operation)
        if child.phase is not RunPhase.WAITING:
            raise IrisRunStateError("child 必须 WAITING 才能绑定 proxy")
        child_interaction = self._require_interaction(
            connection, child.pending_interaction_id, operation=operation
        )
        proxy = command.pending_proxy
        validate_proxy_binding(run, tool, link, child, child_interaction, proxy)
        if (
            self._select_interaction(connection, proxy.interaction_id, operation=operation)
            is not None
        ):
            raise IrisRunConflictError("interaction_id 已存在")
        old_proxy: HumanInteraction | None = None
        activation: ActivationRecord | None = None
        if command.parent_activation_id is not None:
            if command.replaced_proxy_interaction_id is not None:
                raise IrisRunStateError("ACTIVE rebind 不能替换 proxy")
            activation = self._require_activation(
                connection, command.parent_activation_id, operation=operation
            )
        else:
            old_proxy = self._require_interaction(
                connection, run.pending_interaction_id, operation=operation
            )
            validate_current_proxy(
                run, tool, link, old_proxy, command.replaced_proxy_interaction_id
            )
            if old_proxy.status is not InteractionStatus.RESOLVED:
                raise IrisRunStateError("只能替换已回答 proxy")
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        rebound = checkpoint.model_copy(update={"sequence": checkpoint.sequence + 1})
        sequence = run.last_event_sequence + 1
        updated = replace_run(
            run,
            phase=RunPhase.WAITING,
            revision=run.revision + 1,
            current_activation_id=None,
            pending_interaction_id=proxy.interaction_id,
            checkpoint_sequence=rebound.sequence,
            last_event_sequence=sequence,
            updated_at=command.now,
        )
        event = _make_event(
            updated,
            RunEventKind.INTERACTION_SUSPENDED,
            command.now,
            sequence=sequence,
            activation_id=command.parent_activation_id,
            step_index=tool.step_index,
            correlation_id=proxy.interaction_id,
        )
        result = project_result(updated, proxy)
        if old_proxy is not None:
            closed = _closed_interaction(old_proxy, command.now, "subagent_rebind")
            self._update_interaction(connection, old_proxy, closed)
        if activation is not None:
            self._update_activation(
                connection,
                activation,
                settle_activation(
                    activation,
                    outcome=ActivationOutcome.SUSPENDED,
                    ended_at=command.now,
                ),
            )
        self._update_run(connection, run, updated, checkpoint.session_revision)
        self._update_checkpoint(connection, checkpoint, rebound, command.now)
        self._insert_interaction(connection, proxy)
        self._update_tool_call(
            connection, tool, tool.model_copy(update={"interaction_id": proxy.interaction_id})
        )
        self._insert_event(connection, event)
        return RunCommit(
            run=updated, checkpoint=rebound, interaction=proxy, events=(event,), result=result
        )

    def _finalize_subagent_result(
        self,
        connection: sqlite3.Connection,
        command: FinalizeSubagentResult,
    ) -> RunCommit:
        """仅在 child terminal 后提交一次工具结果与 parent history。"""
        operation = "finalize_subagent_result"
        run, tool = self._require_subagent_parent(
            connection, command, command.now, operation=operation
        )
        link = self._require_subagent_link(
            connection, run.run_id, tool.tool_call_id, operation=operation
        )
        child = self._require_run(connection, link.child_run_id, operation=operation)
        validate_final_result(command, tool, child)
        session = self._require_history_preconditions(
            connection, run, command.expected_parent_session_revision, operation=operation
        )
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        next_session_revision = session.revision + bool(command.message_delta)
        activation_id = command.parent_activation_id or cast(str, command.resume_activation_id)
        _validate_checkpoint_replacement(
            run,
            checkpoint,
            command.checkpoint,
            activation_id,
            next_session_revision,
            run.usage,
        )
        activation: ActivationRecord | None = None
        closed: HumanInteraction | None = None
        events: list[RunEvent] = []
        if command.parent_activation_id is None:
            proxy = self._require_interaction(
                connection, run.pending_interaction_id, operation=operation
            )
            validate_current_proxy(run, tool, link, proxy, command.proxy_interaction_id)
            validate_final_proxy(proxy, command.now)
            if self._select_activation(connection, activation_id, operation=operation) is not None:
                raise IrisRunConflictError("activation_id 已存在", activation_id=activation_id)
            row = connection.execute(
                "SELECT COALESCE(MAX(ordinal), 0) AS max_ordinal "
                "FROM run_activations WHERE run_id = ?",
                (run.run_id,),
            ).fetchone()
            ordinal = int(row["max_ordinal"]) + 1
            activation = ActivationRecord(
                activation_id=activation_id,
                run_id=run.run_id,
                ordinal=ordinal,
                kind=ActivationKind.RESUME,
                status=ActivationStatus.ACTIVE,
                started_at=command.now,
            )
            closed = _closed_interaction(proxy, command.now, "subagent_finalized")
            events.append(
                _make_event(
                    run,
                    RunEventKind.ACTIVATION_STARTED,
                    command.now,
                    sequence=run.last_event_sequence + 1,
                    activation_id=activation_id,
                )
            )
        updated = replace_run(
            run,
            phase=RunPhase.ACTIVE,
            revision=run.revision + 1,
            current_activation_id=activation_id,
            pending_interaction_id=None,
            usage=commit_tool_usage(run.usage),
            checkpoint_sequence=command.checkpoint.sequence,
            last_event_sequence=run.last_event_sequence + len(events) + 1,
            updated_at=command.now,
        )
        events.append(
            _make_event(
                updated,
                RunEventKind.TOOL_CALL_COMMITTED,
                command.now,
                sequence=updated.last_event_sequence,
                activation_id=activation_id,
                step_index=tool.step_index,
                correlation_id=tool.tool_call_id,
            )
        )
        committed = commit_tool_call(tool, result=command.result, now=command.now)
        if command.message_delta:
            self._update_session(connection, session, command.message_delta, command.now)
        self._update_run(connection, run, updated, next_session_revision)
        self._update_checkpoint(connection, checkpoint, command.checkpoint, command.now)
        self._update_tool_call(connection, tool, committed)
        if closed is not None:
            self._update_interaction(connection, proxy, closed)
        if activation is not None:
            self._insert_activation(connection, activation)
        for event in events:
            self._insert_event(connection, event)
        return RunCommit(
            run=updated,
            session_revision=next_session_revision if command.message_delta else None,
            checkpoint=command.checkpoint,
            interaction=closed,
            events=tuple(events),
        )

    def create_run(self, command: CreateRun) -> RunCommit:
        return self._mutate(
            "create_run",
            command,
            self._create_run,
        )

    def resume_waiting_run(self, command: ResumeWaitingRun) -> RunCommit:
        return self._mutate(
            "resume_waiting_run",
            command,
            self._resume_waiting_run,
        )

    def commit_run_input(self, command: CommitRunInput) -> RunCommit:
        """原子归档输入组与 before_model checkpoint。"""
        return self._mutate("commit_run_input", command, self._commit_run_input)

    def reserve_model_step(self, command: ReserveModelStep) -> ModelStepReservationResult:
        return self._mutate(
            "reserve_model_step",
            command,
            self._reserve_model_step,
        )

    def commit_model_step(self, command: CommitModelStep) -> RunCommit:
        return self._mutate(
            "commit_model_step",
            command,
            self._commit_model_step,
        )

    def record_compaction_usage(self, command: RecordCompactionUsage) -> RunCommit:
        """只累加已返回摘要响应的用量与 run revision。"""
        return self._mutate("record_compaction_usage", command, self._record_compaction_usage)

    def commit_compaction(self, command: CommitCompaction) -> RunCommit:
        """原子替换摘要投影、checkpoint 与对应事件。"""
        return self._mutate("commit_compaction", command, self._commit_compaction)

    def commit_context_projection(self, command: CommitContextProjection) -> RunCommit:
        """原子采用正文增量与相同执行位置的 checkpoint。"""
        return self._mutate("commit_context_projection", command, self._commit_context_projection)

    def claim_tool_call(self, command: ClaimToolCall) -> RunCommit:
        return self._mutate(
            "claim_tool_call",
            command,
            self._claim_tool_call,
        )

    def commit_tool_result(self, command: CommitToolResult) -> RunCommit:
        return self._mutate(
            "commit_tool_result",
            command,
            self._commit_tool_result,
        )

    def suspend_run(self, command: SuspendRun) -> RunCommit:
        return self._mutate(
            "suspend_run",
            command,
            self._suspend_run,
        )

    def resolve_interaction(self, command: ResolveInteraction) -> RunCommit:
        return self._mutate(
            "resolve_interaction",
            command,
            self._resolve_interaction,
        )

    def request_cancellation(self, command: RequestCancellation) -> RunCommit:
        return self._mutate(
            "request_cancellation",
            command,
            self._request_cancellation,
        )

    def finish_run(self, command: FinishRun) -> RunCommit:
        return self._mutate(
            "finish_run",
            command,
            self._finish_run,
        )

    def recover_active_run(self, command: RecoverActiveRun) -> RunCommit:
        return self._mutate(
            "recover_active_run",
            command,
            self._recover_active_run,
        )

    def load_run(self, run_id: str) -> RunRecord | None:
        return self._read(
            "load_run",
            lambda connection: self._select_run(
                connection,
                run_id,
                operation="load_run",
            ),
        )

    def load_run_control(self, run_id: str) -> RunControlSnapshot | None:
        """只读取 session 归属与 activation/cancellation 判断所需的字段。"""

        def read(connection: sqlite3.Connection) -> RunControlSnapshot | None:
            row = connection.execute(
                """SELECT run_id, session_id, phase, run_revision, current_activation_id,
                    cancellation_requested_at, cancellation_reason,
                    last_event_sequence, updated_at
                FROM agent_runs WHERE run_id = ?""",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            return _decode_row(
                _row_to_run_control,
                row,
                path=self.path,
                operation="load_run_control",
            )

        return self._read("load_run_control", read)

    def load_session(self, session_id: str) -> SessionSnapshot:
        """在同一事务取得完整会话原始行，释放锁与事务后解析消息。"""
        metadata, rows = self._read(
            "load_session",
            lambda connection: self._select_session_rows(
                connection,
                session_id,
                operation="load_session",
            ),
        )
        return self._decode_session(session_id, metadata, rows, operation="load_session")

    def load_session_revision(self, session_id: str) -> int:
        """只查询当前 session revision；不存在时返回 0。"""
        operation = "load_session_revision"

        def read(connection: sqlite3.Connection) -> int:
            row = connection.execute(
                "SELECT revision FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                return 0
            return _decode_row(
                lambda value: _SESSION_REVISION_ADAPTER.validate_python(value["revision"]),
                row,
                path=self.path,
                operation=operation,
            )

        return self._read(operation, read)

    def load_session_header(self, session_id: str) -> SessionHeader:
        """只读输入准备所需字段，不查询原文、摘要或发现 JSON。"""
        operation = "load_session_header"

        def read(connection: sqlite3.Connection) -> SessionHeader:
            row = connection.execute(
                "SELECT session_id, revision, message_count, context_window_json "
                "FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return SessionHeader(session_id, 0, 0, None)
            return _decode_row(_row_to_session_header, row, path=self.path, operation=operation)

        return self._read(operation, read)

    def load_run_context(
        self, run_id: str, *, include_tool_discovery: bool
    ) -> SessionContextSnapshot:
        """同一读取快照取得有效后缀和稀疏锚点，释放锁后解码原文。"""
        operation = "load_run_context"

        def read(
            connection: sqlite3.Connection,
        ) -> tuple[
            _SessionMetadata,
            int,
            int | None,
            SessionToolDiscovery | None,
            list[sqlite3.Row],
            dict[int, sqlite3.Row],
        ]:
            run = connection.execute(
                "SELECT session_id, initial_session_message_count FROM agent_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if run is None:
                raise IrisRunNotFoundError("run 不存在", run_id=run_id)
            initial = _decode_row(
                lambda row: _SESSION_REVISION_ADAPTER.validate_python(
                    row["initial_session_message_count"]
                ),
                run,
                path=self.path,
                operation=operation,
            )
            metadata = self._select_session_metadata(
                connection, run["session_id"], operation=operation
            )
            if metadata is None:
                raise IrisRunPersistenceError("run 缺少 session", run_id=run_id)
            fields = "last_ordinary_user_index"
            if include_tool_discovery:
                fields += ", tool_discovery_json"
            state_row = connection.execute(
                f"SELECT {fields} FROM sessions WHERE session_id = ?",
                (metadata.session_id,),
            ).fetchone()
            last_user = _decode_row(
                lambda row: _OPTIONAL_INDEX_ADAPTER.validate_python(
                    row["last_ordinary_user_index"]
                ),
                state_row,
                path=self.path,
                operation=operation,
            )
            discovery = (
                _decode_row(_row_to_tool_discovery, state_row, path=self.path, operation=operation)
                if include_tool_discovery
                else None
            )
            start = metadata.compaction.covered_message_count if metadata.compaction else 0
            rows = connection.execute(
                "SELECT ordinal, message_json FROM session_messages "
                "WHERE session_id = ? AND ordinal > ? AND ordinal <= ? ORDER BY ordinal",
                (metadata.session_id, start, metadata.message_count),
            ).fetchall()
            candidates: set[int] = set()
            if initial < metadata.message_count:
                candidates.add(initial)
                if initial + 1 < metadata.message_count:
                    candidates.add(initial + 1)
                if last_user is not None and initial <= last_user < metadata.message_count:
                    candidates.add(last_user)
            prefix_indices = sorted(index for index in candidates if index < start)
            prefix = {}
            if prefix_indices:
                placeholders = ", ".join("?" for _ in prefix_indices)
                prefix = {
                    row["ordinal"] - 1: row
                    for row in connection.execute(
                        "SELECT ordinal, message_json FROM session_messages "
                        f"WHERE session_id = ? AND ordinal IN ({placeholders}) ORDER BY ordinal",
                        (metadata.session_id, *(index + 1 for index in prefix_indices)),
                    ).fetchall()
                }
            return metadata, initial, last_user, discovery, rows, prefix

        metadata, initial, last_user, discovery, rows, prefix_rows = self._read(operation, read)
        start = metadata.compaction.covered_message_count if metadata.compaction else 0
        tail = tuple(
            decode_session_messages(
                rows,
                expected_count=metadata.message_count - start,
                start_count=start,
                path=self.path,
                operation=operation,
            )
        )
        prefix: dict[int, Msg] = {}

        def message_at(index: int) -> Msg:
            if index >= start:
                return tail[index - start]
            if index not in prefix:
                try:
                    row = prefix_rows[index]
                except KeyError as exc:
                    raise IrisRunPersistenceError(
                        "session 保护消息缺失",
                        path=str(self.path),
                        operation=operation,
                    ) from exc
                prefix[index] = decode_session_message(row, path=self.path, operation=operation)
            return prefix[index]

        protected = protected_run_indices(
            initial,
            metadata.message_count,
            message_at(initial) if initial < metadata.message_count else None,
            last_user,
        )
        return SessionContextSnapshot(
            header=SessionHeader(
                metadata.session_id,
                metadata.revision,
                metadata.message_count,
                metadata.context_window,
            ),
            compaction=metadata.compaction,
            raw_tail=tail,
            protected_indices=protected,
            protected_prefix_messages=tuple(
                (index, message_at(index)) for index in protected if index < start
            ),
            tool_discovery=discovery,
        )

    def read_session_messages(
        self, session_id: str, *, start: int, limit: int
    ) -> SessionMessagePage:
        """在一次快照中只读有限消息行，释放事务后解码。"""
        if start < 0 or limit <= 0:
            raise IrisRunStateError("消息分页要求 start >= 0 且 limit > 0")
        operation = "read_session_messages"

        def read(connection: sqlite3.Connection) -> tuple[int, list[sqlite3.Row]]:
            metadata = self._select_session_metadata(connection, session_id, operation=operation)
            total = metadata.message_count if metadata is not None else 0
            rows = connection.execute(
                """SELECT ordinal, message_json FROM session_messages
                WHERE session_id = ? AND ordinal > ? ORDER BY ordinal LIMIT ?""",
                (session_id, start, limit),
            ).fetchall()
            return total, rows

        total, rows = self._read(operation, read)
        count = min(limit, max(0, total - start))
        messages = decode_session_messages(
            rows, expected_count=count, start_count=start, path=self.path, operation=operation
        )
        end = start + count
        return SessionMessagePage(
            items=tuple(enumerate(messages, start=start)),
            next_index=end if end < total else None,
            total_count=total,
        )

    def load_run_message_slice(
        self, run_id: str, after_count: int = 0, *, limit: int = 128
    ) -> RunMessageSlice:
        """在同一事务中读取 run 边界和有界消息行，释放锁后解码消息。"""
        operation = "load_run_message_slice"

        def read(connection: sqlite3.Connection) -> tuple[RunRecord, int, int, list[sqlite3.Row]]:
            run = self._require_run(connection, run_id, operation=operation)
            metadata = self._select_session_metadata(
                connection, run.session_id, operation=operation
            )
            if metadata is None:
                raise IrisRunPersistenceError(
                    "run 对应的 session 不存在", run_id=run_id, session_id=run.session_id
                )
            start, end = run_message_slice_bounds(
                run,
                session_message_count=metadata.message_count,
                after_count=after_count,
                limit=limit,
            )
            rows = connection.execute(
                """SELECT ordinal, message_json FROM session_messages
                WHERE session_id = ? AND ordinal > ? AND ordinal <= ? ORDER BY ordinal""",
                (run.session_id, start, end),
            ).fetchall()
            return run, start, end, rows

        run, start, end, rows = self._read(operation, read)
        messages = decode_session_messages(
            rows,
            expected_count=end - start,
            start_count=start,
            path=self.path,
            operation=operation,
        )
        return RunMessageSlice(
            source_id=self.source_id,
            run_id=run.run_id,
            session_id=run.session_id,
            initial_message_count=run.initial_session_message_count,
            start_message_count=start,
            end_message_count=end,
            terminal_message_count=run.terminal_session_message_count,
            outcome=run.stop_reason,
            messages=tuple(messages),
        )

    def list_sessions(self, *, after: SessionCursor | None = None, limit: int = 50) -> SessionPage:
        """在一条有限 SQL 查询中读取根会话及最新 Run。"""
        if limit <= 0:
            raise IrisRunStateError("limit 必须大于 0", limit=limit)

        def read(connection: sqlite3.Connection) -> SessionPage:
            query = """SELECT s.session_id, s.revision, s.message_count,
                lane.run_id AS current_run_id, latest.run_id AS latest_run_id,
                latest.created_at AS latest_run_at, s.forked_from_run_id
                FROM sessions s
                LEFT JOIN session_run_lanes lane ON lane.session_id = s.session_id
                LEFT JOIN agent_runs latest ON latest.run_id = (
                    SELECT r.run_id FROM agent_runs r WHERE r.session_id = s.session_id
                    ORDER BY r.created_at DESC, r.run_id DESC LIMIT 1
                )
                WHERE NOT EXISTS (
                    SELECT 1 FROM subagent_run_links link
                    JOIN agent_runs child ON child.run_id = link.child_run_id
                    WHERE child.session_id = s.session_id
                )"""
            parameters: tuple[object, ...] = ()
            if after is not None:
                query += " AND (COALESCE(latest.created_at, ''), s.session_id) < (?, ?)"
                parameters += (
                    after.latest_run_at.isoformat() if after.latest_run_at else "",
                    after.session_id,
                )
            query += " ORDER BY latest.created_at DESC, s.session_id DESC LIMIT ?"
            rows = connection.execute(query, (*parameters, limit + 1))
            items = [
                _decode_row(
                    _session_summary_from_row, row, path=self.path, operation="list_sessions"
                )
                for row in rows
            ]
            return session_page(items, limit)

        return self._read("list_sessions", read)

    def list_runs(
        self, session_id: str, *, after: RunCursor | None = None, limit: int = 50
    ) -> RunPage:
        """在 SQL 中按身份与游标筛选全部 phase，再限制读取条数。"""
        if limit <= 0:
            raise IrisRunStateError("limit 必须大于 0", limit=limit)

        def read(connection: sqlite3.Connection) -> RunPage:
            query = "SELECT * FROM agent_runs WHERE session_id = ?"
            parameters: tuple[object, ...] = (session_id,)
            if after is not None:
                query += " AND (created_at, run_id) > (?, ?)"
                parameters += (after.created_at.isoformat(), after.run_id)
            query += " ORDER BY created_at, run_id LIMIT ?"
            rows = connection.execute(query, (*parameters, limit + 1))
            items = [
                snapshot_run(_decode_row(_row_to_run, row, path=self.path, operation="list_runs"))
                for row in rows
            ]
            return run_page(items, limit)

        return self._read("list_runs", read)

    def list_child_runs(
        self, parent_run_id: str, *, after: RunCursor | None = None, limit: int = 50
    ) -> ChildRunPage:
        """分页读取直接 child 的原身份与 admission selector。"""
        if limit <= 0:
            raise IrisRunStateError("limit 必须大于 0", limit=limit)

        def read(connection: sqlite3.Connection) -> ChildRunPage:
            query = """SELECT r.*, link.parent_run_id, link.parent_tool_call_id,
                link.agent_selector FROM subagent_run_links link
                JOIN agent_runs r ON r.run_id = link.child_run_id
                WHERE link.parent_run_id = ?"""
            parameters: tuple[object, ...] = (parent_run_id,)
            if after is not None:
                query += " AND (r.created_at, r.run_id) > (?, ?)"
                parameters += (after.created_at.isoformat(), after.run_id)
            query += " ORDER BY r.created_at, r.run_id LIMIT ?"
            rows = connection.execute(query, (*parameters, limit + 1))
            items = [
                ChildRunSummary(
                    snapshot_run(
                        _decode_row(_row_to_run, row, path=self.path, operation="list_child_runs")
                    ),
                    row["parent_run_id"],
                    row["parent_tool_call_id"],
                    row["agent_selector"],
                )
                for row in rows
            ]
            return child_run_page(items, limit)

        return self._read("list_child_runs", read)

    def list_fork_points(
        self,
        session_id: str,
        *,
        after: ForkPointCursor | None = None,
        limit: int = 50,
    ) -> ForkPointPage:
        """按创建时间和 run ID 升序分页读取顶层终态分支点。"""
        if limit <= 0:
            raise IrisRunStateError("limit 必须大于 0", limit=limit)
        operation = "list_fork_points"

        def read(connection: sqlite3.Connection) -> ForkPointPage:
            query = """SELECT candidate.* FROM agent_runs AS candidate
            WHERE candidate.session_id = ? AND candidate.phase = 'terminal'
              AND NOT EXISTS (
                  SELECT 1 FROM subagent_run_links AS link
                  WHERE link.child_run_id = candidate.run_id
              )"""
            parameters: tuple[object, ...] = (session_id,)
            if after is not None:
                query += " AND (candidate.created_at, candidate.run_id) > (?, ?)"
                parameters += (after.created_at.isoformat(), after.run_id)
            query += " ORDER BY candidate.created_at, candidate.run_id LIMIT ?"
            parameters += (limit + 1,)
            points = [
                project_fork_point(
                    _decode_row(_row_to_run, row, path=self.path, operation=operation)
                )
                for row in connection.execute(query, parameters)
            ]
            return build_fork_point_page(points, limit=limit)

        return self._read(operation, read)

    def load_session_at_run(self, source_run_id: str) -> RunHistorySnapshot:
        """在同一只读事务中读取来源资格与终态消息前缀。"""
        operation = "load_session_at_run"

        def read(connection: sqlite3.Connection) -> RunHistorySnapshot:
            run = self._require_fork_source(connection, source_run_id, operation=operation)
            point = project_fork_point(run)
            rows = connection.execute(
                """SELECT ordinal, message_json FROM session_messages
                WHERE session_id = ? AND ordinal <= ? ORDER BY ordinal""",
                (run.session_id, point.message_count),
            ).fetchall()
            messages = decode_session_messages(
                rows,
                expected_count=point.message_count,
                path=self.path,
                operation=operation,
            )
            return RunHistorySnapshot(point=point, messages=tuple(messages))

        return self._read(operation, read)

    def fork_session(self, command: ForkSession) -> SessionSnapshot:
        """在同一事务中复制来源前缀并创建 revision 为 0 的独立会话。"""
        operation = "fork_session"
        with self._lock:
            try:
                with closing(self._connect()) as connection, connection:
                    _execute(connection, "BEGIN IMMEDIATE")
                    run = self._require_fork_source(
                        connection, command.source_run_id, operation=operation
                    )
                    point = project_fork_point(run)
                    try:
                        _execute(
                            connection,
                            """INSERT INTO sessions(
                                session_id, revision, message_count, updated_at,
                                forked_from_run_id, compaction_json
                            ) VALUES (?, 0, ?, ?, ?, ?)""",
                            (
                                command.target_session_id,
                                point.message_count,
                                command.now.isoformat(),
                                run.run_id,
                                (
                                    _dump_json(run.terminal_compaction)
                                    if run.terminal_compaction is not None
                                    else None
                                ),
                            ),
                        )
                    except sqlite3.IntegrityError as exc:
                        if exc.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY:
                            raise
                        raise IrisRunConflictError(
                            "目标 session 已存在", session_id=command.target_session_id
                        ) from exc
                    _execute(
                        connection,
                        """INSERT INTO session_messages(session_id, ordinal, message_json)
                        SELECT ?, ordinal, message_json FROM session_messages
                        WHERE session_id = ? AND ordinal <= ?""",
                        (command.target_session_id, run.session_id, point.message_count),
                    )
                    branch = self._select_session(
                        connection, command.target_session_id, operation=operation
                    )
                    read_state = advance_session_read_state(SessionReadState(), 0, branch.messages)
                    _execute(
                        connection,
                        "UPDATE sessions SET tool_discovery_json = ?, last_ordinary_user_index = ? "
                        "WHERE session_id = ?",
                        (
                            _dump_json(read_state.tool_discovery),
                            read_state.last_ordinary_user_index,
                            command.target_session_id,
                        ),
                    )
                    connection.commit()
                    return branch
            except sqlite3.Error as exc:
                raise IrisRunPersistenceError(
                    "lifecycle SQLite fork transaction 失败",
                    path=str(self.path),
                    operation=operation,
                ) from exc

    def _require_fork_source(
        self,
        connection: sqlite3.Connection,
        source_run_id: str,
        *,
        operation: str,
    ) -> RunRecord:
        """读取来源 run，并在当前事务内检查终态与顶层归属。"""
        run = self._require_run(connection, source_run_id, operation=operation)
        child = connection.execute(
            "SELECT 1 FROM subagent_run_links WHERE child_run_id = ?", (source_run_id,)
        ).fetchone()
        validate_fork_source(run, is_child=child is not None)
        return run

    def load_session_lane(self, session_id: str) -> str | None:
        def read(connection: sqlite3.Connection) -> str | None:
            row = connection.execute(
                "SELECT run_id FROM session_run_lanes WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return None if row is None else str(row["run_id"])

        return self._read("load_session_lane", read)

    def load_interaction(self, interaction_id: str) -> HumanInteraction | None:
        return self._read(
            "load_interaction",
            lambda connection: self._select_interaction(
                connection,
                interaction_id,
                operation="load_interaction",
            ),
        )

    def load_checkpoint(self, run_id: str) -> RunCheckpoint | None:
        return self._read(
            "load_checkpoint",
            lambda connection: self._select_checkpoint(
                connection,
                run_id,
                operation="load_checkpoint",
            ),
        )

    def load_tool_call(
        self,
        run_id: str,
        tool_call_id: str,
    ) -> RunToolCallRecord | None:
        """使用现有 composite primary key 读取 exact tool call。"""
        return self._read(
            "load_tool_call",
            lambda connection: self._select_tool_call(
                connection,
                run_id,
                tool_call_id,
                operation="load_tool_call",
            ),
        )

    def list_tool_calls(
        self, run_id: str, *, step_index: int | None = None
    ) -> list[RunToolCallRecord]:
        """按 step/ordinal 读取工具事实，可在同一连接中限定一个模型步。"""

        def read(connection: sqlite3.Connection) -> list[RunToolCallRecord]:
            if self._select_run(connection, run_id, operation="list_tool_calls") is None:
                raise IrisRunNotFoundError("run 不存在", run_id=run_id)
            query = "SELECT * FROM run_tool_calls WHERE run_id = ?"
            parameters: tuple[object, ...] = (run_id,)
            if step_index is not None:
                query += " AND step_index = ?"
                parameters += (step_index,)
            query += " ORDER BY step_index, ordinal"
            return [
                _decode_row(
                    _row_to_tool_call,
                    row,
                    path=self.path,
                    operation="list_tool_calls",
                )
                for row in connection.execute(query, parameters)
            ]

        return self._read("list_tool_calls", read)

    def load_result(self, run_id: str) -> RunResult | None:
        def read(connection: sqlite3.Connection) -> RunResult | None:
            run = self._select_run(connection, run_id, operation="load_result")
            if run is None or run.phase is RunPhase.ACTIVE:
                return None
            interaction = (
                self._select_interaction(
                    connection,
                    run.pending_interaction_id,
                    operation="load_result",
                )
                if run.phase is RunPhase.WAITING
                else None
            )
            return _project_durable_result(
                run,
                interaction,
                path=self.path,
                operation="load_result",
            )

        return self._read("load_result", read)

    def list_events(
        self,
        run_id: str,
        after_sequence: int = 0,
        *,
        limit: int | None = None,
    ) -> list[RunEvent]:
        """按 sequence 返回游标后的 durable events，可在 SQL 层限制条数。"""
        if after_sequence < 0:
            raise IrisRunStateError("after_sequence 不能小于 0", after_sequence=after_sequence)
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
        ):
            raise IrisRunStateError("limit 必须是正整数", limit=limit)

        def read(connection: sqlite3.Connection) -> list[RunEvent]:
            if self._select_run(connection, run_id, operation="list_events") is None:
                raise IrisRunNotFoundError("run 不存在", run_id=run_id)
            if limit is None:
                rows = connection.execute(
                    """SELECT * FROM run_events
                    WHERE run_id = ? AND sequence > ?
                    ORDER BY sequence""",
                    (run_id, after_sequence),
                )
            else:
                rows = connection.execute(
                    """SELECT * FROM run_events
                    WHERE run_id = ? AND sequence > ?
                    ORDER BY sequence
                    LIMIT ?""",
                    (run_id, after_sequence, limit),
                )
            return [
                _decode_row(
                    _row_to_event,
                    row,
                    path=self.path,
                    operation="list_events",
                )
                for row in rows
            ]

        return self._read("list_events", read)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _mutate(
        self,
        operation: str,
        command: _CommandT,
        handler: Callable[[sqlite3.Connection, _CommandT], _MutationT],
    ) -> _MutationT:
        with self._lock:
            try:
                with closing(self._connect()) as connection, connection:
                    _execute(connection, "BEGIN IMMEDIATE")
                    commit = handler(connection, deepcopy(command))
                    connection.commit()
                    return deepcopy(commit)
            except (IrisRunConflictError, IrisRunPersistenceError):
                raise
            except sqlite3.IntegrityError as exc:
                raise IrisRunConflictError(
                    "lifecycle SQLite constraint 冲突",
                    path=str(self.path),
                    operation=operation,
                ) from exc
            except sqlite3.Error as exc:
                raise IrisRunPersistenceError(
                    "lifecycle SQLite transaction 失败",
                    path=str(self.path),
                    operation=operation,
                ) from exc

    def _require_run(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        *,
        operation: str,
    ) -> RunRecord:
        """读取目标 run，不存在时抛出领域 not-found。"""
        run = self._select_run(connection, run_id, operation=operation)
        if run is None:
            raise IrisRunNotFoundError("run 不存在", run_id=run_id)
        return run

    def _require_checkpoint(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        *,
        operation: str,
    ) -> RunCheckpoint:
        """读取 current checkpoint，不存在时抛出 state error。"""
        checkpoint = self._select_checkpoint(connection, run_id, operation=operation)
        if checkpoint is None:
            raise IrisRunStateError("run 不存在 current checkpoint", run_id=run_id)
        return checkpoint

    def _require_activation(
        self,
        connection: sqlite3.Connection,
        activation_id: str | None,
        *,
        operation: str,
    ) -> ActivationRecord:
        """读取 exact activation fence。"""
        activation = self._select_activation(connection, activation_id, operation=operation)
        if activation is None:
            raise IrisRunConflictError(
                "activation 不存在或 fence 已变化",
                activation_id=activation_id,
            )
        return activation

    def _require_interaction(
        self,
        connection: sqlite3.Connection,
        interaction_id: str | None,
        *,
        operation: str,
    ) -> HumanInteraction:
        """读取 exact interaction，不存在时保留领域 conflict 语义。"""
        interaction = self._select_interaction(
            connection,
            interaction_id,
            operation=operation,
        )
        if interaction is None:
            raise IrisRunConflictError(
                "interaction 不存在或已变化",
                interaction_id=interaction_id,
            )
        return interaction

    def _require_tool_call(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        tool_call_id: str,
        *,
        operation: str,
    ) -> RunToolCallRecord:
        """读取 exact tool call，不存在时抛出领域 not-found。"""
        tool_call = self._select_tool_call(
            connection,
            run_id,
            tool_call_id,
            operation=operation,
        )
        if tool_call is None:
            raise IrisRunNotFoundError(
                "tool call 不存在",
                run_id=run_id,
                tool_call_id=tool_call_id,
            )
        return tool_call

    @staticmethod
    def _require_revision(run: RunRecord, expected: int) -> None:
        """校验 run revision CAS。"""
        if run.revision != expected:
            raise IrisRunConflictError(
                "run revision 已变化",
                run_id=run.run_id,
                expected=expected,
                actual=run.revision,
            )

    def _require_lane(
        self,
        connection: sqlite3.Connection,
        run: RunRecord,
    ) -> None:
        """校验 session lane 仍由目标 run 持有。"""
        row = connection.execute(
            "SELECT run_id FROM session_run_lanes WHERE session_id = ?",
            (run.session_id,),
        ).fetchone()
        if row is None or row["run_id"] != run.run_id:
            raise IrisRunConflictError("session lane owner 已变化", run_id=run.run_id)

    def _require_active(
        self,
        connection: sqlite3.Connection,
        command: _ActiveCommand,
        *,
        operation: str,
    ) -> RunRecord:
        """校验 active run、revision、activation fence 与 lane。"""
        run = self._require_run(connection, command.run_id, operation=operation)
        self._require_revision(run, command.expected_run_revision)
        if run.phase is RunPhase.TERMINAL:
            raise IrisRunStateError("terminal run 不接受进一步 mutation", run_id=run.run_id)
        if run.phase is not RunPhase.ACTIVE:
            raise IrisRunStateError("command 要求 active run", run_id=run.run_id)
        if run.current_activation_id != command.activation_id:
            raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)
        self._require_lane(connection, run)
        return run

    def _require_history_preconditions(
        self,
        connection: sqlite3.Connection,
        run: RunRecord,
        expected_session_revision: int,
        *,
        operation: str,
    ) -> _SessionMetadata:
        """只读 metadata 校验 session history revision。"""
        session = self._select_session_metadata(
            connection,
            run.session_id,
            operation=operation,
        )
        if session is None:
            session = _SessionMetadata(
                session_id=run.session_id,
                revision=0,
                message_count=0,
                updated_at=None,
            )
        if session.revision != expected_session_revision:
            raise IrisRunConflictError(
                "session revision 已变化",
                session_id=run.session_id,
                expected=expected_session_revision,
                actual=session.revision,
            )
        return session

    def _select_result(
        self,
        connection: sqlite3.Connection,
        run: RunRecord,
        *,
        operation: str,
    ) -> RunResult | None:
        """从当前连接读取并投影目标 run 的 durable result。"""
        if run.phase is RunPhase.ACTIVE:
            return None
        interaction = (
            self._select_interaction(
                connection,
                run.pending_interaction_id,
                operation=operation,
            )
            if run.phase is RunPhase.WAITING
            else None
        )
        return _project_durable_result(
            run,
            interaction,
            path=self.path,
            operation=operation,
        )

    def _resume_waiting_run(
        self,
        connection: sqlite3.Connection,
        command: ResumeWaitingRun,
    ) -> RunCommit:
        """从 resolved waiting run 增量建立新的 active fence。"""
        operation = "resume_waiting_run"
        run = self._require_run(connection, command.run_id, operation=operation)
        self._require_revision(run, command.expected_run_revision)
        if run.phase is not RunPhase.WAITING:
            raise IrisRunStateError("只有 waiting run 可以开始新 activation", run_id=run.run_id)
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        if checkpoint.sequence != command.expected_checkpoint_sequence:
            raise IrisRunConflictError("checkpoint sequence 已变化", run_id=run.run_id)
        if (
            self._select_activation(
                connection,
                command.new_activation_id,
                operation=operation,
            )
            is not None
        ):
            raise IrisRunConflictError(
                "activation_id 已存在",
                activation_id=command.new_activation_id,
            )
        interaction = self._require_interaction(
            connection,
            run.pending_interaction_id,
            operation=operation,
        )
        if interaction.status is not InteractionStatus.RESOLVED:
            raise IrisRunStateError(
                "interaction 尚未 resolved",
                interaction_id=interaction.interaction_id,
            )
        self._require_lane(connection, run)

        row = connection.execute(
            """SELECT COALESCE(MAX(ordinal), 0) AS max_ordinal
            FROM run_activations WHERE run_id = ?""",
            (run.run_id,),
        ).fetchone()
        ordinal = int(row["max_ordinal"]) + 1
        activation = ActivationRecord(
            activation_id=command.new_activation_id,
            run_id=run.run_id,
            ordinal=ordinal,
            kind=command.kind,
            status=ActivationStatus.ACTIVE,
            started_at=command.now,
        )
        rebound = checkpoint.model_copy(
            update={
                "sequence": checkpoint.sequence + 1,
                "activation_id": activation.activation_id,
            }
        )
        closed = interaction.model_copy(
            deep=True,
            update={
                "status": InteractionStatus.CLOSED,
                "version": interaction.version + 1,
                "closed_at": command.now,
                "close_reason": "resumed",
            },
        )
        event_sequence = run.last_event_sequence + 1
        updated = _replace_run(
            run,
            phase=RunPhase.ACTIVE,
            revision=run.revision + 1,
            current_activation_id=activation.activation_id,
            pending_interaction_id=None,
            checkpoint_sequence=rebound.sequence,
            last_event_sequence=event_sequence,
            updated_at=command.now,
        )
        event = _make_event(
            updated,
            RunEventKind.ACTIVATION_STARTED,
            command.now,
            sequence=event_sequence,
            activation_id=activation.activation_id,
        )
        self._touch_session(
            connection,
            run.session_id,
            checkpoint.session_revision,
            command.now,
        )
        self._insert_activation(connection, activation)
        self._update_run(connection, run, updated, checkpoint.session_revision)
        self._update_checkpoint(connection, checkpoint, rebound, command.now)
        self._update_interaction(connection, interaction, closed)
        self._insert_event(connection, event)
        return RunCommit(
            run=updated,
            checkpoint=rebound,
            interaction=closed,
            events=(event,),
        )

    def _reserve_model_step(
        self,
        connection: sqlite3.Connection,
        command: ReserveModelStep,
    ) -> ModelStepReservationResult:
        """预留模型步，或不修改 aggregate 地返回预算拒绝。"""
        operation = "reserve_model_step"
        run = self._require_active(connection, command, operation=operation)
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        if run.usage.model_steps_reserved >= run.options.limits.max_model_steps:
            return ModelStepReservationResult(
                granted=False, commit=RunCommit(run=run, checkpoint=checkpoint)
            )

        usage = reserve_model_step(run.usage)
        updated_checkpoint = checkpoint.model_copy(
            update={"model_steps_reserved": usage.model_steps_reserved}
        )
        sequence = run.last_event_sequence + 1
        updated = _replace_run(
            run,
            revision=run.revision + 1,
            usage=usage,
            last_event_sequence=sequence,
            updated_at=command.now,
        )
        event = _make_event(
            updated,
            RunEventKind.MODEL_STEP_RESERVED,
            command.now,
            sequence=sequence,
            activation_id=command.activation_id,
            step_index=usage.model_steps_reserved - 1,
        )
        self._touch_session(
            connection,
            run.session_id,
            checkpoint.session_revision,
            command.now,
        )
        self._update_run(connection, run, updated, checkpoint.session_revision)
        self._update_checkpoint(connection, checkpoint, updated_checkpoint, command.now)
        self._insert_event(connection, event)
        return ModelStepReservationResult(
            granted=True,
            commit=RunCommit(run=updated, checkpoint=updated_checkpoint, events=(event,)),
        )

    def _record_compaction_usage(
        self,
        connection: sqlite3.Connection,
        command: RecordCompactionUsage,
    ) -> RunCommit:
        """保留主调用计数、会话与 checkpoint，只累加摘要用量。"""
        operation = "record_compaction_usage"
        run = self._require_active(connection, command, operation=operation)
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        updated = _replace_run(
            run,
            revision=run.revision + 1,
            usage=add_compaction_usage(run.usage, command.usage),
            updated_at=command.now,
        )
        self._update_run(connection, run, updated, checkpoint.session_revision)
        return RunCommit(run=updated, checkpoint=checkpoint, events=())

    def _commit_context_projection(
        self, connection: sqlite3.Connection, command: CommitContextProjection
    ) -> RunCommit:
        """复用窗口 JSON 与既有 CAS，正文采用不产生额外运行事件。"""
        operation = "commit_context_projection"
        run = self._require_active(connection, command, operation=operation)
        session = self._require_history_preconditions(
            connection, run, command.expected_session_revision, operation=operation
        )
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        validate_context_commit(run, checkpoint, command.checkpoint)
        revision = session.revision + 1
        _validate_checkpoint_replacement(
            run, checkpoint, command.checkpoint, command.activation_id, revision, run.usage
        )
        window = append_result_projections(
            cast(SessionContextWindow, session.context_window), command.additions
        )
        updated = _replace_run(
            run,
            revision=run.revision + 1,
            checkpoint_sequence=command.checkpoint.sequence,
            updated_at=command.now,
        )
        changed = _execute(
            connection,
            "UPDATE sessions SET revision = ?, context_window_json = ?, updated_at = ? "
            "WHERE session_id = ? AND revision = ?",
            (
                revision,
                _dump_json(window),
                command.now.isoformat(),
                session.session_id,
                session.revision,
            ),
        )
        if changed.rowcount != 1:
            raise IrisRunConflictError("session revision 已变化", session_id=session.session_id)
        self._update_run(connection, run, updated, revision)
        self._update_checkpoint(connection, checkpoint, command.checkpoint, command.now)
        return RunCommit(run=updated, session_revision=revision, checkpoint=command.checkpoint)

    def _commit_compaction(
        self,
        connection: sqlite3.Connection,
        command: CommitCompaction,
    ) -> RunCommit:
        """在已预留主步骤的模型边界提交完整摘要投影。"""
        operation = "commit_compaction"
        run = self._require_active(connection, command, operation=operation)
        session = self._require_history_preconditions(
            connection, run, command.expected_session_revision, operation=operation
        )
        current_checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        validate_compaction_commit(
            run,
            current_checkpoint,
            command,
            session_message_count=session.message_count,
            previous_compaction=session.compaction,
        )
        next_revision = session.revision + 1
        _validate_checkpoint_replacement(
            run,
            current_checkpoint,
            command.checkpoint,
            command.activation_id,
            next_revision,
            run.usage,
        )
        sequence = run.last_event_sequence + 1
        updated = _replace_run(
            run,
            revision=run.revision + 1,
            checkpoint_sequence=command.checkpoint.sequence,
            last_event_sequence=sequence,
            updated_at=command.now,
        )
        event = _make_event(
            updated,
            RunEventKind.CONTEXT_COMPACTED,
            command.now,
            sequence=sequence,
            activation_id=command.activation_id,
            payload={
                "covered_message_count": command.compaction.covered_message_count,
                "before_input_tokens": command.before_input_tokens,
                "after_input_tokens": command.after_input_tokens,
            },
        )
        cursor = _execute(
            connection,
            """UPDATE sessions SET revision = ?, compaction_json = ?, context_window_json = ?,
            updated_at = ?
            WHERE session_id = ? AND revision = ?""",
            (
                next_revision,
                _dump_json(command.compaction),
                _dump_json(command.context_window),
                command.now.isoformat(),
                session.session_id,
                session.revision,
            ),
        )
        if cursor.rowcount != 1:
            raise IrisRunConflictError("session revision 已变化", session_id=session.session_id)
        self._update_run(connection, run, updated, next_revision)
        self._update_checkpoint(connection, current_checkpoint, command.checkpoint, command.now)
        self._insert_event(connection, event)
        return RunCommit(
            run=updated,
            session_revision=next_revision,
            checkpoint=command.checkpoint,
            events=(event,),
        )

    def _commit_run_input(
        self,
        connection: sqlite3.Connection,
        command: CommitRunInput,
    ) -> RunCommit:
        """在同一事务推进输入历史和 cursor，不建立模型 reservation。"""
        operation = "commit_run_input"
        run = self._require_active(connection, command, operation=operation)
        session = self._require_history_preconditions(
            connection, run, command.expected_session_revision, operation=operation
        )
        current_checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        validate_run_input_transition(current_checkpoint, command.checkpoint)
        validate_context_window_initialization(
            session.context_window, command.initial_context_window
        )
        changes_session = bool(command.message_delta or command.initial_context_window is not None)
        next_revision = session.revision + changes_session
        _validate_checkpoint_replacement(
            run,
            current_checkpoint,
            command.checkpoint,
            command.activation_id,
            next_revision,
            run.usage,
        )
        updated = _replace_run(
            run,
            revision=run.revision + 1,
            checkpoint_sequence=command.checkpoint.sequence,
            updated_at=command.now,
        )
        if changes_session:
            self._update_session(
                connection,
                session,
                command.message_delta,
                command.now,
                initial_context_window=command.initial_context_window,
            )
        self._update_run(connection, run, updated, next_revision)
        self._update_checkpoint(connection, current_checkpoint, command.checkpoint, command.now)
        return RunCommit(
            run=updated,
            session_revision=next_revision if changes_session else None,
            checkpoint=command.checkpoint,
        )

    def _commit_model_step(
        self,
        connection: sqlite3.Connection,
        command: CommitModelStep,
    ) -> RunCommit:
        """增量提交模型响应、history、tool intents 与 checkpoint。"""
        operation = "commit_model_step"
        run = self._require_active(connection, command, operation=operation)
        session = self._require_history_preconditions(
            connection,
            run,
            command.expected_session_revision,
            operation=operation,
        )
        current_checkpoint = self._require_checkpoint(
            connection,
            run.run_id,
            operation=operation,
        )
        next_session_revision = session.revision + bool(command.message_delta)
        _validate_checkpoint_replacement(
            run,
            current_checkpoint,
            command.checkpoint,
            command.activation_id,
            next_session_revision,
            command.usage,
        )
        if command.usage.model_steps_reserved != run.usage.model_steps_reserved:
            raise IrisRunConflictError("model-step reserved counter 已变化", run_id=run.run_id)
        if command.usage.model_steps_committed != run.usage.model_steps_committed + 1:
            raise IrisRunStateError("model-step commit 必须恰好推进一个 committed counter")
        prepared = self._validate_prepared_calls(
            connection,
            run,
            command.prepared_tool_calls,
            operation=operation,
        )
        sequence = run.last_event_sequence + 1
        updated = _replace_run(
            run,
            revision=run.revision + 1,
            usage=command.usage,
            assistant_message=command.assistant_message,
            checkpoint_sequence=command.checkpoint.sequence,
            last_event_sequence=sequence,
            updated_at=command.now,
        )
        event = _make_event(
            updated,
            RunEventKind.MODEL_STEP_COMMITTED,
            command.now,
            sequence=sequence,
            activation_id=command.activation_id,
            step_index=command.usage.model_steps_committed - 1,
        )
        committed_session_revision: int | None = None
        if command.message_delta:
            committed_session_revision = self._update_session(
                connection,
                session,
                command.message_delta,
                command.now,
            )
        else:
            self._touch_session(
                connection,
                session.session_id,
                session.revision,
                command.now,
            )
        self._update_run(connection, run, updated, next_session_revision)
        self._update_checkpoint(
            connection,
            current_checkpoint,
            command.checkpoint,
            command.now,
        )
        for tool_call in prepared:
            self._insert_tool_call(connection, tool_call)
        self._insert_event(connection, event)
        return RunCommit(
            run=updated,
            session_revision=committed_session_revision,
            checkpoint=command.checkpoint,
            events=(event,),
        )

    def _claim_tool_call(
        self,
        connection: sqlite3.Connection,
        command: ClaimToolCall,
    ) -> RunCommit:
        """将一条 prepared tool call 增量转为 claimed。"""
        operation = "claim_tool_call"
        run = self._require_active(connection, command, operation=operation)
        tool_call = self._require_tool_call(
            connection,
            run.run_id,
            command.tool_call_id,
            operation=operation,
        )
        if tool_call.version != command.expected_tool_version:
            raise IrisRunConflictError(
                "tool call version 已变化",
                tool_call_id=command.tool_call_id,
            )
        if tool_call.fingerprint != command.fingerprint:
            raise IrisRunConflictError(
                "tool call fingerprint 不匹配",
                tool_call_id=command.tool_call_id,
            )
        if tool_call.phase is not ToolCallPhase.PREPARED:
            raise IrisRunStateError("只有 prepared tool call 可以 claim")
        if run.cancellation_requested_at is not None:
            raise IrisRunStateError("已请求取消的 run 不接受新的 tool call claim")
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        claimed = claim_tool_call(
            tool_call,
            activation_id=command.activation_id,
            now=command.now,
        )
        sequence = run.last_event_sequence + 1
        updated = _replace_run(
            run,
            revision=run.revision + 1,
            last_event_sequence=sequence,
            updated_at=command.now,
        )
        event = _make_event(
            updated,
            RunEventKind.TOOL_CALL_CLAIMED,
            command.now,
            sequence=sequence,
            activation_id=command.activation_id,
            step_index=tool_call.step_index,
            correlation_id=tool_call.tool_call_id,
        )
        self._touch_session(
            connection,
            run.session_id,
            checkpoint.session_revision,
            command.now,
        )
        self._update_run(connection, run, updated, checkpoint.session_revision)
        self._update_tool_call(connection, tool_call, claimed)
        self._insert_event(connection, event)
        return RunCommit(
            run=updated,
            checkpoint=checkpoint,
            events=(event,),
        )

    def _commit_tool_result(
        self,
        connection: sqlite3.Connection,
        command: CommitToolResult,
    ) -> RunCommit:
        """增量提交精确工具结果、history 与 checkpoint。"""
        operation = "commit_tool_result"
        run = self._require_active(connection, command, operation=operation)
        session = self._require_history_preconditions(
            connection,
            run,
            command.expected_session_revision,
            operation=operation,
        )
        tool_call = self._require_tool_call(
            connection,
            run.run_id,
            command.tool_call_id,
            operation=operation,
        )
        if tool_call.version != command.expected_tool_version:
            raise IrisRunConflictError(
                "tool call version 已变化",
                tool_call_id=command.tool_call_id,
            )
        if command.result.tool_use_id != tool_call.tool_call_id:
            raise IrisRunConflictError(
                "tool result identity 不匹配",
                tool_call_id=command.tool_call_id,
            )
        if command.result.tool_name != tool_call.tool_name:
            raise IrisRunConflictError(
                "tool result name 不匹配",
                tool_call_id=command.tool_call_id,
            )
        if (
            tool_call.phase is ToolCallPhase.PREPARED
            and not is_preflight_result(command.result)
            and not self._is_interaction_result(
                connection,
                tool_call,
                command.result,
                operation=operation,
            )
        ):
            raise IrisRunStateError("可能包含副作用的工具结果必须先 claim")
        if tool_call.phase not in {ToolCallPhase.PREPARED, ToolCallPhase.CLAIMED}:
            raise IrisRunStateError("当前 tool call phase 不能提交 result")

        next_session_revision = session.revision + bool(command.message_delta)
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        _validate_checkpoint_replacement(
            run,
            checkpoint,
            command.checkpoint,
            command.activation_id,
            next_session_revision,
            run.usage,
        )
        committed_call = commit_tool_call(
            tool_call,
            result=command.result,
            now=command.now,
        )
        usage = commit_tool_usage(run.usage)
        sequence = run.last_event_sequence + 1
        updated = _replace_run(
            run,
            revision=run.revision + 1,
            usage=usage,
            checkpoint_sequence=command.checkpoint.sequence,
            last_event_sequence=sequence,
            updated_at=command.now,
        )
        event = _make_event(
            updated,
            RunEventKind.TOOL_CALL_COMMITTED,
            command.now,
            sequence=sequence,
            activation_id=command.activation_id,
            step_index=tool_call.step_index,
            correlation_id=tool_call.tool_call_id,
        )
        committed_session_revision: int | None = None
        if command.message_delta:
            committed_session_revision = self._update_session(
                connection,
                session,
                command.message_delta,
                command.now,
            )
        else:
            self._touch_session(
                connection,
                session.session_id,
                session.revision,
                command.now,
            )
        self._update_run(connection, run, updated, next_session_revision)
        self._update_checkpoint(connection, checkpoint, command.checkpoint, command.now)
        self._update_tool_call(connection, tool_call, committed_call)
        self._insert_event(connection, event)
        return RunCommit(
            run=updated,
            session_revision=committed_session_revision,
            checkpoint=command.checkpoint,
            events=(event,),
        )

    def _suspend_run(
        self,
        connection: sqlite3.Connection,
        command: SuspendRun,
    ) -> RunCommit:
        """原子提交当前 facts 并把 active run 增量转为 waiting。"""
        operation = "suspend_run"
        run = self._require_active(connection, command, operation=operation)
        session = self._require_history_preconditions(
            connection,
            run,
            command.expected_session_revision,
            operation=operation,
        )
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        next_session_revision = session.revision + bool(command.message_delta)
        _validate_checkpoint_replacement(
            run,
            checkpoint,
            command.checkpoint,
            command.activation_id,
            next_session_revision,
            command.usage,
        )
        interaction = command.pending_interaction
        _validate_pending_interaction(run, interaction)
        open_row = connection.execute(
            """SELECT interaction_id FROM run_interactions
            WHERE run_id = ? AND status IN ('pending', 'resolved')
            LIMIT 1""",
            (run.run_id,),
        ).fetchone()
        if open_row is not None:
            raise IrisRunConflictError("run 已存在 open interaction", run_id=run.run_id)
        prepared = self._validate_prepared_calls(
            connection,
            run,
            command.prepared_tool_calls,
            operation=operation,
        )
        interaction_tool = next(
            (item for item in prepared if item.tool_call_id == interaction.tool_call_id),
            None,
        )
        if interaction_tool is None:
            interaction_tool = self._select_tool_call(
                connection,
                run.run_id,
                interaction.tool_call_id,
                operation=operation,
            )
        if interaction_tool is None or interaction_tool.phase is not ToolCallPhase.PREPARED:
            raise IrisRunConflictError("interaction 缺少对应 prepared tool call")
        subject = interaction.request.tool_call
        if (
            interaction.tool_call_id != interaction_tool.tool_call_id
            or interaction.step_index != interaction_tool.step_index
            or subject.tool_call_id != interaction_tool.tool_call_id
            or subject.tool_name != interaction_tool.tool_name
            or subject.arguments != interaction_tool.arguments
            or subject.fingerprint != interaction_tool.fingerprint
        ):
            raise IrisRunConflictError("interaction 与 prepared tool call subject 不匹配")
        if interaction_tool.interaction_id not in {None, interaction.interaction_id}:
            raise IrisRunConflictError("prepared tool call 已绑定其他 interaction")
        bound_interaction_tool = interaction_tool.model_copy(
            update={"interaction_id": interaction.interaction_id}
        )
        activation = self._require_activation(
            connection,
            command.activation_id,
            operation=operation,
        )
        settled = settle_activation(
            activation,
            outcome=ActivationOutcome.SUSPENDED,
            ended_at=command.now,
        )
        sequence = run.last_event_sequence + 1
        updated = _replace_run(
            run,
            phase=RunPhase.WAITING,
            revision=run.revision + 1,
            current_activation_id=None,
            pending_interaction_id=interaction.interaction_id,
            usage=command.usage,
            assistant_message=command.assistant_message,
            checkpoint_sequence=command.checkpoint.sequence,
            last_event_sequence=sequence,
            updated_at=command.now,
        )
        event = _make_event(
            updated,
            RunEventKind.INTERACTION_SUSPENDED,
            command.now,
            sequence=sequence,
            activation_id=command.activation_id,
            step_index=interaction.step_index,
            correlation_id=interaction.interaction_id,
        )
        result = project_result(updated, interaction)
        committed_session_revision: int | None = None
        if command.message_delta:
            committed_session_revision = self._update_session(
                connection,
                session,
                command.message_delta,
                command.now,
            )
        else:
            self._touch_session(
                connection,
                session.session_id,
                session.revision,
                command.now,
            )
        self._update_run(connection, run, updated, next_session_revision)
        self._update_activation(connection, activation, settled)
        self._update_checkpoint(connection, checkpoint, command.checkpoint, command.now)
        self._insert_interaction(connection, interaction)
        for tool_call in prepared:
            self._insert_tool_call(
                connection,
                bound_interaction_tool
                if tool_call.tool_call_id == interaction.tool_call_id
                else tool_call,
            )
        if all(tool_call.tool_call_id != interaction.tool_call_id for tool_call in prepared):
            self._update_tool_call(connection, interaction_tool, bound_interaction_tool)
        self._insert_event(connection, event)
        return RunCommit(
            run=updated,
            session_revision=committed_session_revision,
            checkpoint=command.checkpoint,
            interaction=interaction,
            events=(event,),
            result=result,
        )

    def _resolve_interaction(
        self,
        connection: sqlite3.Connection,
        command: ResolveInteraction,
    ) -> RunCommit:
        """按当前 interaction identity、response kind 与 revision/version 增量写入人工响应。"""
        operation = "resolve_interaction"
        run = self._require_run(connection, command.run_id, operation=operation)
        if run.phase is not RunPhase.WAITING:
            raise IrisRunStateError("只有 waiting run 可以 resolve interaction")
        interaction = self._require_interaction(
            connection,
            command.interaction_id,
            operation=operation,
        )
        if run.pending_interaction_id != interaction.interaction_id:
            raise IrisRunConflictError("interaction 已不再属于 run 当前等待")
        if interaction.request.prompt.kind != command.response.kind:
            raise IrisRunConflictError("interaction response kind 不匹配")
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        if interaction.status is InteractionStatus.RESOLVED:
            if interaction.response != command.response:
                raise IrisRunConflictError("interaction 已保存不同 response")
            return RunCommit(
                run=run,
                checkpoint=checkpoint,
                interaction=interaction,
                events=(),
                result=project_result(run, interaction),
            )
        self._require_revision(run, command.expected_run_revision)
        if interaction.version != command.expected_interaction_version:
            raise IrisRunConflictError("interaction version 已变化")
        if interaction.status is not InteractionStatus.PENDING:
            raise IrisRunStateError("只有 pending interaction 可以 resolve")
        if interaction.expires_at is not None and command.now >= interaction.expires_at:
            raise IrisRunStateError(
                "interaction 已过期",
                interaction_id=interaction.interaction_id,
            )
        resolved = interaction.model_copy(
            deep=True,
            update={
                "status": InteractionStatus.RESOLVED,
                "response": command.response,
                "version": interaction.version + 1,
                "resolved_at": command.now,
            },
        )
        sequence = run.last_event_sequence + 1
        updated = _replace_run(
            run,
            revision=run.revision + 1,
            last_event_sequence=sequence,
            updated_at=command.now,
        )
        event = _make_event(
            updated,
            RunEventKind.INTERACTION_RESOLVED,
            command.now,
            sequence=sequence,
            correlation_id=interaction.interaction_id,
        )
        result = project_result(updated, resolved)
        self._touch_session(
            connection,
            run.session_id,
            checkpoint.session_revision,
            command.now,
        )
        self._update_run(connection, run, updated, checkpoint.session_revision)
        self._update_interaction(connection, interaction, resolved)
        self._insert_event(connection, event)
        return RunCommit(
            run=updated,
            checkpoint=checkpoint,
            interaction=resolved,
            events=(event,),
            result=result,
        )

    def _is_interaction_result(
        self,
        connection: sqlite3.Connection,
        tool_call: RunToolCallRecord,
        result: ToolResult,
        *,
        operation: str,
    ) -> bool:
        """验证 closed interaction 是否精确授权当前无 claim 结果。"""
        if tool_call.interaction_id is None:
            return False
        interaction = self._select_interaction(
            connection,
            tool_call.interaction_id,
            operation=operation,
        )
        if (
            interaction is None
            or interaction.status is not InteractionStatus.CLOSED
            or interaction.response is None
            or interaction.close_reason != "resumed"
        ):
            return False
        response = interaction.response
        subject = interaction.request.tool_call
        if (
            interaction.run_id != tool_call.run_id
            or interaction.tool_call_id != tool_call.tool_call_id
            or interaction.step_index != tool_call.step_index
            or subject.tool_call_id != tool_call.tool_call_id
            or subject.tool_name != tool_call.tool_name
            or subject.arguments != tool_call.arguments
            or subject.fingerprint != tool_call.fingerprint
        ):
            return False
        if isinstance(response, QuestionInteractionResponse):
            expected = ToolResult(
                tool_use_id=subject.tool_call_id,
                tool_name=subject.tool_name,
                content=[TextBlock(text=response.answer)],
                data={"answer": response.answer},
            )
            return result == expected
        if not isinstance(response, PermissionInteractionResponse) or response.decision != "reject":
            return False
        expected = ToolResult(
            tool_use_id=subject.tool_call_id,
            tool_name=subject.tool_name,
            is_error=True,
            error=ToolErrorInfo(
                code="USER_REJECTED",
                message="用户拒绝了工具调用",
            ),
        )
        return result == expected

    def _request_cancellation(
        self,
        connection: sqlite3.Connection,
        command: RequestCancellation,
    ) -> RunCommit:
        """记录首次取消意图，不关闭 interaction、工具事实或 session lane。"""
        operation = "request_cancellation"
        run = self._require_run(connection, command.run_id, operation=operation)
        if run.phase is RunPhase.TERMINAL:
            raise IrisRunStateError("terminal run 不接受 cancellation request")
        if run.phase is RunPhase.ACTIVE:
            if command.activation_id != run.current_activation_id:
                raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)
        elif command.activation_id is not None:
            raise IrisRunConflictError("waiting run 不应携带 activation fence")
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        interaction = (
            self._require_interaction(connection, run.pending_interaction_id, operation=operation)
            if run.phase is RunPhase.WAITING
            else None
        )
        if run.cancellation_requested_at is not None:
            if run.cancellation_reason == command.reason:
                return RunCommit(
                    run=run,
                    checkpoint=checkpoint,
                    interaction=interaction,
                    result=project_result(run, interaction) if interaction is not None else None,
                )
            raise IrisRunConflictError("cancellation 已由其他 command 请求", run_id=run.run_id)
        self._require_revision(run, command.expected_run_revision)
        sequence = run.last_event_sequence + 1
        event = _make_event(
            run,
            RunEventKind.CANCELLATION_REQUESTED,
            command.now,
            sequence=sequence,
            activation_id=command.activation_id,
            payload={"reason": command.reason},
        )
        updated = _replace_run(
            run,
            revision=run.revision + 1,
            cancellation_requested_at=command.now,
            cancellation_reason=command.reason,
            last_event_sequence=sequence,
            updated_at=command.now,
        )
        self._touch_session(connection, run.session_id, checkpoint.session_revision, command.now)
        self._update_run(connection, run, updated, checkpoint.session_revision)
        self._insert_event(connection, event)
        return RunCommit(
            run=updated,
            checkpoint=checkpoint,
            events=(event,),
            result=project_result(updated, interaction) if interaction is not None else None,
        )

    def _finish_run(
        self,
        connection: sqlite3.Connection,
        command: FinishRun,
    ) -> RunCommit:
        """将 active 或 waiting run 增量结算为 terminal。"""
        operation = "finish_run"
        run = self._require_run(connection, command.run_id, operation=operation)
        self._require_revision(run, command.expected_run_revision)
        if run.phase is RunPhase.TERMINAL:
            raise IrisRunStateError("terminal run 不接受进一步 mutation", run_id=run.run_id)
        self._require_lane(connection, run)
        if run.phase is RunPhase.ACTIVE:
            if command.activation_id != run.current_activation_id:
                raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)
        elif command.activation_id is not None:
            raise IrisRunConflictError("waiting run 不应携带 activation fence")
        if (
            command.stop_reason in {RunStopReason.FAILED, RunStopReason.OUTCOME_UNKNOWN}
            and command.error is None
        ):
            raise IrisRunStateError("failed/outcome_unknown finish 必须包含 error")
        if command.stop_reason is RunStopReason.COMPLETED and command.error is not None:
            raise IrisRunStateError("completed finish 不能包含 error")

        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        current_interaction: HumanInteraction | None = None
        interaction: HumanInteraction | None = None
        if run.phase is RunPhase.WAITING:
            current_interaction = self._require_interaction(
                connection,
                run.pending_interaction_id,
                operation=operation,
            )
            close_reason = command.interaction_close_reason or command.stop_reason.value
            interaction = _closed_interaction(current_interaction, command.now, close_reason)
        if run.phase is RunPhase.ACTIVE:
            activation = self._require_activation(
                connection,
                run.current_activation_id,
                operation=operation,
            )
            settled = settle_activation(
                activation,
                outcome=_activation_outcome(command.stop_reason),
                ended_at=command.now,
            )
        else:
            activation = None
            settled = None
        closures = self._terminal_tool_closures(
            connection,
            run,
            command.now,
            operation=operation,
        )
        closure_messages = [message for _, _, message in closures]
        session_metadata = self._select_session_metadata(
            connection,
            run.session_id,
            operation=operation,
        )
        if session_metadata is None:
            session_metadata = _SessionMetadata(
                session_id=run.session_id,
                revision=0,
                message_count=0,
                updated_at=None,
            )
        updated_session_revision: int | None = None
        updated_checkpoint = (
            checkpoint.model_copy(
                deep=True,
                update={"session_revision": session_metadata.revision + 1},
            )
            if closure_messages
            else checkpoint
        )
        unknown_calls = [
            (current_call, updated_call)
            for current_call, updated_call, _ in closures
            if current_call.phase is ToolCallPhase.CLAIMED
        ]
        sequence = run.last_event_sequence + len(unknown_calls) + 1
        updated = _replace_run(
            run,
            phase=RunPhase.TERMINAL,
            stop_reason=command.stop_reason,
            revision=run.revision + 1,
            usage=add_model_failure_usage(run.usage, command.model_failure_usage),
            current_activation_id=None,
            pending_interaction_id=None,
            assistant_message=command.assistant_message,
            error=command.error,
            last_event_sequence=sequence,
            updated_at=command.now,
            finished_at=command.now,
            terminal_session_message_count=session_metadata.message_count + len(closure_messages),
            terminal_compaction=session_metadata.compaction,
        )
        unknown_events = tuple(
            _make_event(
                updated,
                RunEventKind.TOOL_CALL_OUTCOME_UNKNOWN,
                command.now,
                sequence=run.last_event_sequence + index,
                activation_id=unknown_call.claim_activation_id,
                step_index=unknown_call.step_index,
                correlation_id=unknown_call.tool_call_id,
            )
            for index, (_, unknown_call) in enumerate(unknown_calls, start=1)
        )
        terminal_event = _make_event(
            updated,
            RunEventKind.RUN_TERMINAL,
            command.now,
            sequence=sequence,
            activation_id=command.activation_id,
            payload={"stop_reason": command.stop_reason.value},
        )
        result = project_result(updated)

        if closure_messages:
            updated_session_revision = self._update_session(
                connection,
                session_metadata,
                closure_messages,
                command.now,
            )
            self._update_checkpoint(connection, checkpoint, updated_checkpoint, command.now)
        else:
            self._touch_session(
                connection,
                run.session_id,
                checkpoint.session_revision,
                command.now,
            )
        self._update_run(connection, run, updated, updated_checkpoint.session_revision)
        self._delete_lane(connection, run, require_match=True)
        if activation is not None and settled is not None:
            self._update_activation(connection, activation, settled)
        if current_interaction is not None and interaction is not None:
            self._update_interaction(connection, current_interaction, interaction)
        for current_call, unknown_call in unknown_calls:
            self._update_tool_call(connection, current_call, unknown_call)
        for event in (*unknown_events, terminal_event):
            self._insert_event(connection, event)
        return RunCommit(
            run=updated,
            session_revision=updated_session_revision,
            checkpoint=updated_checkpoint,
            interaction=interaction,
            events=(*unknown_events, terminal_event),
            result=result,
        )

    def _recover_active_run(
        self,
        connection: sqlite3.Connection,
        command: RecoverActiveRun,
    ) -> RunCommit:
        """原子接管 safe/unknown 的新 fence，或完成已知正常结果。"""
        operation = "recover_active_run"
        run = self._require_run(connection, command.run_id, operation=operation)
        self._require_revision(run, command.expected_run_revision)
        if run.phase is not RunPhase.ACTIVE:
            raise IrisRunStateError("只有 active run 可以执行 active recovery")
        if run.current_activation_id != command.expected_activation_id:
            raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)
        checkpoint = self._require_checkpoint(connection, run.run_id, operation=operation)
        if checkpoint.sequence != command.expected_checkpoint_sequence:
            raise IrisRunConflictError("checkpoint sequence 已变化", run_id=run.run_id)
        activation = self._require_activation(
            connection,
            command.expected_activation_id,
            operation=operation,
        )
        claimed = self._select_claimed_tool_calls(
            connection,
            run.run_id,
            operation=operation,
        )
        if command.recovery_disposition is RecoveryDisposition.RESUME and claimed:
            raise IrisRunRecoveryError(
                "safe recovery 不能重放 unresolved durable claim",
                run_id=run.run_id,
            )
        if command.recovery_disposition is RecoveryDisposition.OUTCOME_UNKNOWN and not claimed:
            raise IrisRunRecoveryError(
                "outcome_unknown recovery 缺少 unresolved durable claim", run_id=run.run_id
            )
        abandoned_outcome = (
            ActivationOutcome.OUTCOME_UNKNOWN
            if command.recovery_disposition is RecoveryDisposition.OUTCOME_UNKNOWN
            else ActivationOutcome.RECOVERED
        )
        abandoned = abandon_activation(
            activation,
            outcome=abandoned_outcome,
            ended_at=command.now,
        )
        first_sequence = run.last_event_sequence + 1
        abandoned_event = _make_event(
            run,
            RunEventKind.ACTIVATION_ABANDONED,
            command.now,
            sequence=first_sequence,
            activation_id=activation.activation_id,
        )

        terminal_closures = (
            self._terminal_tool_closures(
                connection,
                run,
                command.now,
                operation=operation,
            )
            if command.recovery_disposition is RecoveryDisposition.FINALIZE
            else []
        )
        closure_messages = [message for _, _, message in terminal_closures]
        session_metadata: _SessionMetadata | None = None
        updated_session_revision: int | None = None
        terminal_session_message_count: int | None = None
        terminal_compaction: SessionCompaction | None = None
        terminal_checkpoint = checkpoint
        if command.recovery_disposition is RecoveryDisposition.FINALIZE:
            session_metadata = self._select_session_metadata(
                connection,
                run.session_id,
                operation=operation,
            )
            if session_metadata is None:
                session_metadata = _SessionMetadata(
                    session_id=run.session_id,
                    revision=0,
                    message_count=0,
                    updated_at=None,
                )
            terminal_session_message_count = session_metadata.message_count + len(closure_messages)
            terminal_compaction = session_metadata.compaction
            if closure_messages:
                terminal_checkpoint = checkpoint.model_copy(
                    deep=True,
                    update={"session_revision": session_metadata.revision + 1},
                )
        activation_next: ActivationRecord | None = None
        rebound: RunCheckpoint | None = None
        delete_lane = False
        if command.recovery_disposition is RecoveryDisposition.FINALIZE:
            if claimed:
                raise IrisRunRecoveryError(
                    "outcome-ready recovery 不能忽略 unresolved durable claim",
                    run_id=run.run_id,
                )
            if checkpoint.resumability is not CheckpointResumability.OUTCOME_READY:
                raise IrisRunRecoveryError(
                    "finalize recovery 需要 outcome-ready checkpoint",
                    run_id=run.run_id,
                )
            terminal_sequence = first_sequence + 1
            updated = _replace_run(
                run,
                phase=RunPhase.TERMINAL,
                stop_reason=RunStopReason.COMPLETED,
                revision=run.revision + 1,
                current_activation_id=None,
                last_event_sequence=terminal_sequence,
                updated_at=command.now,
                finished_at=command.now,
                terminal_session_message_count=terminal_session_message_count,
                terminal_compaction=terminal_compaction,
            )
            terminal_event = _make_event(
                updated,
                RunEventKind.RUN_TERMINAL,
                command.now,
                sequence=terminal_sequence,
                payload={"stop_reason": RunStopReason.COMPLETED.value},
            )
            events = (abandoned_event, terminal_event)
            result = project_result(updated)
            output_checkpoint = terminal_checkpoint
            delete_lane = True
        else:
            new_activation_id = cast(str, command.new_activation_id)
            if (
                self._select_activation(
                    connection,
                    new_activation_id,
                    operation=operation,
                )
                is not None
            ):
                raise IrisRunConflictError(
                    "activation_id 已存在",
                    activation_id=new_activation_id,
                )
            row = connection.execute(
                """SELECT COALESCE(MAX(ordinal), 0) AS max_ordinal
                FROM run_activations WHERE run_id = ?""",
                (run.run_id,),
            ).fetchone()
            activation_next = ActivationRecord(
                activation_id=new_activation_id,
                run_id=run.run_id,
                ordinal=int(row["max_ordinal"]) + 1,
                kind=ActivationKind.RECOVER,
                status=ActivationStatus.ACTIVE,
                started_at=command.now,
            )
            rebound = checkpoint.model_copy(
                update={
                    "sequence": checkpoint.sequence + 1,
                    "activation_id": activation_next.activation_id,
                    "resumability": (
                        CheckpointResumability.BLOCKED_UNKNOWN
                        if command.recovery_disposition is RecoveryDisposition.OUTCOME_UNKNOWN
                        else CheckpointResumability.SAFE
                    ),
                }
            )
            start_sequence = first_sequence + 1
            updated = _replace_run(
                run,
                revision=run.revision + 1,
                current_activation_id=activation_next.activation_id,
                checkpoint_sequence=rebound.sequence,
                last_event_sequence=start_sequence,
                updated_at=command.now,
            )
            start_event = _make_event(
                updated,
                RunEventKind.ACTIVATION_STARTED,
                command.now,
                sequence=start_sequence,
                activation_id=activation_next.activation_id,
            )
            events = (abandoned_event, start_event)
            result = None
            output_checkpoint = rebound

        if closure_messages and session_metadata is not None:
            updated_session_revision = self._update_session(
                connection,
                session_metadata,
                closure_messages,
                command.now,
            )
            self._update_checkpoint(connection, checkpoint, terminal_checkpoint, command.now)
        else:
            self._touch_session(
                connection,
                run.session_id,
                checkpoint.session_revision,
                command.now,
            )
        self._update_run(connection, run, updated, output_checkpoint.session_revision)
        self._update_activation(connection, activation, abandoned)
        if delete_lane:
            self._delete_lane(connection, run, require_match=False)
        if activation_next is not None and rebound is not None:
            self._insert_activation(connection, activation_next)
            self._update_checkpoint(connection, checkpoint, rebound, command.now)
        for event in events:
            self._insert_event(connection, event)
        return RunCommit(
            run=updated,
            session_revision=updated_session_revision,
            checkpoint=output_checkpoint,
            events=events,
            result=result,
        )

    def _close_interaction(
        self,
        connection: sqlite3.Connection,
        run: RunRecord,
        now: datetime,
        reason: str,
        *,
        operation: str,
    ) -> HumanInteraction:
        """读取并关闭当前 waiting interaction。"""
        interaction = self._require_interaction(
            connection,
            run.pending_interaction_id,
            operation=operation,
        )
        return _closed_interaction(interaction, now, reason)

    def _select_claimed_tool_calls(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        *,
        operation: str,
    ) -> list[RunToolCallRecord]:
        """只读取目标 run 的 unresolved durable claims。"""
        return [
            _decode_row(
                _row_to_tool_call,
                row,
                path=self.path,
                operation=operation,
            )
            for row in connection.execute(
                """SELECT * FROM run_tool_calls
                WHERE run_id = ? AND phase = 'claimed'
                ORDER BY step_index, ordinal""",
                (run_id,),
            )
        ]

    def _terminal_tool_closures(
        self,
        connection: sqlite3.Connection,
        run: RunRecord,
        now: datetime,
        *,
        operation: str,
    ) -> list[tuple[RunToolCallRecord, RunToolCallRecord, Msg]]:
        """构造当前 run 所有未闭合 tool call 的 fact/message。"""
        return [
            (record, *build_terminal_tool_closure(record, now=now))
            for record in (
                _decode_row(
                    _row_to_tool_call,
                    row,
                    path=self.path,
                    operation=operation,
                )
                for row in connection.execute(
                    """SELECT * FROM run_tool_calls
                    WHERE run_id = ? AND phase IN ('prepared', 'claimed')
                    ORDER BY step_index, ordinal""",
                    (run.run_id,),
                )
            )
        ]

    def _create_run(
        self,
        connection: sqlite3.Connection,
        command: CreateRun,
    ) -> RunCommit:
        """增量创建 run、lane、activation、checkpoint 与起始事件。"""
        run_id = cast(str, command.request.run_id)
        if self._select_run(connection, run_id, operation="create_run") is not None:
            raise IrisRunConflictError("run_id 已存在", run_id=run_id)
        lane = connection.execute(
            "SELECT run_id FROM session_run_lanes WHERE session_id = ?",
            (command.request.session_id,),
        ).fetchone()
        if lane is not None:
            raise IrisRunConflictError(
                "session lane 已被 non-terminal run 占用",
                session_id=command.request.session_id,
                owner_run_id=lane["run_id"],
            )
        if (
            self._select_activation(
                connection,
                command.start_activation_id,
                operation="create_run",
            )
            is not None
        ):
            raise IrisRunConflictError(
                "activation_id 已存在",
                activation_id=command.start_activation_id,
            )
        stored_session = self._select_session_metadata(
            connection,
            command.request.session_id,
            operation="create_run",
        )
        session = stored_session or _SessionMetadata(
            session_id=command.request.session_id,
            revision=0,
            message_count=0,
            updated_at=None,
        )
        if command.initial_checkpoint.session_revision != session.revision:
            raise IrisRunConflictError(
                "initial checkpoint session revision 不匹配",
                expected=session.revision,
                actual=command.initial_checkpoint.session_revision,
            )

        activation = ActivationRecord(
            activation_id=command.start_activation_id,
            run_id=run_id,
            ordinal=1,
            kind=ActivationKind.START,
            status=ActivationStatus.ACTIVE,
            started_at=command.now,
        )
        run = RunRecord(
            run_id=run_id,
            session_id=command.request.session_id,
            agent_id=command.agent_id,
            request=command.request,
            options=command.options,
            initial_session_message_count=session.message_count,
            phase=RunPhase.ACTIVE,
            revision=1,
            current_activation_id=command.start_activation_id,
            usage=RunUsage(),
            checkpoint_sequence=1,
            last_event_sequence=2,
            created_at=command.now,
            started_at=command.now,
            updated_at=command.now,
        )
        events = (
            _make_event(run, RunEventKind.RUN_STARTED, command.now, sequence=1),
            _make_event(
                run,
                RunEventKind.ACTIVATION_STARTED,
                command.now,
                sequence=2,
                activation_id=activation.activation_id,
            ),
        )
        self._persist_create_session(connection, session, stored_session, command.now)
        self._insert_run(connection, run, session.revision)
        _execute(
            connection,
            """INSERT INTO session_run_lanes(
                session_id, run_id, revision, acquired_at
            ) VALUES (?, ?, ?, ?)""",
            (session.session_id, run_id, run.revision, command.now.isoformat()),
        )
        self._insert_activation(connection, activation)
        self._insert_checkpoint(connection, command.initial_checkpoint, command.now)
        for event in events:
            self._insert_event(connection, event)
        return RunCommit(
            run=run,
            checkpoint=command.initial_checkpoint,
            events=events,
        )

    def _persist_create_session(
        self,
        connection: sqlite3.Connection,
        session: _SessionMetadata,
        stored_session: _SessionMetadata | None,
        updated_at: datetime,
    ) -> None:
        """创建缺失 session，或只推进已有 session 的 aggregate 时间。"""
        if stored_session is None:
            _execute(
                connection,
                """INSERT INTO sessions(
                    session_id, revision, message_count, updated_at, compaction_json
                ) VALUES (?, ?, ?, ?, ?)""",
                (
                    session.session_id,
                    session.revision,
                    session.message_count,
                    updated_at.isoformat(),
                    _dump_json(session.compaction) if session.compaction is not None else None,
                ),
            )
            return
        self._touch_session(
            connection,
            session.session_id,
            session.revision,
            updated_at,
        )

    def _touch_session(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        expected_revision: int,
        updated_at: datetime,
    ) -> None:
        """只推进 session aggregate 时间，不重写消息 JSON。"""
        timestamp = updated_at.isoformat()
        cursor = _execute(
            connection,
            """UPDATE sessions
            SET updated_at = CASE WHEN updated_at < ? THEN ? ELSE updated_at END
            WHERE session_id = ? AND revision = ?""",
            (timestamp, timestamp, session_id, expected_revision),
        )
        if cursor.rowcount != 1:
            raise IrisRunConflictError(
                "session revision 已变化",
                session_id=session_id,
                expected=expected_revision,
            )

    def _update_session(
        self,
        connection: sqlite3.Connection,
        current: _SessionMetadata,
        message_delta: list[Msg],
        updated_at: datetime,
        *,
        initial_context_window: SessionContextWindow | None = None,
    ) -> int:
        """CAS 推进 session metadata，并只插入本次 message delta。"""
        next_revision = current.revision + 1
        next_message_count = current.message_count + len(message_delta)
        assignments = ""
        projection_values: list[object] = []
        if message_delta:
            row = connection.execute(
                "SELECT tool_discovery_json, last_ordinary_user_index FROM sessions "
                "WHERE session_id = ?",
                (current.session_id,),
            ).fetchone()
            read_state = _decode_row(
                _row_to_session_read_state, row, path=self.path, operation="append_messages"
            )
            updated_state = advance_session_read_state(
                read_state, current.message_count, message_delta
            )
            if updated_state.tool_discovery is not read_state.tool_discovery:
                assignments += ", tool_discovery_json = ?"
                projection_values.append(_dump_json(updated_state.tool_discovery))
            if updated_state.last_ordinary_user_index != read_state.last_ordinary_user_index:
                assignments += ", last_ordinary_user_index = ?"
                projection_values.append(updated_state.last_ordinary_user_index)
        cursor = _execute(
            connection,
            f"""UPDATE sessions
            SET revision = ?, message_count = ?, updated_at = ?,
                context_window_json = COALESCE(?, context_window_json){assignments}
            WHERE session_id = ? AND revision = ? AND message_count = ?""",
            (
                next_revision,
                next_message_count,
                updated_at.isoformat(),
                (
                    _dump_json(initial_context_window)
                    if initial_context_window is not None
                    else None
                ),
                *projection_values,
                current.session_id,
                current.revision,
                current.message_count,
            ),
        )
        if cursor.rowcount != 1:
            raise IrisRunConflictError(
                "session revision 已变化",
                session_id=current.session_id,
                expected=current.revision,
            )
        first_ordinal = current.message_count + 1
        _executemany(
            connection,
            """INSERT INTO session_messages(session_id, ordinal, message_json)
            VALUES (?, ?, ?)""",
            [
                (current.session_id, ordinal, _dump_json(message))
                for ordinal, message in enumerate(message_delta, start=first_ordinal)
            ],
        )
        return next_revision

    def _insert_run(
        self,
        connection: sqlite3.Connection,
        run: RunRecord,
        session_revision: int,
    ) -> None:
        """插入一条完整 run record。"""
        _execute(connection, _INSERT_RUN, _run_values(run, session_revision))

    def _update_run(
        self,
        connection: sqlite3.Connection,
        current: RunRecord,
        updated: RunRecord,
        session_revision: int,
    ) -> None:
        """使用 run revision CAS 替换一条 run record。"""
        values = _run_values(updated, session_revision)
        cursor = _execute(
            connection,
            _UPDATE_RUN,
            (*values[1:], current.run_id, current.revision),
        )
        if cursor.rowcount != 1:
            raise IrisRunConflictError(
                "run revision 已变化",
                run_id=current.run_id,
                expected=current.revision,
            )

    def _insert_activation(
        self,
        connection: sqlite3.Connection,
        activation: ActivationRecord,
    ) -> None:
        """插入一条 activation fact。"""
        _execute(
            connection,
            """INSERT INTO run_activations(
                activation_id, run_id, ordinal, kind, status, outcome, started_at, ended_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                activation.activation_id,
                activation.run_id,
                activation.ordinal,
                activation.kind.value,
                activation.status.value,
                _stored_activation_outcome(activation),
                activation.started_at.isoformat(),
                _iso(activation.ended_at),
            ),
        )

    def _update_activation(
        self,
        connection: sqlite3.Connection,
        current: ActivationRecord,
        updated: ActivationRecord,
    ) -> None:
        """按 activation 当前状态更新 fence outcome。"""
        cursor = _execute(
            connection,
            """UPDATE run_activations SET
                ordinal = ?, kind = ?, status = ?, outcome = ?, started_at = ?, ended_at = ?
            WHERE activation_id = ? AND status = ?""",
            (
                updated.ordinal,
                updated.kind.value,
                updated.status.value,
                _stored_activation_outcome(updated),
                updated.started_at.isoformat(),
                _iso(updated.ended_at),
                current.activation_id,
                current.status.value,
            ),
        )
        if cursor.rowcount != 1:
            raise IrisRunConflictError(
                "activation 不存在或 fence 已变化",
                activation_id=current.activation_id,
            )

    def _insert_checkpoint(
        self,
        connection: sqlite3.Connection,
        checkpoint: RunCheckpoint,
        updated_at: datetime,
    ) -> None:
        """插入一条 current checkpoint。"""
        _execute(
            connection,
            """INSERT INTO run_checkpoints(
                run_id, sequence, activation_id, checkpoint_version, cursor_json,
                session_revision, model_steps_reserved, model_steps_committed,
                resumability, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                checkpoint.run_id,
                checkpoint.sequence,
                checkpoint.activation_id,
                checkpoint.checkpoint_version,
                _dump_json(checkpoint.engine_cursor),
                checkpoint.session_revision,
                checkpoint.model_steps_reserved,
                checkpoint.model_steps_committed,
                checkpoint.resumability.value,
                updated_at.isoformat(),
            ),
        )

    def _update_checkpoint(
        self,
        connection: sqlite3.Connection,
        current: RunCheckpoint,
        updated: RunCheckpoint,
        updated_at: datetime,
    ) -> None:
        """使用 sequence CAS 更新 current checkpoint。"""
        cursor = _execute(
            connection,
            """UPDATE run_checkpoints SET
                sequence = ?, activation_id = ?, checkpoint_version = ?, cursor_json = ?,
                session_revision = ?, model_steps_reserved = ?, model_steps_committed = ?,
                resumability = ?, updated_at = ?
            WHERE run_id = ? AND sequence = ?""",
            (
                updated.sequence,
                updated.activation_id,
                updated.checkpoint_version,
                _dump_json(updated.engine_cursor),
                updated.session_revision,
                updated.model_steps_reserved,
                updated.model_steps_committed,
                updated.resumability.value,
                updated_at.isoformat(),
                current.run_id,
                current.sequence,
            ),
        )
        if cursor.rowcount != 1:
            raise IrisRunConflictError("checkpoint sequence 已变化", run_id=current.run_id)

    def _insert_tool_call(
        self,
        connection: sqlite3.Connection,
        call: RunToolCallRecord,
    ) -> None:
        """插入一条 prepared tool intent。"""
        _execute(connection, _INSERT_TOOL_CALL, _tool_call_values(call))

    def _update_tool_call(
        self,
        connection: sqlite3.Connection,
        current: RunToolCallRecord,
        updated: RunToolCallRecord,
    ) -> None:
        """使用 run/tool/version CAS 更新一条 tool fact。"""
        cursor = _execute(
            connection,
            """UPDATE run_tool_calls SET
                interaction_id = ?, phase = ?, claim_activation_id = ?,
                result_json = ?, version = ?, updated_at = ?, claimed_at = ?,
                committed_at = ?
            WHERE run_id = ? AND tool_call_id = ? AND version = ?""",
            (
                updated.interaction_id,
                updated.phase.value,
                updated.claim_activation_id,
                _dump_json(updated.result) if updated.result is not None else None,
                updated.version,
                updated.updated_at.isoformat(),
                _iso(updated.claimed_at),
                _iso(updated.committed_at),
                current.run_id,
                current.tool_call_id,
                current.version,
            ),
        )
        if cursor.rowcount != 1:
            raise IrisRunConflictError(
                "tool call version 已变化",
                tool_call_id=current.tool_call_id,
            )

    def _insert_interaction(
        self,
        connection: sqlite3.Connection,
        interaction: HumanInteraction,
    ) -> None:
        """插入一条 pending interaction。"""
        _execute(connection, _INSERT_INTERACTION, _interaction_values(interaction))

    def _update_interaction(
        self,
        connection: sqlite3.Connection,
        current: HumanInteraction,
        updated: HumanInteraction,
    ) -> None:
        """使用 version CAS 更新 interaction 状态。"""
        cursor = _execute(
            connection,
            """UPDATE run_interactions SET
                status = ?, response_json = ?, version = ?, resolved_at = ?,
                closed_at = ?, close_reason = ?
            WHERE interaction_id = ? AND version = ?""",
            (
                updated.status.value,
                _dump_json(updated.response) if updated.response is not None else None,
                updated.version,
                _iso(updated.resolved_at),
                _iso(updated.closed_at),
                updated.close_reason,
                current.interaction_id,
                current.version,
            ),
        )
        if cursor.rowcount != 1:
            raise IrisRunConflictError(
                "interaction version 已变化",
                interaction_id=current.interaction_id,
            )

    def _validate_prepared_calls(
        self,
        connection: sqlite3.Connection,
        run: RunRecord,
        calls: list[RunToolCallRecord],
        *,
        operation: str,
    ) -> list[RunToolCallRecord]:
        """校验本批 prepared tool identity 与数据库唯一性。"""
        identities: set[str] = set()
        result: list[RunToolCallRecord] = []
        for tool_call in calls:
            if tool_call.run_id != run.run_id or tool_call.phase is not ToolCallPhase.PREPARED:
                raise IrisRunStateError("prepared tool call 的 run/phase 不一致")
            if (
                tool_call.tool_call_id in identities
                or self._select_tool_call(
                    connection,
                    run.run_id,
                    tool_call.tool_call_id,
                    operation=operation,
                )
                is not None
            ):
                raise IrisRunConflictError(
                    "tool_call_id 已存在",
                    tool_call_id=tool_call.tool_call_id,
                )
            identities.add(tool_call.tool_call_id)
            result.append(deepcopy(tool_call))
        return result

    def _delete_lane(
        self,
        connection: sqlite3.Connection,
        run: RunRecord,
        *,
        require_match: bool,
    ) -> None:
        """只删除目标 run 持有的 session lane。"""
        cursor = _execute(
            connection,
            """DELETE FROM session_run_lanes
            WHERE session_id = ? AND run_id = ?""",
            (run.session_id, run.run_id),
        )
        if require_match and cursor.rowcount != 1:
            raise IrisRunConflictError("session lane owner 已变化", run_id=run.run_id)

    def _insert_event(
        self,
        connection: sqlite3.Connection,
        event: RunEvent,
    ) -> None:
        """Append 一条不可变 run event。"""
        _execute(connection, _INSERT_EVENT, _event_values(event))

    def _read(
        self,
        operation: str,
        reader: Callable[[sqlite3.Connection], _ReadT],
    ) -> _ReadT:
        with self._lock:
            try:
                with closing(self._connect()) as connection, connection:
                    connection.execute("BEGIN")
                    result = reader(connection)
                    connection.commit()
                    return result
            except IrisRunPersistenceError:
                raise
            except sqlite3.Error as exc:
                raise IrisRunPersistenceError(
                    "lifecycle SQLite read 失败",
                    path=str(self.path),
                    operation=operation,
                ) from exc

    def _select_run(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        *,
        operation: str,
    ) -> RunRecord | None:
        row = connection.execute(
            "SELECT * FROM agent_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return _decode_row(_row_to_run, row, path=self.path, operation=operation)

    def _select_session(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        *,
        operation: str,
    ) -> SessionSnapshot:
        """供事务内 mutation 使用，在同一事务中完成读取与解析。"""
        metadata, rows = self._select_session_rows(connection, session_id, operation=operation)
        return self._decode_session(session_id, metadata, rows, operation=operation)

    def _select_session_rows(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        *,
        operation: str,
    ) -> tuple[_SessionMetadata | None, list[sqlite3.Row]]:
        """取得同一快照的会话 metadata 与独立消息行，不解码消息。"""
        metadata = self._select_session_metadata(
            connection,
            session_id,
            operation=operation,
        )
        if metadata is None:
            return None, []
        rows = connection.execute(
            """SELECT ordinal, message_json FROM session_messages
            WHERE session_id = ? ORDER BY ordinal""",
            (session_id,),
        ).fetchall()
        return metadata, rows

    def _decode_session(
        self,
        session_id: str,
        metadata: _SessionMetadata | None,
        rows: list[sqlite3.Row],
        *,
        operation: str,
    ) -> SessionSnapshot:
        """把已取出的 durable 行解析为完整会话，不再访问数据库。"""
        if metadata is None:
            return SessionSnapshot(session_id=session_id)
        try:
            return SessionSnapshot(
                session_id=metadata.session_id,
                revision=metadata.revision,
                messages=decode_session_messages(
                    rows,
                    expected_count=metadata.message_count,
                    path=self.path,
                    operation=operation,
                ),
                forked_from_run_id=metadata.forked_from_run_id,
                compaction=metadata.compaction,
                context_window=metadata.context_window,
            )
        except (
            ValidationError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
            json.JSONDecodeError,
        ) as exc:
            raise IrisRunPersistenceError(
                "lifecycle SQLite session history 无法验证",
                path=str(self.path),
                operation=operation,
            ) from exc

    def _select_session_metadata(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        *,
        operation: str,
    ) -> _SessionMetadata | None:
        """只读取 session CAS metadata、更新时间与直接来源。"""
        row = connection.execute(
            """SELECT session_id, revision, message_count, updated_at, forked_from_run_id,
                compaction_json, context_window_json
            FROM sessions WHERE session_id = ?""",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return _decode_row(
            _row_to_session_metadata,
            row,
            path=self.path,
            operation=operation,
        )

    def _select_activation(
        self,
        connection: sqlite3.Connection,
        activation_id: str | None,
        *,
        operation: str,
    ) -> ActivationRecord | None:
        if activation_id is None:
            return None
        row = connection.execute(
            "SELECT * FROM run_activations WHERE activation_id = ?",
            (activation_id,),
        ).fetchone()
        if row is None:
            return None
        return _decode_row(_row_to_activation, row, path=self.path, operation=operation)

    def _select_checkpoint(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        *,
        operation: str,
    ) -> RunCheckpoint | None:
        row = connection.execute(
            "SELECT * FROM run_checkpoints WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return _decode_row(_row_to_checkpoint, row, path=self.path, operation=operation)

    def _select_tool_call(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        tool_call_id: str,
        *,
        operation: str,
    ) -> RunToolCallRecord | None:
        row = connection.execute(
            """SELECT * FROM run_tool_calls
            WHERE run_id = ? AND tool_call_id = ?""",
            (run_id, tool_call_id),
        ).fetchone()
        if row is None:
            return None
        return _decode_row(_row_to_tool_call, row, path=self.path, operation=operation)

    def _select_interaction(
        self,
        connection: sqlite3.Connection,
        interaction_id: str | None,
        *,
        operation: str,
    ) -> HumanInteraction | None:
        if interaction_id is None:
            return None
        row = connection.execute(
            "SELECT * FROM run_interactions WHERE interaction_id = ?",
            (interaction_id,),
        ).fetchone()
        if row is None:
            return None
        return _decode_row(_row_to_interaction, row, path=self.path, operation=operation)


def _execute(
    connection: sqlite3.Connection,
    sql: str,
    params: tuple[object, ...] = (),
) -> sqlite3.Cursor:
    """执行一条 mutation statement；测试可在此注入故障。"""
    return connection.execute(sql, params)


def _executemany(
    connection: sqlite3.Connection,
    sql: str,
    params: list[tuple[object, ...]],
) -> sqlite3.Cursor:
    """批量执行同形 mutation statement；测试可在此注入中途故障。"""
    return connection.executemany(sql, params)


def _decode_row[RowT](
    factory: Callable[[sqlite3.Row], RowT],
    row: sqlite3.Row,
    *,
    path: Path,
    operation: str,
) -> RowT:
    """把 durable row 的反序列化失败统一映射为 persistence error。"""
    try:
        return factory(row)
    except (
        ValidationError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        IrisRunStateError,
        json.JSONDecodeError,
    ) as exc:
        raise IrisRunPersistenceError(
            "lifecycle SQLite durable row 无法验证",
            path=str(path),
            operation=operation,
        ) from exc


def _project_durable_result(
    run: RunRecord,
    interaction: HumanInteraction | None,
    *,
    path: Path,
    operation: str,
) -> RunResult:
    """从目标 durable facts 投影 waiting 或 terminal result。"""
    try:
        return project_result(run, interaction)
    except (ValidationError, ValueError, TypeError, IrisRunStateError) as exc:
        raise IrisRunPersistenceError(
            "lifecycle SQLite durable row 无法验证",
            path=str(path),
            operation=operation,
        ) from exc


def _row_to_session_header(row: sqlite3.Row) -> SessionHeader:
    """在持久化读取边界解析窄 header 字段。"""
    return SessionHeader(
        session_id=row["session_id"],
        revision=_SESSION_REVISION_ADAPTER.validate_python(row["revision"]),
        message_count=_SESSION_REVISION_ADAPTER.validate_python(row["message_count"]),
        context_window=(
            SessionContextWindow.model_validate_json(row["context_window_json"])
            if row["context_window_json"] is not None
            else None
        ),
    )


def _row_to_tool_discovery(row: sqlite3.Row) -> SessionToolDiscovery:
    """从独立 JSON 字段解析持久发现投影。"""
    return SessionToolDiscovery.model_validate_json(row["tool_discovery_json"])


def _row_to_session_read_state(row: sqlite3.Row) -> SessionReadState:
    """组合已经解析的发现状态与普通输入指针。"""
    return SessionReadState.model_construct(
        tool_discovery=_row_to_tool_discovery(row),
        last_ordinary_user_index=_OPTIONAL_INDEX_ADAPTER.validate_python(
            row["last_ordinary_user_index"]
        ),
    )


def _row_to_session_metadata(row: sqlite3.Row) -> _SessionMetadata:
    return _SessionMetadata(
        session_id=row["session_id"],
        revision=row["revision"],
        message_count=row["message_count"],
        updated_at=row["updated_at"],
        forked_from_run_id=row["forked_from_run_id"],
        compaction=(
            SessionCompaction.model_validate(_load_json(row["compaction_json"]))
            if row["compaction_json"] is not None
            else None
        ),
        context_window=(
            SessionContextWindow.model_validate(_load_json(row["context_window_json"]))
            if row["context_window_json"] is not None
            else None
        ),
    )


def _subagent_link_from_row(row: sqlite3.Row) -> SubagentRunLink:
    """只解析三字段 durable link。"""
    return SubagentRunLink(
        parent_run_id=row["parent_run_id"],
        parent_tool_call_id=row["parent_tool_call_id"],
        child_run_id=row["child_run_id"],
        agent_selector=row["agent_selector"],
    )


_SESSION_SUMMARY_ADAPTER = TypeAdapter(SessionSummary)


def _session_summary_from_row(row: sqlite3.Row) -> SessionSummary:
    """在 SQLite 读取边界解析导航 DTO。"""
    return _SESSION_SUMMARY_ADAPTER.validate_python(dict(row))


def _row_to_run(row: sqlite3.Row) -> RunRecord:
    return RunRecord(
        run_id=row["run_id"],
        session_id=row["session_id"],
        agent_id=row["agent_id"],
        request=AgentRunRequest.model_validate(_load_json(row["request_json"])),
        options=AgentRunOptions.model_validate(_load_json(row["options_json"])),
        initial_session_message_count=row["initial_session_message_count"],
        phase=row["phase"],
        stop_reason=row["stop_reason"],
        revision=row["run_revision"],
        current_activation_id=row["current_activation_id"],
        pending_interaction_id=row["pending_interaction_id"],
        cancellation_requested_at=row["cancellation_requested_at"],
        cancellation_reason=row["cancellation_reason"],
        usage=RunUsage.model_validate(_load_json(row["usage_json"])),
        assistant_message=_load_message(row["assistant_message_json"]),
        error=(
            RunErrorInfo.model_validate(_load_json(row["error_json"]))
            if row["error_json"] is not None
            else None
        ),
        checkpoint_sequence=row["checkpoint_sequence"],
        last_event_sequence=row["last_event_sequence"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        updated_at=row["updated_at"],
        finished_at=row["finished_at"],
        terminal_session_message_count=row["terminal_session_message_count"],
        terminal_compaction=(
            SessionCompaction.model_validate(_load_json(row["terminal_compaction_json"]))
            if row["terminal_compaction_json"] is not None
            else None
        ),
    )


def _row_to_run_control(row: sqlite3.Row) -> RunControlSnapshot:
    return RunControlSnapshot(
        run_id=row["run_id"],
        session_id=row["session_id"],
        phase=row["phase"],
        revision=row["run_revision"],
        current_activation_id=row["current_activation_id"],
        cancellation_requested_at=row["cancellation_requested_at"],
        cancellation_reason=row["cancellation_reason"],
        last_event_sequence=row["last_event_sequence"],
        updated_at=row["updated_at"],
    )


def _row_to_activation(row: sqlite3.Row) -> ActivationRecord:
    stored_outcome = row["outcome"]
    return ActivationRecord(
        activation_id=row["activation_id"],
        run_id=row["run_id"],
        ordinal=row["ordinal"],
        kind=row["kind"],
        status=row["status"],
        outcome=(ActivationOutcome(stored_outcome) if stored_outcome is not None else None),
        started_at=row["started_at"],
        ended_at=row["ended_at"],
    )


def _row_to_checkpoint(row: sqlite3.Row) -> RunCheckpoint:
    return RunCheckpoint(
        run_id=row["run_id"],
        sequence=row["sequence"],
        activation_id=row["activation_id"],
        checkpoint_version=row["checkpoint_version"],
        engine_cursor=_load_json(row["cursor_json"]),
        session_revision=row["session_revision"],
        model_steps_reserved=row["model_steps_reserved"],
        model_steps_committed=row["model_steps_committed"],
        resumability=row["resumability"],
    )


def _row_to_tool_call(row: sqlite3.Row) -> RunToolCallRecord:
    return RunToolCallRecord(
        run_id=row["run_id"],
        tool_call_id=row["tool_call_id"],
        step_index=row["step_index"],
        ordinal=row["ordinal"],
        tool_name=row["tool_name"],
        arguments=_load_json(row["arguments_json"]),
        fingerprint=row["fingerprint"],
        interaction_id=row["interaction_id"],
        phase=row["phase"],
        claim_activation_id=row["claim_activation_id"],
        result=(
            ToolResult.model_validate(_load_json(row["result_json"]))
            if row["result_json"] is not None
            else None
        ),
        version=row["version"],
        created_at=row["prepared_at"],
        updated_at=row["updated_at"],
        claimed_at=row["claimed_at"],
        committed_at=row["committed_at"],
    )


def _row_to_interaction(row: sqlite3.Row) -> HumanInteraction:
    response = (
        _RESPONSE_ADAPTER.validate_python(_load_json(row["response_json"]))
        if row["response_json"] is not None
        else None
    )
    return HumanInteraction(
        interaction_id=row["interaction_id"],
        run_id=row["run_id"],
        session_id=row["session_id"],
        step_index=row["step_index"],
        tool_call_id=row["tool_call_id"],
        status=row["status"],
        request=HumanInteractionRequest.model_validate(_load_json(row["request_json"])),
        response=response,
        version=row["version"],
        expires_at=row["expires_at"],
        created_at=row["created_at"],
        resolved_at=row["resolved_at"],
        closed_at=row["closed_at"],
        close_reason=row["close_reason"],
    )


def _row_to_event(row: sqlite3.Row) -> RunEvent:
    return RunEvent(
        run_id=row["run_id"],
        sequence=row["sequence"],
        session_id=row["session_id"],
        kind=row["kind"],
        occurred_at=row["occurred_at"],
        activation_id=row["activation_id"],
        step_index=row["step_index"],
        correlation_id=row["correlation_id"],
        payload=_load_json(row["payload_json"]),
    )


_INSERT_RUN = """INSERT INTO agent_runs(
    run_id, session_id, agent_id, phase, stop_reason, request_json, options_json,
    session_revision, run_revision, current_activation_id,
    pending_interaction_id, cancellation_requested_at, cancellation_reason,
    usage_json,
    assistant_message_json, error_json, checkpoint_sequence, last_event_sequence,
    created_at, started_at, updated_at, finished_at, terminal_session_message_count,
    initial_session_message_count, terminal_compaction_json
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""

_UPDATE_RUN = """UPDATE agent_runs SET
    session_id = ?, agent_id = ?, phase = ?, stop_reason = ?, request_json = ?,
    options_json = ?, session_revision = ?,
    run_revision = ?, current_activation_id = ?, pending_interaction_id = ?,
    cancellation_requested_at = ?, cancellation_reason = ?,
    usage_json = ?, assistant_message_json = ?, error_json = ?, checkpoint_sequence = ?,
    last_event_sequence = ?, created_at = ?, started_at = ?, updated_at = ?, finished_at = ?,
    terminal_session_message_count = ?, initial_session_message_count = ?,
    terminal_compaction_json = ?
WHERE run_id = ? AND run_revision = ?"""

_INSERT_TOOL_CALL = """INSERT INTO run_tool_calls(
    run_id, tool_call_id, step_index, ordinal, tool_name, arguments_json, fingerprint,
    interaction_id, phase, claim_activation_id, result_json, version, prepared_at,
    updated_at, claimed_at, committed_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""

_INSERT_INTERACTION = """INSERT INTO run_interactions(
    interaction_id, run_id, session_id, step_index, tool_call_id, status,
    request_json, response_json, version, expires_at, created_at, resolved_at,
    closed_at, close_reason
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""

_INSERT_EVENT = """INSERT INTO run_events(
    run_id, sequence, session_id, kind, occurred_at, activation_id, step_index,
    correlation_id, payload_json
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"""


def _run_values(run: RunRecord, session_revision: int) -> tuple[object, ...]:
    usage = run.usage
    return (
        run.run_id,
        run.session_id,
        run.agent_id,
        run.phase.value,
        run.stop_reason.value if run.stop_reason is not None else None,
        _dump_json(run.request),
        _dump_json(run.options),
        session_revision,
        run.revision,
        run.current_activation_id,
        run.pending_interaction_id,
        _iso(run.cancellation_requested_at),
        run.cancellation_reason,
        _dump_json(usage),
        _dump_json(run.assistant_message) if run.assistant_message is not None else None,
        _dump_json(run.error) if run.error is not None else None,
        run.checkpoint_sequence,
        run.last_event_sequence,
        run.created_at.isoformat(),
        run.started_at.isoformat(),
        run.updated_at.isoformat(),
        _iso(run.finished_at),
        run.terminal_session_message_count,
        run.initial_session_message_count,
        _dump_json(run.terminal_compaction) if run.terminal_compaction is not None else None,
    )


def _tool_call_values(call: RunToolCallRecord) -> tuple[object, ...]:
    return (
        call.run_id,
        call.tool_call_id,
        call.step_index,
        call.ordinal,
        call.tool_name,
        _dump_json(call.arguments),
        call.fingerprint,
        call.interaction_id,
        call.phase.value,
        call.claim_activation_id,
        _dump_json(call.result) if call.result is not None else None,
        call.version,
        call.created_at.isoformat(),
        call.updated_at.isoformat(),
        _iso(call.claimed_at),
        _iso(call.committed_at),
    )


def _interaction_values(interaction: HumanInteraction) -> tuple[object, ...]:
    return (
        interaction.interaction_id,
        interaction.run_id,
        interaction.session_id,
        interaction.step_index,
        interaction.tool_call_id,
        interaction.status.value,
        _dump_json(interaction.request),
        _dump_json(interaction.response) if interaction.response is not None else None,
        interaction.version,
        _iso(interaction.expires_at),
        interaction.created_at.isoformat(),
        _iso(interaction.resolved_at),
        _iso(interaction.closed_at),
        interaction.close_reason,
    )


def _event_values(event: RunEvent) -> tuple[object, ...]:
    return (
        event.run_id,
        event.sequence,
        event.session_id,
        event.kind.value,
        event.occurred_at.isoformat(),
        event.activation_id,
        event.step_index,
        event.correlation_id,
        _dump_json(event.payload),
    )


def _make_event(
    run: RunRecord,
    kind: RunEventKind,
    occurred_at: datetime,
    *,
    sequence: int,
    activation_id: str | None = None,
    step_index: int | None = None,
    correlation_id: str | None = None,
    payload: dict[str, Any] | None = None,
) -> RunEvent:
    """构造与 lifecycle mutation 同事务追加的 event。"""
    return RunEvent(
        run_id=run.run_id,
        session_id=run.session_id,
        sequence=sequence,
        kind=kind,
        occurred_at=occurred_at,
        activation_id=activation_id,
        step_index=step_index,
        correlation_id=correlation_id,
        payload={} if payload is None else payload,
    )


def _replace_run(run: RunRecord, **changes: Any) -> RunRecord:
    """应用已经过 store delta 检查的字段替换。"""
    return replace_run(run, **changes)


def _validate_checkpoint_replacement(
    run: RunRecord,
    current: RunCheckpoint,
    replacement: RunCheckpoint,
    activation_id: str,
    session_revision: int,
    usage: RunUsage,
) -> None:
    """保持 checkpoint identity、sequence 与计数器替换约束。"""
    if replacement.run_id != run.run_id:
        raise IrisRunConflictError("checkpoint run identity 不匹配")
    if replacement.sequence != current.sequence + 1:
        raise IrisRunConflictError("checkpoint sequence 必须恰好推进一次")
    if replacement.activation_id != activation_id:
        raise IrisRunConflictError("checkpoint activation fence 不匹配")
    if replacement.session_revision != session_revision:
        raise IrisRunConflictError("checkpoint session revision 不匹配")
    if replacement.model_steps_reserved != usage.model_steps_reserved:
        raise IrisRunConflictError("checkpoint reserved counter 不匹配")
    if replacement.model_steps_committed != usage.model_steps_committed:
        raise IrisRunConflictError("checkpoint committed counter 不匹配")


def _validate_pending_interaction(run: RunRecord, interaction: HumanInteraction) -> None:
    """校验 suspend command 的 pending interaction identity。"""
    if interaction.run_id != run.run_id or interaction.session_id != run.session_id:
        raise IrisRunConflictError("interaction run/session identity 不匹配")
    if interaction.status is not InteractionStatus.PENDING:
        raise IrisRunStateError("suspend command 必须包含 pending interaction")
    if interaction.response is not None:
        raise IrisRunStateError("pending interaction 不能包含 response")


def _closed_interaction(
    interaction: HumanInteraction,
    now: datetime,
    reason: str,
) -> HumanInteraction:
    """构造当前 open interaction 的 closed replacement。"""
    if interaction.status not in {InteractionStatus.PENDING, InteractionStatus.RESOLVED}:
        raise IrisRunStateError("run 当前 interaction 已关闭")
    return interaction.model_copy(
        deep=True,
        update={
            "status": InteractionStatus.CLOSED,
            "version": interaction.version + 1,
            "closed_at": now,
            "close_reason": reason,
        },
    )


def _activation_outcome(stop_reason: RunStopReason) -> ActivationOutcome:
    """把 terminal stop reason 映射为 activation settlement outcome。"""
    return {
        RunStopReason.COMPLETED: ActivationOutcome.COMPLETED,
        RunStopReason.CANCELLED: ActivationOutcome.CANCELLED,
        RunStopReason.OUTCOME_UNKNOWN: ActivationOutcome.OUTCOME_UNKNOWN,
    }.get(stop_reason, ActivationOutcome.FAILED)


def _stored_activation_outcome(activation: ActivationRecord) -> str | None:
    return activation.outcome.value if activation.outcome is not None else None


def _goal_values(goal: GoalSnapshot) -> tuple[object, ...]:
    """在持久化边界一次编码新目标的所有字段。"""
    return (
        goal.goal_id,
        goal.session_id,
        goal.revision,
        goal.objective,
        goal.status.value,
        _dump_json(goal.reason) if goal.reason is not None else None,
        goal.max_rounds,
        goal.rounds_started,
        _dump_json(goal.run_options),
        goal.created_at.isoformat(),
        goal.updated_at.isoformat(),
    )


def _row_to_goal(row: sqlite3.Row) -> GoalSnapshot:
    """将数据库目标行完整解析为可信领域快照。"""
    return GoalSnapshot.model_validate(
        {
            "goal_id": row["goal_id"],
            "session_id": row["session_id"],
            "revision": row["revision"],
            "objective": row["objective"],
            "status": row["status"],
            "reason": json.loads(row["reason_json"]) if row["reason_json"] is not None else None,
            "max_rounds": row["max_rounds"],
            "rounds_started": row["rounds_started"],
            "run_options": json.loads(row["run_options_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
    )


def _row_to_goal_run(row: sqlite3.Row) -> GoalRunBinding:
    """将数据库绑定行完整解析为可信目标执行事实。"""
    return GoalRunBinding.model_validate(dict(row))


def _dump_json(value: object) -> str:
    value = _jsonable(value)
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _load_json(value: str) -> Any:
    return json.loads(value)


def _load_message(value: str | None) -> Msg | None:
    return None if value is None else Msg.from_dict(_load_json(value))


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


__all__ = ["SQLiteStore"]
