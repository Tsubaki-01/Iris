"""进程内 logical run aggregate reference store。

每个 command 在同一把进程内锁中完成检查、构造和替换；所有入口与返回值均深拷贝，
避免调用方修改 store 内部事实。

Example:
    store = InMemoryLifecycleStore()
    commit = store.create_run(command)
"""

from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from threading import RLock
from typing import Any, Protocol, cast
from uuid import uuid4

from ..exceptions import (
    IrisGoalConflictError,
    IrisGoalNotFoundError,
    IrisGoalStateError,
    IrisRunConflictError,
    IrisRunNotFoundError,
    IrisRunRecoveryError,
    IrisRunStateError,
)
from ..goal.models import GoalAdmission, GoalRunBinding, GoalSettlement, GoalSnapshot
from ..goal.settlement import GoalRunEvidence, decide_settlement
from ..goal.store import AdmitGoalRun, ClearGoal, CreateGoal, GoalUpdate
from ..goal.transitions import (
    admit_goal_snapshot,
    apply_goal_update,
    create_goal_snapshot,
    require_current_goal,
    require_goal_creation,
)
from ..hitl.models import (
    HumanInteraction,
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
    CheckpointResumability,
    RecoveryDisposition,
    RunCheckpoint,
    RunControlSnapshot,
    RunEvent,
    RunEventKind,
    RunPhase,
    RunRecord,
    RunResult,
    RunStopReason,
    RunToolCallRecord,
    RunUsage,
    SessionContextWindow,
    SessionReadState,
    SessionSnapshot,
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
from ._session_history import (
    build_fork_point_page,
    project_fork_point,
    run_message_slice_bounds,
    validate_context_window_initialization,
    validate_fork_source,
)
from ._session_projection import advance_session_read_state, protected_run_indices
from ._subagent import (
    validate_current_proxy,
    validate_final_proxy,
    validate_final_result,
    validate_parent_tool,
    validate_proxy_binding,
)
from ._terminal_closure import build_terminal_tool_closure
from ._tool_results import is_preflight_result


@dataclass(frozen=True, slots=True)
class _MemorySession:
    """原文快照与派生状态的一次安装单位。"""

    snapshot: SessionSnapshot
    read_state: SessionReadState


@dataclass(frozen=True, slots=True)
class _PreparedRun:
    """已完成构造、可在同一锁内一次发布的初始运行事实。"""

    commit: RunCommit
    session: _MemorySession
    activation: ActivationRecord
    events: list[RunEvent]


def _empty_session(session_id: str) -> _MemorySession:
    """构造尚无原文的内部会话。"""
    return _MemorySession(SessionSnapshot(session_id=session_id), SessionReadState())


class _ActiveCommand(Protocol):
    """Active mutation 共用的 CAS 与 activation fence 输入。"""

    run_id: str
    expected_run_revision: int
    activation_id: str


class InMemoryLifecycleStore:
    """使用 process-local dict 实现完整 ``LifecycleStore`` contract。"""

    def __init__(self) -> None:
        self._source_id = str(uuid4())
        self._lock = RLock()
        self._runs: dict[str, RunRecord] = {}
        self._sessions: dict[str, _MemorySession] = {}
        self._lanes: dict[str, str] = {}
        self._activations: dict[str, ActivationRecord] = {}
        self._checkpoints: dict[str, RunCheckpoint] = {}
        self._tool_calls: dict[tuple[str, str], RunToolCallRecord] = {}
        self._tool_call_ids_by_run: dict[str, list[str]] = {}
        self._interactions: dict[str, HumanInteraction] = {}
        self._events: dict[str, list[RunEvent]] = {}
        self._results: dict[str, RunResult] = {}
        self._subagent_links: dict[tuple[str, str], SubagentRunLink] = {}
        self._goals: dict[str, GoalSnapshot] = {}
        self._current_goals: dict[str, str] = {}
        self._goal_runs: dict[str, GoalRunBinding] = {}

    @property
    def source_id(self) -> str:
        """返回此内存实例生命周期内稳定的来源身份。"""
        return self._source_id

    def get_current_goal(self, session_id: str) -> GoalSnapshot | None:
        """读取当前目标，不推进运行或补结算。"""
        with self._lock:
            goal_id = self._current_goals.get(session_id)
            return None if goal_id is None else deepcopy(self._goals[goal_id])

    def get_goal(self, goal_id: str) -> GoalSnapshot:
        """读取指定目标，包含已取消当前选择的记录。"""
        with self._lock:
            return deepcopy(self._require_goal(goal_id))

    def get_goal_run(self, run_id: str) -> GoalRunBinding | None:
        """读取一次自动顶层运行的目标绑定。"""
        with self._lock:
            return deepcopy(self._goal_runs.get(run_id))

    def list_unsettled_goal_runs(self, session_id: str) -> tuple[GoalRunBinding, ...]:
        """列出该会话所有尚未结算的绑定，包括已清除目标。"""
        with self._lock:
            return deepcopy(
                tuple(
                    binding
                    for binding in self._goal_runs.values()
                    if binding.settled_at is None
                    and self._goals[binding.goal_id].session_id == session_id
                )
            )

    def create_goal(self, command: CreateGoal) -> GoalSnapshot:
        """同次发布目标与按需创建的空会话，不占用运行 lane。"""
        command = deepcopy(command)
        with self._lock:
            if command.goal_id in self._goals:
                raise IrisGoalConflictError("goal_id 已存在", goal_id=command.goal_id)
            current_id = self._current_goals.get(command.session_id)
            require_goal_creation(None if current_id is None else self._goals[current_id])
            goal = create_goal_snapshot(command)
            session = self._sessions.get(command.session_id)
            if session is None:
                session = _empty_session(command.session_id)
            result = deepcopy(goal)
            self._goals[goal.goal_id] = goal
            self._current_goals[goal.session_id] = goal.goal_id
            self._sessions.setdefault(goal.session_id, session)
            return result

    def update_goal(self, command: GoalUpdate) -> GoalSnapshot | None:
        """只修改目标 delta，保持运行与会话历史 revision。"""
        command = deepcopy(command)
        with self._lock:
            if isinstance(command, ClearGoal) and command.expected is None:
                if command.session_id in self._current_goals:
                    raise IrisGoalConflictError("当前目标已变化", session_id=command.session_id)
                return None
            expected = command.expected
            goal = self._require_goal(expected.goal_id)
            require_current_goal(
                goal, expected, is_current=self._current_goals.get(goal.session_id) == goal.goal_id
            )
            if isinstance(command, ClearGoal) and command.session_id != goal.session_id:
                raise IrisGoalConflictError("clear session 与目标不符", goal_id=goal.goal_id)
            has_resumable_run = any(
                binding.goal_id == goal.goal_id
                and self._runs[binding.run_id].phase is not RunPhase.TERMINAL
                for binding in self._goal_runs.values()
            )
            updated = apply_goal_update(goal, command, has_resumable_run=has_resumable_run)
            result = deepcopy(updated)
            self._goals[goal.goal_id] = updated
            if isinstance(command, ClearGoal):
                del self._current_goals[goal.session_id]
            return result

    def admit_goal_run(self, command: AdmitGoalRun) -> GoalAdmission:
        """原子发布 Run、Goal 绑定与次数；构造失败不留下部分状态。"""
        command = deepcopy(command)
        with self._lock:
            goal = self._require_goal(command.expected.goal_id)
            require_current_goal(
                goal,
                command.expected,
                is_current=self._current_goals.get(goal.session_id) == goal.goal_id,
            )
            if any(
                binding.goal_id == goal.goal_id and binding.settled_at is None
                for binding in self._goal_runs.values()
            ):
                raise IrisGoalStateError("上一轮目标运行尚未结算", goal_id=goal.goal_id)
            updated, binding = admit_goal_snapshot(goal, command)
            prepared = self._prepare_create_run(command.create_run)
            result = deepcopy(GoalAdmission(commit=prepared.commit, goal=updated, binding=binding))
            self._install_created_run(prepared)
            self._goals[goal.goal_id] = updated
            self._goal_runs[binding.run_id] = binding
            return result

    def settle_goal_run(self, run_id: str, *, now: datetime) -> GoalSettlement:
        """同锁读取本 Run 终态证据并一次发布目标与绑定的结算。"""
        with self._lock:
            binding = self._goal_runs.get(run_id)
            if binding is None:
                raise IrisGoalStateError("Run 没有目标绑定", run_id=run_id)
            session_id = self._goals[binding.goal_id].session_id
            current_id = self._current_goals.get(session_id)
            current = None if current_id is None else self._goals[current_id]
            if binding.settled_at is not None:
                return deepcopy(GoalSettlement(binding=binding, goal=current, goal_changed=False))
            run = self._require_run(run_id)
            if run.phase is not RunPhase.TERMINAL:
                raise IrisGoalStateError("只能结算终态目标 Run", run_id=run_id)
            evidence = GoalRunEvidence(
                result=project_result(run, None),
                calls=tuple(
                    self._tool_calls[(run_id, call_id)]
                    for call_id in self._tool_call_ids_by_run.get(run_id, ())
                ),
                messages=tuple(
                    self._sessions[session_id].snapshot.messages[
                        run.initial_session_message_count : run.terminal_session_message_count
                    ]
                ),
                events=tuple(self._events[run_id]),
            )
            settlement = decide_settlement(binding, current, evidence, now=now)
            result = deepcopy(settlement)
            if settlement.goal_changed:
                self._goals[binding.goal_id] = settlement.goal
            self._goal_runs[run_id] = settlement.binding
            return result

    def _require_goal(self, goal_id: str) -> GoalSnapshot:
        """取得 store-owned 目标记录，供锁内 mutation 使用。"""
        goal = self._goals.get(goal_id)
        if goal is None:
            raise IrisGoalNotFoundError("目标不存在", goal_id=goal_id)
        return goal

    def load_subagent_link(
        self, parent_run_id: str, parent_tool_call_id: str
    ) -> SubagentRunLink | None:
        """按 exact parent key 返回唯一 child locator。"""
        with self._lock:
            return self._subagent_links.get((parent_run_id, parent_tool_call_id))

    def load_parent_link(self, child_run_id: str) -> SubagentRunLink | None:
        """在锁内读取唯一 child 的父关系。"""
        with self._lock:
            return next(
                (
                    link
                    for link in self._subagent_links.values()
                    if link.child_run_id == child_run_id
                ),
                None,
            )

    def admit_child_run(self, command: AdmitChildRun) -> SubagentRunLink:
        """在同一把锁中创建 child 普通事实与 link；重入直接复用 link。"""
        command = deepcopy(command)
        with self._lock:
            key = (command.parent_run_id, command.parent_tool_call_id)
            link = self._subagent_links.get(key)
            if link is not None:
                return link
            self._require_subagent_parent(command, command.child_create.now)
            link = SubagentRunLink.model_construct(
                parent_run_id=command.parent_run_id,
                parent_tool_call_id=command.parent_tool_call_id,
                child_run_id=command.child_create.request.run_id,
                agent_selector=command.agent_selector,
            )
            # RLock 保持整个 admission 原子性；普通 create 先完成全部检查再写入。
            self.create_run(command.child_create)
            self._subagent_links[key] = link
            return link

    def _require_subagent_parent(
        self, command: AdmitChildRun | RebindSubagentProxy | FinalizeSubagentResult, now: datetime
    ) -> tuple[RunRecord, RunToolCallRecord]:
        """在 store 锁内读取并核对 parent admission/mutation envelope。"""
        run = self._require_run(command.parent_run_id)
        self._require_revision(run, command.expected_parent_run_revision)
        self._require_lane(run)
        tool = self._require_tool_call(run.run_id, command.parent_tool_call_id)
        validate_parent_tool(
            run,
            tool,
            activation_id=command.parent_activation_id,
            tool_version=command.expected_parent_tool_version,
            now=now,
        )
        return run, tool

    def _require_subagent_link(self, run_id: str, tool_call_id: str) -> SubagentRunLink:
        """要求 exact parent key 已有 durable child。"""
        link = self._subagent_links.get((run_id, tool_call_id))
        if link is None:
            raise IrisRunConflictError("parent tool 缺少 Sub Agent link", run_id=run_id)
        return link

    def rebind_subagent_proxy(self, command: RebindSubagentProxy) -> RunCommit:
        """首次挂起或替换已回答 proxy，不改变历史、usage 和 engine cursor。"""
        command = deepcopy(command)
        with self._lock:
            run, tool = self._require_subagent_parent(command, command.now)
            link = self._require_subagent_link(run.run_id, tool.tool_call_id)
            child = self._require_run(link.child_run_id)
            if child.phase is not RunPhase.WAITING:
                raise IrisRunStateError("child 必须 WAITING 才能绑定 proxy")
            child_interaction = self._require_interaction(child.pending_interaction_id)
            proxy = command.pending_proxy
            validate_proxy_binding(run, tool, link, child, child_interaction, proxy)
            if proxy.interaction_id in self._interactions:
                raise IrisRunConflictError("interaction_id 已存在")
            old_proxy: HumanInteraction | None = None
            activation: ActivationRecord | None = None
            if command.parent_activation_id is not None:
                if command.replaced_proxy_interaction_id is not None:
                    raise IrisRunStateError("ACTIVE rebind 不能替换 proxy")
                activation = self._require_activation(command.parent_activation_id)
            else:
                old_proxy = self._require_interaction(run.pending_interaction_id)
                validate_current_proxy(
                    run, tool, link, old_proxy, command.replaced_proxy_interaction_id
                )
                if old_proxy.status is not InteractionStatus.RESOLVED:
                    raise IrisRunStateError("只能替换已回答 proxy")
            checkpoint = self._require_checkpoint(run.run_id)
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
            event = self._event(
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
                closed = self._close_interaction(run, command.now, "subagent_rebind")
                self._interactions[closed.interaction_id] = closed
            if activation is not None:
                self._activations[activation.activation_id] = settle_activation(
                    activation,
                    outcome=ActivationOutcome.SUSPENDED,
                    ended_at=command.now,
                )
            self._runs[run.run_id] = updated
            self._checkpoints[run.run_id] = rebound
            self._interactions[proxy.interaction_id] = proxy
            self._set_tool_call(tool.model_copy(update={"interaction_id": proxy.interaction_id}))
            self._events[run.run_id].append(event)
            self._results[run.run_id] = result
            return deepcopy(
                RunCommit(
                    run=updated,
                    checkpoint=rebound,
                    interaction=proxy,
                    events=(event,),
                    result=result,
                ),
            )

    def finalize_subagent_result(self, command: FinalizeSubagentResult) -> RunCommit:
        """Child terminal 后提交唯一 parent 结果，WAITING 同事务建立 fresh RESUME。"""
        command = deepcopy(command)
        with self._lock:
            run, tool = self._require_subagent_parent(command, command.now)
            link = self._require_subagent_link(run.run_id, tool.tool_call_id)
            child = self._require_run(link.child_run_id)
            validate_final_result(command, tool, child)
            session = self._require_history_preconditions(
                run, command.expected_parent_session_revision
            )
            checkpoint = self._require_checkpoint(run.run_id)
            next_session = self._append_messages(session, command.message_delta)
            activation_id = command.parent_activation_id or cast(str, command.resume_activation_id)
            self._validate_checkpoint_replacement(
                run,
                checkpoint,
                command.checkpoint,
                activation_id,
                next_session.snapshot.revision,
                run.usage,
            )
            activation: ActivationRecord | None = None
            closed: HumanInteraction | None = None
            events: list[RunEvent] = []
            if command.parent_activation_id is None:
                proxy = self._require_interaction(run.pending_interaction_id)
                validate_current_proxy(run, tool, link, proxy, command.proxy_interaction_id)
                validate_final_proxy(proxy, command.now)
                if activation_id in self._activations:
                    raise IrisRunConflictError("activation_id 已存在", activation_id=activation_id)
                ordinal = 1 + max(
                    item.ordinal for item in self._activations.values() if item.run_id == run.run_id
                )
                activation = ActivationRecord(
                    activation_id=activation_id,
                    run_id=run.run_id,
                    ordinal=ordinal,
                    kind=ActivationKind.RESUME,
                    status=ActivationStatus.ACTIVE,
                    started_at=command.now,
                )
                closed = self._close_interaction(run, command.now, "subagent_finalized")
                events.append(
                    self._event(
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
                self._event(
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
            self._runs[run.run_id] = updated
            self._sessions[session.snapshot.session_id] = next_session
            self._checkpoints[run.run_id] = command.checkpoint
            self._set_tool_call(committed)
            self._events[run.run_id].extend(events)
            if closed is not None:
                self._interactions[closed.interaction_id] = closed
            if activation is not None:
                self._activations[activation.activation_id] = activation
            self._results.pop(run.run_id, None)
            return deepcopy(
                RunCommit(
                    run=updated,
                    session_revision=next_session.snapshot.revision
                    if command.message_delta
                    else None,
                    checkpoint=command.checkpoint,
                    interaction=closed,
                    events=tuple(events),
                ),
            )

    def create_run(self, command: CreateRun) -> RunCommit:
        """原子创建 run、lane、activation、checkpoint 与起始事件。"""
        command = deepcopy(command)
        with self._lock:
            prepared = self._prepare_create_run(command)
            result = deepcopy(prepared.commit)
            self._install_created_run(prepared)
            return result

    def _prepare_create_run(self, command: CreateRun) -> _PreparedRun:
        """在锁内校验并构造全部候选，不发布任何状态。"""
        run_id = cast(str, command.request.run_id)
        if run_id in self._runs:
            raise IrisRunConflictError("run_id 已存在", run_id=run_id)
        owner = self._lanes.get(command.request.session_id)
        if owner is not None:
            raise IrisRunConflictError(
                "session lane 已被 non-terminal run 占用",
                session_id=command.request.session_id,
                owner_run_id=owner,
            )
        if command.start_activation_id in self._activations:
            raise IrisRunConflictError(
                "activation_id 已存在", activation_id=command.start_activation_id
            )
        session = self._sessions.get(command.request.session_id)
        if session is None:
            session = _empty_session(command.request.session_id)
        if command.initial_checkpoint.session_revision != session.snapshot.revision:
            raise IrisRunConflictError(
                "initial checkpoint session revision 不匹配",
                expected=session.snapshot.revision,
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
            initial_session_message_count=len(session.snapshot.messages),
            options=command.options,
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
        events = [
            self._event(run, RunEventKind.RUN_STARTED, command.now, sequence=1),
            self._event(
                run,
                RunEventKind.ACTIVATION_STARTED,
                command.now,
                sequence=2,
                activation_id=activation.activation_id,
            ),
        ]
        return _PreparedRun(
            commit=RunCommit(run=run, checkpoint=command.initial_checkpoint, events=tuple(events)),
            session=session,
            activation=activation,
            events=events,
        )

    def _install_created_run(self, prepared: _PreparedRun) -> None:
        """仅发布已构造事实；调用者持有同一 admission 锁。"""
        run = prepared.commit.run
        self._runs[run.run_id] = run
        self._sessions.setdefault(run.session_id, prepared.session)
        self._lanes[run.session_id] = run.run_id
        self._activations[prepared.activation.activation_id] = prepared.activation
        self._checkpoints[run.run_id] = cast(RunCheckpoint, prepared.commit.checkpoint)
        self._events[run.run_id] = prepared.events

    def resume_waiting_run(self, command: ResumeWaitingRun) -> RunCommit:
        """从 resolved waiting run 建立新的 active fence。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_run(command.run_id)
            self._require_revision(run, command.expected_run_revision)
            if run.phase is not RunPhase.WAITING:
                raise IrisRunStateError("只有 waiting run 可以开始新 activation", run_id=run.run_id)
            checkpoint = self._require_checkpoint(run.run_id)
            if checkpoint.sequence != command.expected_checkpoint_sequence:
                raise IrisRunConflictError("checkpoint sequence 已变化", run_id=run.run_id)
            if command.new_activation_id in self._activations:
                raise IrisRunConflictError(
                    "activation_id 已存在", activation_id=command.new_activation_id
                )
            interaction = self._require_interaction(run.pending_interaction_id)
            if interaction.status is not InteractionStatus.RESOLVED:
                raise IrisRunStateError(
                    "interaction 尚未 resolved", interaction_id=interaction.interaction_id
                )
            self._require_lane(run)

            ordinal = 1 + max(
                (item.ordinal for item in self._activations.values() if item.run_id == run.run_id),
                default=0,
            )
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
            updated = self._replace_run(
                run,
                phase=RunPhase.ACTIVE,
                revision=run.revision + 1,
                current_activation_id=activation.activation_id,
                pending_interaction_id=None,
                checkpoint_sequence=rebound.sequence,
                last_event_sequence=event_sequence,
                updated_at=command.now,
            )
            event = self._event(
                updated,
                RunEventKind.ACTIVATION_STARTED,
                command.now,
                sequence=event_sequence,
                activation_id=activation.activation_id,
            )
            commit = RunCommit(
                run=updated,
                checkpoint=rebound,
                interaction=closed,
                events=(event,),
            )
            self._runs[run.run_id] = deepcopy(updated)
            self._activations[activation.activation_id] = deepcopy(activation)
            self._checkpoints[run.run_id] = deepcopy(rebound)
            self._interactions[closed.interaction_id] = deepcopy(closed)
            self._events[run.run_id].append(deepcopy(event))
            self._results.pop(run.run_id, None)
            return deepcopy(commit)

    def commit_run_input(self, command: CommitRunInput) -> RunCommit:
        """原子保存首建窗口、BCI 与用户输入，不推进模型用量。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_active(command)
            session = self._require_history_preconditions(run, command.expected_session_revision)
            current_checkpoint = self._require_checkpoint(run.run_id)
            validate_run_input_transition(current_checkpoint, command.checkpoint)
            validate_context_window_initialization(
                session.snapshot.context_window, command.initial_context_window
            )
            next_session = self._append_messages(session, command.message_delta)
            if command.initial_context_window is not None:
                next_session = replace(
                    next_session,
                    snapshot=next_session.snapshot.model_copy(
                        update={
                            "context_window": command.initial_context_window,
                            "revision": session.snapshot.revision + 1,
                        }
                    ),
                )
            self._validate_checkpoint_replacement(
                run,
                current_checkpoint,
                command.checkpoint,
                command.activation_id,
                next_session.snapshot.revision,
                run.usage,
            )
            updated = self._replace_run(
                run,
                revision=run.revision + 1,
                checkpoint_sequence=command.checkpoint.sequence,
                updated_at=command.now,
            )
            self._runs[run.run_id] = updated
            self._sessions[session.snapshot.session_id] = next_session
            self._checkpoints[run.run_id] = command.checkpoint
            return deepcopy(
                RunCommit(
                    run=updated,
                    session_revision=(
                        next_session.snapshot.revision
                        if next_session.snapshot.revision != session.snapshot.revision
                        else None
                    ),
                    checkpoint=command.checkpoint,
                )
            )

    def reserve_model_step(self, command: ReserveModelStep) -> ModelStepReservationResult:
        """在 provider effect 前增加 durable model-step reservation。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_active(command)
            if run.usage.model_steps_reserved >= run.options.limits.max_model_steps:
                return ModelStepReservationResult(granted=False, commit=self._current_commit(run))
            usage = reserve_model_step(run.usage)
            checkpoint = self._require_checkpoint(run.run_id).model_copy(
                update={"model_steps_reserved": usage.model_steps_reserved}
            )
            sequence = run.last_event_sequence + 1
            updated = self._replace_run(
                run,
                revision=run.revision + 1,
                usage=usage,
                last_event_sequence=sequence,
                updated_at=command.now,
            )
            event = self._event(
                updated,
                RunEventKind.MODEL_STEP_RESERVED,
                command.now,
                sequence=sequence,
                activation_id=command.activation_id,
                step_index=usage.model_steps_reserved - 1,
            )
            commit = RunCommit(
                run=updated,
                checkpoint=checkpoint,
                events=(event,),
            )
            self._runs[run.run_id] = deepcopy(updated)
            self._checkpoints[run.run_id] = deepcopy(checkpoint)
            self._events[run.run_id].append(deepcopy(event))
            return ModelStepReservationResult(granted=True, commit=deepcopy(commit))

    def record_compaction_usage(self, command: RecordCompactionUsage) -> RunCommit:
        """独立记录摘要 response 用量，不推进主步骤或事件序号。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_active(command)
            updated = self._replace_run(
                run,
                usage=add_compaction_usage(run.usage, command.usage),
                revision=run.revision + 1,
                updated_at=command.now,
            )
            self._runs[run.run_id] = updated
            return deepcopy(RunCommit(run=updated, checkpoint=self._checkpoints[run.run_id]))

    def commit_context_projection(self, command: CommitContextProjection) -> RunCommit:
        """在同一锁内采用正文增量并同步 checkpoint，保留原文及 reservation。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_active(command)
            session = self._require_history_preconditions(run, command.expected_session_revision)
            checkpoint = self._require_checkpoint(run.run_id)
            validate_context_commit(run, checkpoint, command.checkpoint)
            self._validate_checkpoint_replacement(
                run,
                checkpoint,
                command.checkpoint,
                command.activation_id,
                session.snapshot.revision + 1,
                run.usage,
            )
            window = append_result_projections(
                cast(SessionContextWindow, session.snapshot.context_window), command.additions
            )
            next_session = replace(
                session,
                snapshot=session.snapshot.model_copy(
                    update={"context_window": window, "revision": session.snapshot.revision + 1}
                ),
            )
            updated = self._replace_run(
                run,
                revision=run.revision + 1,
                checkpoint_sequence=command.checkpoint.sequence,
                updated_at=command.now,
            )
            self._sessions[run.session_id] = next_session
            self._runs[run.run_id] = updated
            self._checkpoints[run.run_id] = command.checkpoint
            return deepcopy(
                RunCommit(
                    run=updated,
                    session_revision=next_session.snapshot.revision,
                    checkpoint=command.checkpoint,
                )
            )

    def commit_compaction(self, command: CommitCompaction) -> RunCommit:
        """原子替换摘要投影、版本与 checkpoint，保留全量原文。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_active(command)
            session = self._require_history_preconditions(run, command.expected_session_revision)
            current_checkpoint = self._require_checkpoint(run.run_id)
            validate_compaction_commit(
                run,
                current_checkpoint,
                command,
                session_message_count=len(session.snapshot.messages),
                previous_compaction=session.snapshot.compaction,
            )
            self._validate_checkpoint_replacement(
                run,
                current_checkpoint,
                command.checkpoint,
                command.activation_id,
                session.snapshot.revision + 1,
                run.usage,
            )
            next_session = replace(
                session,
                snapshot=session.snapshot.model_copy(
                    update={
                        "compaction": command.compaction,
                        "context_window": command.context_window,
                        "revision": session.snapshot.revision + 1,
                    }
                ),
            )
            sequence = run.last_event_sequence + 1
            updated = self._replace_run(
                run,
                revision=run.revision + 1,
                checkpoint_sequence=command.checkpoint.sequence,
                last_event_sequence=sequence,
                updated_at=command.now,
            )
            event = self._event(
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
            commit = RunCommit(
                run=updated,
                session_revision=next_session.snapshot.revision,
                checkpoint=command.checkpoint,
                events=(event,),
            )
            self._runs[run.run_id] = updated
            self._sessions[run.session_id] = next_session
            self._checkpoints[run.run_id] = command.checkpoint
            self._events[run.run_id].append(event)
            return deepcopy(commit)

    def commit_model_step(self, command: CommitModelStep) -> RunCommit:
        """原子提交模型响应及其历史、tool intents 与 checkpoint。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_active(command)
            session = self._require_history_preconditions(run, command.expected_session_revision)
            current_checkpoint = self._require_checkpoint(run.run_id)
            next_session = self._append_messages(session, command.message_delta)
            self._validate_checkpoint_replacement(
                run,
                current_checkpoint,
                command.checkpoint,
                command.activation_id,
                next_session.snapshot.revision,
                command.usage,
            )
            if command.usage.model_steps_reserved != run.usage.model_steps_reserved:
                raise IrisRunConflictError("model-step reserved counter 已变化", run_id=run.run_id)
            if command.usage.model_steps_committed != run.usage.model_steps_committed + 1:
                raise IrisRunStateError("model-step commit 必须恰好推进一个 committed counter")
            prepared = self._validate_prepared_calls(run, command.prepared_tool_calls)
            sequence = run.last_event_sequence + 1
            updated = self._replace_run(
                run,
                revision=run.revision + 1,
                usage=command.usage,
                assistant_message=command.assistant_message,
                checkpoint_sequence=command.checkpoint.sequence,
                last_event_sequence=sequence,
                updated_at=command.now,
            )
            event = self._event(
                updated,
                RunEventKind.MODEL_STEP_COMMITTED,
                command.now,
                sequence=sequence,
                activation_id=command.activation_id,
                step_index=command.usage.model_steps_committed - 1,
            )
            commit = RunCommit(
                run=updated,
                session_revision=next_session.snapshot.revision if command.message_delta else None,
                checkpoint=command.checkpoint,
                events=(event,),
            )
            self._runs[run.run_id] = deepcopy(updated)
            self._sessions[session.snapshot.session_id] = next_session
            self._checkpoints[run.run_id] = deepcopy(command.checkpoint)
            for tool_call in prepared:
                self._set_tool_call(tool_call)
            self._events[run.run_id].append(deepcopy(event))
            return deepcopy(commit)

    def claim_tool_call(self, command: ClaimToolCall) -> RunCommit:
        """将 prepared tool call durable 转为 claimed。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_active(command)
            tool_call = self._require_tool_call(run.run_id, command.tool_call_id)
            if tool_call.version != command.expected_tool_version:
                raise IrisRunConflictError(
                    "tool call version 已变化", tool_call_id=command.tool_call_id
                )
            if tool_call.fingerprint != command.fingerprint:
                raise IrisRunConflictError(
                    "tool call fingerprint 不匹配", tool_call_id=command.tool_call_id
                )
            if tool_call.phase is not ToolCallPhase.PREPARED:
                raise IrisRunStateError("只有 prepared tool call 可以 claim")
            if run.cancellation_requested_at is not None:
                raise IrisRunStateError("已请求取消的 run 不接受新的 tool call claim")
            claimed = claim_tool_call(
                tool_call,
                activation_id=command.activation_id,
                now=command.now,
            )
            sequence = run.last_event_sequence + 1
            updated = self._replace_run(
                run,
                revision=run.revision + 1,
                last_event_sequence=sequence,
                updated_at=command.now,
            )
            event = self._event(
                updated,
                RunEventKind.TOOL_CALL_CLAIMED,
                command.now,
                sequence=sequence,
                activation_id=command.activation_id,
                step_index=tool_call.step_index,
                correlation_id=tool_call.tool_call_id,
            )
            commit = RunCommit(
                run=updated,
                checkpoint=self._checkpoints.get(run.run_id),
                events=(event,),
            )
            self._runs[run.run_id] = deepcopy(updated)
            self._set_tool_call(claimed)
            self._events[run.run_id].append(deepcopy(event))
            return deepcopy(commit)

    def commit_tool_result(self, command: CommitToolResult) -> RunCommit:
        """将 claimed 或无副作用失败的 prepared 调用转为 committed。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_active(command)
            session = self._require_history_preconditions(run, command.expected_session_revision)
            tool_call = self._require_tool_call(run.run_id, command.tool_call_id)
            if tool_call.version != command.expected_tool_version:
                raise IrisRunConflictError(
                    "tool call version 已变化", tool_call_id=command.tool_call_id
                )
            if command.result.tool_use_id != tool_call.tool_call_id:
                raise IrisRunConflictError(
                    "tool result identity 不匹配", tool_call_id=command.tool_call_id
                )
            if command.result.tool_name != tool_call.tool_name:
                raise IrisRunConflictError(
                    "tool result name 不匹配", tool_call_id=command.tool_call_id
                )
            if (
                tool_call.phase is ToolCallPhase.PREPARED
                and not is_preflight_result(command.result)
                and not self._is_interaction_result(tool_call, command.result)
            ):
                raise IrisRunStateError("可能包含副作用的工具结果必须先 claim")
            if tool_call.phase not in {ToolCallPhase.PREPARED, ToolCallPhase.CLAIMED}:
                raise IrisRunStateError("当前 tool call phase 不能提交 result")

            next_session = self._append_messages(session, command.message_delta)
            checkpoint = self._require_checkpoint(run.run_id)
            self._validate_checkpoint_replacement(
                run,
                checkpoint,
                command.checkpoint,
                command.activation_id,
                next_session.snapshot.revision,
                run.usage,
            )
            committed_call = commit_tool_call(
                tool_call,
                result=command.result,
                now=command.now,
            )
            usage = commit_tool_usage(run.usage)
            sequence = run.last_event_sequence + 1
            updated = self._replace_run(
                run,
                revision=run.revision + 1,
                usage=usage,
                checkpoint_sequence=command.checkpoint.sequence,
                last_event_sequence=sequence,
                updated_at=command.now,
            )
            event = self._event(
                updated,
                RunEventKind.TOOL_CALL_COMMITTED,
                command.now,
                sequence=sequence,
                activation_id=command.activation_id,
                step_index=tool_call.step_index,
                correlation_id=tool_call.tool_call_id,
            )
            commit = RunCommit(
                run=updated,
                session_revision=next_session.snapshot.revision if command.message_delta else None,
                checkpoint=command.checkpoint,
                events=(event,),
            )
            self._runs[run.run_id] = deepcopy(updated)
            self._sessions[session.snapshot.session_id] = next_session
            self._checkpoints[run.run_id] = deepcopy(command.checkpoint)
            self._set_tool_call(committed_call)
            self._events[run.run_id].append(deepcopy(event))
            return deepcopy(commit)

    def suspend_run(self, command: SuspendRun) -> RunCommit:
        """原子提交当前 facts 并将 active run 转为 waiting。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_active(command)
            session = self._require_history_preconditions(run, command.expected_session_revision)
            checkpoint = self._require_checkpoint(run.run_id)
            next_session = self._append_messages(session, command.message_delta)
            self._validate_checkpoint_replacement(
                run,
                checkpoint,
                command.checkpoint,
                command.activation_id,
                next_session.snapshot.revision,
                command.usage,
            )
            interaction = command.pending_interaction
            self._validate_pending_interaction(run, interaction)
            if any(
                item.run_id == run.run_id
                and item.status in {InteractionStatus.PENDING, InteractionStatus.RESOLVED}
                for item in self._interactions.values()
            ):
                raise IrisRunConflictError("run 已存在 open interaction", run_id=run.run_id)
            prepared = self._validate_prepared_calls(run, command.prepared_tool_calls)
            interaction_tool = next(
                (item for item in prepared if item.tool_call_id == interaction.tool_call_id),
                self._tool_calls.get((run.run_id, interaction.tool_call_id)),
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
            activation = self._require_activation(command.activation_id)
            settled = settle_activation(
                activation,
                outcome=ActivationOutcome.SUSPENDED,
                ended_at=command.now,
            )
            sequence = run.last_event_sequence + 1
            updated = self._replace_run(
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
            event = self._event(
                updated,
                RunEventKind.INTERACTION_SUSPENDED,
                command.now,
                sequence=sequence,
                activation_id=command.activation_id,
                step_index=interaction.step_index,
                correlation_id=interaction.interaction_id,
            )
            result = project_result(updated, interaction)
            commit = RunCommit(
                run=updated,
                session_revision=next_session.snapshot.revision if command.message_delta else None,
                checkpoint=command.checkpoint,
                interaction=interaction,
                events=(event,),
                result=result,
            )
            self._runs[run.run_id] = deepcopy(updated)
            self._sessions[session.snapshot.session_id] = next_session
            self._activations[activation.activation_id] = deepcopy(settled)
            self._checkpoints[run.run_id] = deepcopy(command.checkpoint)
            self._interactions[interaction.interaction_id] = deepcopy(interaction)
            for tool_call in prepared:
                self._set_tool_call(tool_call)
            self._set_tool_call(bound_interaction_tool)
            self._events[run.run_id].append(deepcopy(event))
            self._results[run.run_id] = deepcopy(result)
            return deepcopy(commit)

    def resolve_interaction(self, command: ResolveInteraction) -> RunCommit:
        """按当前 interaction identity、response kind 与 revision/version 写入人工响应。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_run(command.run_id)
            if run.phase is not RunPhase.WAITING:
                raise IrisRunStateError("只有 waiting run 可以 resolve interaction")
            interaction = self._require_interaction(command.interaction_id)
            if run.pending_interaction_id != interaction.interaction_id:
                raise IrisRunConflictError("interaction 已不再属于 run 当前等待")
            if interaction.request.prompt.kind != command.response.kind:
                raise IrisRunConflictError("interaction response kind 不匹配")
            if interaction.status is InteractionStatus.RESOLVED:
                if interaction.response != command.response:
                    raise IrisRunConflictError("interaction 已保存不同 response")
                return self._current_commit(run, interaction=interaction)
            self._require_revision(run, command.expected_run_revision)
            if interaction.version != command.expected_interaction_version:
                raise IrisRunConflictError("interaction version 已变化")
            if interaction.status is not InteractionStatus.PENDING:
                raise IrisRunStateError("只有 pending interaction 可以 resolve")
            if interaction.expires_at is not None and command.now >= interaction.expires_at:
                raise IrisRunStateError(
                    "interaction 已过期", interaction_id=interaction.interaction_id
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
            updated = self._replace_run(
                run,
                revision=run.revision + 1,
                last_event_sequence=sequence,
                updated_at=command.now,
            )
            event = self._event(
                updated,
                RunEventKind.INTERACTION_RESOLVED,
                command.now,
                sequence=sequence,
                correlation_id=interaction.interaction_id,
            )
            result = project_result(updated, resolved)
            commit = RunCommit(
                run=updated,
                checkpoint=self._checkpoints.get(run.run_id),
                interaction=resolved,
                events=(event,),
                result=result,
            )
            self._runs[run.run_id] = deepcopy(updated)
            self._interactions[interaction.interaction_id] = deepcopy(resolved)
            self._events[run.run_id].append(deepcopy(event))
            self._results[run.run_id] = deepcopy(result)
            return deepcopy(commit)

    def request_cancellation(self, command: RequestCancellation) -> RunCommit:
        """记录首次取消意图，保持当前 activation 或 waiting interaction 与 lane。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_run(command.run_id)
            if run.phase is RunPhase.TERMINAL:
                raise IrisRunStateError("terminal run 不接受 cancellation request")
            if run.phase is RunPhase.ACTIVE:
                if command.activation_id != run.current_activation_id:
                    raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)
            elif command.activation_id is not None:
                raise IrisRunConflictError("waiting run 不应携带 activation fence")
            if run.cancellation_requested_at is not None:
                if run.cancellation_reason == command.reason:
                    interaction = (
                        self._require_interaction(run.pending_interaction_id)
                        if run.phase is RunPhase.WAITING
                        else None
                    )
                    return self._current_commit(run, interaction=interaction)
                raise IrisRunConflictError("cancellation 已由其他 command 请求", run_id=run.run_id)
            self._require_revision(run, command.expected_run_revision)
            checkpoint = self._require_checkpoint(run.run_id)
            sequence = run.last_event_sequence + 1
            event = self._event(
                run,
                RunEventKind.CANCELLATION_REQUESTED,
                command.now,
                sequence=sequence,
                activation_id=command.activation_id,
                payload={"reason": command.reason},
            )
            updated = self._replace_run(
                run,
                revision=run.revision + 1,
                cancellation_requested_at=command.now,
                cancellation_reason=command.reason,
                last_event_sequence=sequence,
                updated_at=command.now,
            )
            result = None
            if run.phase is RunPhase.WAITING:
                result = project_result(
                    updated, self._require_interaction(run.pending_interaction_id)
                )
                self._results[run.run_id] = deepcopy(result)
            commit = RunCommit(run=updated, checkpoint=checkpoint, events=(event,), result=result)
            self._runs[run.run_id] = deepcopy(updated)
            self._events[run.run_id].append(deepcopy(event))
            return deepcopy(commit)

    def finish_run(self, command: FinishRun) -> RunCommit:
        """将 active/waiting run 原子结算并释放 session lane。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_run(command.run_id)
            self._require_revision(run, command.expected_run_revision)
            if run.phase is RunPhase.TERMINAL:
                raise IrisRunStateError("terminal run 不接受进一步 mutation", run_id=run.run_id)
            self._require_lane(run)
            if run.phase is RunPhase.ACTIVE:
                if command.activation_id != run.current_activation_id:
                    raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)
            elif command.activation_id is not None:
                raise IrisRunConflictError("waiting run 不应携带 activation fence")
            if (
                command.stop_reason
                in {
                    RunStopReason.FAILED,
                    RunStopReason.OUTCOME_UNKNOWN,
                }
                and command.error is None
            ):
                raise IrisRunStateError("failed/outcome_unknown finish 必须包含 error")
            if command.stop_reason is RunStopReason.COMPLETED and command.error is not None:
                raise IrisRunStateError("completed finish 不能包含 error")

            interaction: HumanInteraction | None = None
            if run.phase is RunPhase.WAITING:
                close_reason = command.interaction_close_reason or command.stop_reason.value
                interaction = self._close_interaction(run, command.now, close_reason)
            if run.phase is RunPhase.ACTIVE:
                activation = self._require_activation(run.current_activation_id)
                outcome = self._activation_outcome(command.stop_reason)
                settled = settle_activation(
                    activation,
                    outcome=outcome,
                    ended_at=command.now,
                )
            else:
                activation = None
                settled = None
            checkpoint = self._require_checkpoint(run.run_id)
            closures = self._terminal_tool_closures(run, command.now)
            closure_messages = [message for _, _, message in closures]
            current_session = self._sessions.get(
                run.session_id,
                _empty_session(run.session_id),
            )
            updated_session = self._append_messages(current_session, closure_messages)
            updated_checkpoint = (
                checkpoint.model_copy(
                    deep=True,
                    update={"session_revision": updated_session.snapshot.revision},
                )
                if closure_messages
                else checkpoint
            )
            unknown_calls = [
                updated_call
                for current_call, updated_call, _ in closures
                if current_call.phase is ToolCallPhase.CLAIMED
            ]
            sequence = run.last_event_sequence + len(unknown_calls) + 1
            updated = self._replace_run(
                run,
                phase=RunPhase.TERMINAL,
                stop_reason=command.stop_reason,
                terminal_session_message_count=len(updated_session.snapshot.messages),
                terminal_compaction=updated_session.snapshot.compaction,
                revision=run.revision + 1,
                usage=add_model_failure_usage(run.usage, command.model_failure_usage),
                current_activation_id=None,
                pending_interaction_id=None,
                assistant_message=command.assistant_message,
                error=command.error,
                last_event_sequence=sequence,
                updated_at=command.now,
                finished_at=command.now,
            )
            unknown_events = tuple(
                self._event(
                    updated,
                    RunEventKind.TOOL_CALL_OUTCOME_UNKNOWN,
                    command.now,
                    sequence=run.last_event_sequence + index,
                    activation_id=record.claim_activation_id,
                    step_index=record.step_index,
                    correlation_id=record.tool_call_id,
                )
                for index, record in enumerate(unknown_calls, start=1)
            )
            terminal_event = self._event(
                updated,
                RunEventKind.RUN_TERMINAL,
                command.now,
                sequence=sequence,
                activation_id=command.activation_id,
                payload={"stop_reason": command.stop_reason.value},
            )
            result = project_result(updated)
            commit = RunCommit(
                run=updated,
                session_revision=updated_session.snapshot.revision if closure_messages else None,
                checkpoint=updated_checkpoint,
                interaction=interaction,
                events=(*unknown_events, terminal_event),
                result=result,
            )
            self._runs[run.run_id] = deepcopy(updated)
            if closure_messages:
                self._sessions[run.session_id] = updated_session
                self._checkpoints[run.run_id] = deepcopy(updated_checkpoint)
            self._lanes.pop(run.session_id, None)
            if activation is not None and settled is not None:
                self._activations[activation.activation_id] = deepcopy(settled)
            if interaction is not None:
                self._interactions[interaction.interaction_id] = deepcopy(interaction)
            for record in unknown_calls:
                self._set_tool_call(record)
            self._events[run.run_id].extend(deepcopy(commit.events))
            self._results[run.run_id] = deepcopy(result)
            return deepcopy(commit)

    def recover_active_run(self, command: RecoverActiveRun) -> RunCommit:
        """接管 safe/unknown 的新 fence，或完成已知正常结果。"""
        command = deepcopy(command)
        with self._lock:
            run = self._require_run(command.run_id)
            self._require_revision(run, command.expected_run_revision)
            if run.phase is not RunPhase.ACTIVE:
                raise IrisRunStateError("只有 active run 可以执行 active recovery")
            if run.current_activation_id != command.expected_activation_id:
                raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)
            checkpoint = self._require_checkpoint(run.run_id)
            if checkpoint.sequence != command.expected_checkpoint_sequence:
                raise IrisRunConflictError("checkpoint sequence 已变化", run_id=run.run_id)
            activation = self._require_activation(command.expected_activation_id)
            claimed = [
                item
                for item in self._tool_calls.values()
                if item.run_id == run.run_id and item.phase is ToolCallPhase.CLAIMED
            ]
            if command.recovery_disposition is RecoveryDisposition.RESUME and claimed:
                raise IrisRunRecoveryError(
                    "safe recovery 不能重放 unresolved durable claim", run_id=run.run_id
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
            abandoned_event = self._event(
                run,
                RunEventKind.ACTIVATION_ABANDONED,
                command.now,
                sequence=first_sequence,
                activation_id=activation.activation_id,
            )
            terminal_closures = (
                self._terminal_tool_closures(run, command.now)
                if command.recovery_disposition is RecoveryDisposition.FINALIZE
                else []
            )
            closure_messages = [message for _, _, message in terminal_closures]
            terminal_message_count = (
                len(self._sessions[run.session_id].snapshot.messages) + len(closure_messages)
                if command.recovery_disposition is RecoveryDisposition.FINALIZE
                else None
            )
            updated_session: _MemorySession | None = None
            terminal_checkpoint = checkpoint
            if closure_messages:
                current_session = self._sessions.get(
                    run.session_id,
                    _empty_session(run.session_id),
                )
                updated_session = self._append_messages(current_session, closure_messages)
                terminal_checkpoint = checkpoint.model_copy(
                    deep=True,
                    update={"session_revision": updated_session.snapshot.revision},
                )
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
                updated = self._replace_run(
                    run,
                    phase=RunPhase.TERMINAL,
                    stop_reason=RunStopReason.COMPLETED,
                    terminal_session_message_count=terminal_message_count,
                    terminal_compaction=self._sessions[run.session_id].snapshot.compaction,
                    revision=run.revision + 1,
                    current_activation_id=None,
                    last_event_sequence=terminal_sequence,
                    updated_at=command.now,
                    finished_at=command.now,
                )
                terminal_event = self._event(
                    updated,
                    RunEventKind.RUN_TERMINAL,
                    command.now,
                    sequence=terminal_sequence,
                    payload={"stop_reason": RunStopReason.COMPLETED.value},
                )
                events = (abandoned_event, terminal_event)
                result = project_result(updated)
                commit = RunCommit(
                    run=updated,
                    session_revision=(
                        updated_session.snapshot.revision if updated_session is not None else None
                    ),
                    checkpoint=terminal_checkpoint,
                    events=events,
                    result=result,
                )
                self._lanes.pop(run.session_id, None)
                self._results[run.run_id] = deepcopy(result)
            else:
                new_activation_id = cast(str, command.new_activation_id)
                if new_activation_id in self._activations:
                    raise IrisRunConflictError(
                        "activation_id 已存在", activation_id=new_activation_id
                    )
                ordinal = 1 + max(
                    (
                        item.ordinal
                        for item in self._activations.values()
                        if item.run_id == run.run_id
                    ),
                    default=0,
                )
                activation_next = ActivationRecord(
                    activation_id=new_activation_id,
                    run_id=run.run_id,
                    ordinal=ordinal,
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
                updated = self._replace_run(
                    run,
                    revision=run.revision + 1,
                    current_activation_id=activation_next.activation_id,
                    checkpoint_sequence=rebound.sequence,
                    last_event_sequence=start_sequence,
                    updated_at=command.now,
                )
                start_event = self._event(
                    updated,
                    RunEventKind.ACTIVATION_STARTED,
                    command.now,
                    sequence=start_sequence,
                    activation_id=activation_next.activation_id,
                )
                events = (abandoned_event, start_event)
                result = None
                commit = RunCommit(run=updated, checkpoint=rebound, events=events)
                self._activations[activation_next.activation_id] = deepcopy(activation_next)
                self._checkpoints[run.run_id] = deepcopy(rebound)
            self._runs[run.run_id] = deepcopy(updated)
            if updated_session is not None:
                self._sessions[run.session_id] = updated_session
                self._checkpoints[run.run_id] = deepcopy(terminal_checkpoint)
            self._activations[activation.activation_id] = deepcopy(abandoned)
            self._events[run.run_id].extend(deepcopy(list(events)))
            return deepcopy(commit)

    def load_run(self, run_id: str) -> RunRecord | None:
        """按 ID 返回 copy-isolated run record。"""
        with self._lock:
            return deepcopy(self._runs.get(run_id))

    def load_run_control(self, run_id: str) -> RunControlSnapshot | None:
        """返回 activation/cancellation 判断所需的最小 run 投影。"""
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            return RunControlSnapshot(
                run_id=run.run_id,
                session_id=run.session_id,
                phase=run.phase,
                revision=run.revision,
                current_activation_id=run.current_activation_id,
                cancellation_requested_at=run.cancellation_requested_at,
                cancellation_reason=run.cancellation_reason,
                last_event_sequence=run.last_event_sequence,
                updated_at=run.updated_at,
            )

    def load_session(self, session_id: str) -> SessionSnapshot:
        """返回 session snapshot；缺失 session 表示 revision 0 的空历史。"""
        with self._lock:
            return deepcopy(self._sessions.get(session_id, _empty_session(session_id)).snapshot)

    def load_session_header(self, session_id: str) -> SessionHeader:
        """只复制输入准备需要的窗口，不遍历原文或发现状态。"""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return SessionHeader(session_id, 0, 0, None)
            snapshot = session.snapshot
            return SessionHeader(
                session_id,
                snapshot.revision,
                len(snapshot.messages),
                deepcopy(snapshot.context_window),
            )

    def load_run_context(
        self, run_id: str, *, include_tool_discovery: bool
    ) -> SessionContextSnapshot:
        """在同一锁内只复制未覆盖后缀与当前 run 的保护原文。"""
        with self._lock:
            run = self._require_run(run_id)
            session = self._sessions[run.session_id]
            snapshot = session.snapshot
            count = len(snapshot.messages)
            start = snapshot.compaction.covered_message_count if snapshot.compaction else 0
            initial = run.initial_session_message_count
            protected = protected_run_indices(
                initial,
                count,
                snapshot.messages[initial] if initial < count else None,
                session.read_state.last_ordinary_user_index,
            )
            return SessionContextSnapshot(
                header=SessionHeader(
                    run.session_id, snapshot.revision, count, deepcopy(snapshot.context_window)
                ),
                compaction=deepcopy(snapshot.compaction),
                raw_tail=deepcopy(tuple(snapshot.messages[start:])),
                protected_indices=protected,
                protected_prefix_messages=deepcopy(
                    tuple((index, snapshot.messages[index]) for index in protected if index < start)
                ),
                tool_discovery=(
                    deepcopy(session.read_state.tool_discovery) if include_tool_discovery else None
                ),
            )

    def load_session_revision(self, session_id: str) -> int:
        """只读 store-owned session 的 revision；不存在时返回 0。"""
        with self._lock:
            session = self._sessions.get(session_id)
            return session.snapshot.revision if session is not None else 0

    def read_session_messages(
        self, session_id: str, *, start: int, limit: int
    ) -> SessionMessagePage:
        """在同一锁内复制指定原文页，隔离返回消息与 store-owned facts。"""
        if start < 0 or limit <= 0:
            raise IrisRunStateError("消息分页要求 start >= 0 且 limit > 0")
        with self._lock:
            session = self._sessions.get(session_id)
            messages = session.snapshot.messages if session is not None else []
            end = min(start + limit, len(messages))
            return SessionMessagePage(
                items=tuple(enumerate(deepcopy(messages[start:end]), start=start)),
                next_index=end if end < len(messages) else None,
                total_count=len(messages),
            )

    def list_sessions(self, *, after: SessionCursor | None = None, limit: int = 50) -> SessionPage:
        """在同一锁内按最新运行降序读取根会话摘要。"""
        if limit <= 0:
            raise IrisRunStateError("limit 必须大于 0", limit=limit)
        with self._lock:
            children = {
                self._runs[link.child_run_id].session_id for link in self._subagent_links.values()
            }
            latest: dict[str, RunRecord] = {}
            for run in self._runs.values():
                prior = latest.get(run.session_id)
                if prior is None or (run.created_at, run.run_id) > (prior.created_at, prior.run_id):
                    latest[run.session_id] = run
            rows: list[SessionSummary] = []
            for session_id, session in self._sessions.items():
                if session_id in children:
                    continue
                last = latest.get(session_id)
                key = (
                    last.created_at if last is not None else datetime.min.replace(tzinfo=UTC),
                    session_id,
                )
                if after is not None and key >= (
                    after.latest_run_at or datetime.min.replace(tzinfo=UTC),
                    after.session_id,
                ):
                    continue
                rows.append(
                    SessionSummary(
                        session_id,
                        session.snapshot.revision,
                        len(session.snapshot.messages),
                        self._lanes.get(session_id),
                        last.run_id if last is not None else None,
                        last.created_at if last is not None else None,
                        session.snapshot.forked_from_run_id,
                    )
                )
            rows.sort(
                key=lambda item: (
                    item.latest_run_at or datetime.min.replace(tzinfo=UTC),
                    item.session_id,
                ),
                reverse=True,
            )
            return session_page(rows[: limit + 1], limit)

    def list_runs(
        self, session_id: str, *, after: RunCursor | None = None, limit: int = 50
    ) -> RunPage:
        """包含全部 phase；不加载会话正文。"""
        if limit <= 0:
            raise IrisRunStateError("limit 必须大于 0", limit=limit)
        with self._lock:
            records = sorted(
                (
                    run
                    for run in self._runs.values()
                    if run.session_id == session_id
                    and (
                        after is None
                        or (run.created_at, run.run_id) > (after.created_at, after.run_id)
                    )
                ),
                key=lambda run: (run.created_at, run.run_id),
            )
            return run_page([snapshot_run(deepcopy(run)) for run in records[: limit + 1]], limit)

    def list_child_runs(
        self, parent_run_id: str, *, after: RunCursor | None = None, limit: int = 50
    ) -> ChildRunPage:
        """读取直接 child 及 admission 已保存的 selector。"""
        if limit <= 0:
            raise IrisRunStateError("limit 必须大于 0", limit=limit)
        with self._lock:
            rows = []
            for link in self._subagent_links.values():
                if link.parent_run_id != parent_run_id:
                    continue
                run = self._runs[link.child_run_id]
                if after is None or (run.created_at, run.run_id) > (after.created_at, after.run_id):
                    rows.append(
                        ChildRunSummary(
                            snapshot_run(deepcopy(run)),
                            parent_run_id,
                            link.parent_tool_call_id,
                            link.agent_selector,
                        )
                    )
            rows.sort(key=lambda item: (item.run.created_at, item.run.run_id))
            return child_run_page(rows[: limit + 1], limit)

    def load_run_message_slice(
        self, run_id: str, after_count: int = 0, *, limit: int = 128
    ) -> RunMessageSlice:
        """在同一锁内复制至多 limit 条本 run 消息，排除继承前缀与后续 run。"""
        with self._lock:
            run = self._require_run(run_id)
            messages = self._sessions[run.session_id].snapshot.messages
            start, end = run_message_slice_bounds(
                run, session_message_count=len(messages), after_count=after_count, limit=limit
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
                messages=tuple(deepcopy(messages[start:end])),
            )

    def list_fork_points(
        self,
        session_id: str,
        *,
        after: ForkPointCursor | None = None,
        limit: int = 50,
    ) -> ForkPointPage:
        """按创建时间分页返回顶层终态节点，先筛选再限制条数。

        Args:
            session_id: 要浏览的会话。
            after: 上一页返回的游标，省略时从头开始。
            limit: 本页最多返回的条数，必须大于零。

        Returns:
            分支点及下一页游标；没有合格节点时返回空页。
        """
        if limit <= 0:
            raise IrisRunStateError("limit 必须大于 0", limit=limit)
        with self._lock:
            child_run_ids = {link.child_run_id for link in self._subagent_links.values()}
            runs = sorted(
                (
                    run
                    for run in self._runs.values()
                    if run.session_id == session_id
                    and run.phase is RunPhase.TERMINAL
                    and run.run_id not in child_run_ids
                    and (
                        after is None
                        or (run.created_at, run.run_id) > (after.created_at, after.run_id)
                    )
                ),
                key=lambda run: (run.created_at, run.run_id),
            )
            return build_fork_point_page(
                [project_fork_point(run) for run in runs[: limit + 1]], limit=limit
            )

    def load_session_at_run(self, source_run_id: str) -> RunHistorySnapshot:
        """在同一锁内读取合格来源的完整历史前缀，返回独立消息副本。"""
        with self._lock:
            run = self._load_fork_source(source_run_id)
            point = project_fork_point(run)
            messages = self._sessions[run.session_id].snapshot.messages[: point.message_count]
            return RunHistorySnapshot(point=point, messages=tuple(deepcopy(messages)))

    def fork_session(self, command: ForkSession) -> SessionSnapshot:
        """原子复制历史前缀至新 session，源会话可继续运行。

        Args:
            command: 来源、全新目标身份与创建时间。

        Returns:
            revision 为零、包含直接来源的新会话快照。

        Raises:
            IrisRunNotFoundError: 来源 run 不存在。
            IrisRunStateError: 来源不是 terminal 顶层 run。
            IrisRunConflictError: 目标 session 已存在。
        """
        with self._lock:
            run = self._load_fork_source(command.source_run_id)
            if command.target_session_id in self._sessions:
                raise IrisRunConflictError(
                    "目标 session 已存在", session_id=command.target_session_id
                )
            point = project_fork_point(run)
            branch = SessionSnapshot.model_construct(
                session_id=command.target_session_id,
                revision=0,
                messages=deepcopy(
                    self._sessions[run.session_id].snapshot.messages[: point.message_count]
                ),
                forked_from_run_id=run.run_id,
                compaction=run.terminal_compaction,
                context_window=None,
            )
            self._sessions[branch.session_id] = _MemorySession(
                branch, advance_session_read_state(SessionReadState(), 0, branch.messages)
            )
            return deepcopy(branch)

    def _load_fork_source(self, source_run_id: str) -> RunRecord:
        """复用调用方持有的锁，在唯一来源操作边界检查资格。"""
        run = self._require_run(source_run_id)
        validate_fork_source(
            run,
            is_child=any(
                link.child_run_id == source_run_id for link in self._subagent_links.values()
            ),
        )
        return run

    def load_session_lane(self, session_id: str) -> str | None:
        """返回当前 session 的 non-terminal lane owner。"""
        with self._lock:
            return self._lanes.get(session_id)

    def load_interaction(self, interaction_id: str) -> HumanInteraction | None:
        """按 ID 返回 copy-isolated interaction。"""
        with self._lock:
            return deepcopy(self._interactions.get(interaction_id))

    def load_checkpoint(self, run_id: str) -> RunCheckpoint | None:
        """返回 run 的 current checkpoint。"""
        with self._lock:
            return deepcopy(self._checkpoints.get(run_id))

    def load_tool_call(
        self,
        run_id: str,
        tool_call_id: str,
    ) -> RunToolCallRecord | None:
        """按 composite identity 返回 copy-isolated tool call。"""
        with self._lock:
            return deepcopy(self._tool_calls.get((run_id, tool_call_id)))

    def list_tool_calls(
        self, run_id: str, *, step_index: int | None = None
    ) -> list[RunToolCallRecord]:
        """按 step/ordinal 返回工具事实，可限定为一个模型步。"""
        with self._lock:
            if run_id not in self._runs:
                raise IrisRunNotFoundError("run 不存在", run_id=run_id)
            calls = [
                self._tool_calls[(run_id, tool_call_id)]
                for tool_call_id in self._tool_call_ids_by_run.get(run_id, ())
            ]
            if step_index is not None:
                calls = [call for call in calls if call.step_index == step_index]
            return deepcopy(sorted(calls, key=lambda item: (item.step_index, item.ordinal)))

    def load_result(self, run_id: str) -> RunResult | None:
        """Active run 返回 ``None``；waiting/terminal 返回 durable result。"""
        with self._lock:
            if run_id not in self._runs:
                return None
            return deepcopy(self._results.get(run_id))

    def list_events(
        self,
        run_id: str,
        after_sequence: int = 0,
        *,
        limit: int | None = None,
    ) -> list[RunEvent]:
        """按 sequence 返回游标后的 durable events，可限制返回条数。"""
        if after_sequence < 0:
            raise IrisRunStateError("after_sequence 不能小于 0", after_sequence=after_sequence)
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
        ):
            raise IrisRunStateError("limit 必须是正整数", limit=limit)
        with self._lock:
            if run_id not in self._runs:
                raise IrisRunNotFoundError("run 不存在", run_id=run_id)
            events = self._events[run_id]
            start = bisect_right(events, after_sequence, key=lambda event: event.sequence)
            stop = None if limit is None else start + limit
            return deepcopy(events[start:stop])

    def _require_run(self, run_id: str) -> RunRecord:
        run = self._runs.get(run_id)
        if run is None:
            raise IrisRunNotFoundError("run 不存在", run_id=run_id)
        return run

    def _require_checkpoint(self, run_id: str) -> RunCheckpoint:
        checkpoint = self._checkpoints.get(run_id)
        if checkpoint is None:
            raise IrisRunStateError("run 不存在 current checkpoint", run_id=run_id)
        return checkpoint

    def _require_activation(self, activation_id: str | None) -> ActivationRecord:
        if activation_id is None or activation_id not in self._activations:
            raise IrisRunConflictError(
                "activation 不存在或 fence 已变化", activation_id=activation_id
            )
        return self._activations[activation_id]

    def _require_interaction(self, interaction_id: str | None) -> HumanInteraction:
        if interaction_id is None or interaction_id not in self._interactions:
            raise IrisRunConflictError("interaction 不存在或已变化", interaction_id=interaction_id)
        return self._interactions[interaction_id]

    def _require_tool_call(self, run_id: str, tool_call_id: str) -> RunToolCallRecord:
        tool_call = self._tool_calls.get((run_id, tool_call_id))
        if tool_call is None:
            raise IrisRunNotFoundError("tool call 不存在", run_id=run_id, tool_call_id=tool_call_id)
        return tool_call

    def _set_tool_call(self, record: RunToolCallRecord) -> None:
        """写入权威 tool fact，并在首次插入时登记 per-run identity。"""
        key = (record.run_id, record.tool_call_id)
        if key not in self._tool_calls:
            self._tool_call_ids_by_run.setdefault(record.run_id, []).append(record.tool_call_id)
        self._tool_calls[key] = deepcopy(record)

    @staticmethod
    def _require_revision(run: RunRecord, expected: int) -> None:
        if run.revision != expected:
            raise IrisRunConflictError(
                "run revision 已变化", run_id=run.run_id, expected=expected, actual=run.revision
            )

    def _require_active(self, command: _ActiveCommand) -> RunRecord:
        run = self._require_run(command.run_id)
        self._require_revision(run, command.expected_run_revision)
        if run.phase is RunPhase.TERMINAL:
            raise IrisRunStateError("terminal run 不接受进一步 mutation", run_id=run.run_id)
        if run.phase is not RunPhase.ACTIVE:
            raise IrisRunStateError("command 要求 active run", run_id=run.run_id)
        if run.current_activation_id != command.activation_id:
            raise IrisRunConflictError("activation fence 已变化", run_id=run.run_id)
        self._require_lane(run)
        return run

    def _require_lane(self, run: RunRecord) -> None:
        if self._lanes.get(run.session_id) != run.run_id:
            raise IrisRunConflictError("session lane owner 已变化", run_id=run.run_id)

    def _require_history_preconditions(
        self,
        run: RunRecord,
        expected_session_revision: int,
    ) -> _MemorySession:
        session = self._sessions.get(run.session_id, _empty_session(run.session_id))
        if session.snapshot.revision != expected_session_revision:
            raise IrisRunConflictError(
                "session revision 已变化",
                session_id=run.session_id,
                expected=expected_session_revision,
                actual=session.snapshot.revision,
            )
        return session

    @staticmethod
    def _append_messages(session: _MemorySession, delta: list[Msg]) -> _MemorySession:
        """构造原文与派生状态候选，由 mutation 完成检查后一起安装。"""
        if not delta:
            return session
        snapshot = session.snapshot
        return _MemorySession(
            snapshot=snapshot.model_copy(
                update={
                    "revision": snapshot.revision + 1,
                    "messages": [*snapshot.messages, *deepcopy(delta)],
                }
            ),
            read_state=advance_session_read_state(
                session.read_state, len(snapshot.messages), delta
            ),
        )

    @staticmethod
    def _replace_run(run: RunRecord, **changes: Any) -> RunRecord:
        return replace_run(run, **changes)

    @staticmethod
    def _event(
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

    @staticmethod
    def _validate_checkpoint_replacement(
        run: RunRecord,
        current: RunCheckpoint,
        replacement: RunCheckpoint,
        activation_id: str,
        session_revision: int,
        usage: RunUsage,
    ) -> None:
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

    def _validate_prepared_calls(
        self,
        run: RunRecord,
        calls: list[RunToolCallRecord],
    ) -> list[RunToolCallRecord]:
        identities: set[str] = set()
        result: list[RunToolCallRecord] = []
        for tool_call in calls:
            if tool_call.run_id != run.run_id or tool_call.phase is not ToolCallPhase.PREPARED:
                raise IrisRunStateError("prepared tool call 的 run/phase 不一致")
            if (
                tool_call.tool_call_id in identities
                or (
                    run.run_id,
                    tool_call.tool_call_id,
                )
                in self._tool_calls
            ):
                raise IrisRunConflictError(
                    "tool_call_id 已存在", tool_call_id=tool_call.tool_call_id
                )
            identities.add(tool_call.tool_call_id)
            result.append(deepcopy(tool_call))
        return result

    @staticmethod
    def _validate_pending_interaction(run: RunRecord, interaction: HumanInteraction) -> None:
        if interaction.run_id != run.run_id or interaction.session_id != run.session_id:
            raise IrisRunConflictError("interaction run/session identity 不匹配")
        if interaction.status is not InteractionStatus.PENDING:
            raise IrisRunStateError("suspend command 必须包含 pending interaction")
        if interaction.response is not None:
            raise IrisRunStateError("pending interaction 不能包含 response")

    def _close_interaction(
        self,
        run: RunRecord,
        now: datetime,
        reason: str,
    ) -> HumanInteraction:
        interaction = self._require_interaction(run.pending_interaction_id)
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

    def _terminal_tool_closures(
        self,
        run: RunRecord,
        now: datetime,
    ) -> list[tuple[RunToolCallRecord, RunToolCallRecord, Msg]]:
        """构造当前 run 所有未闭合 tool call 的 fact/message。"""
        records = sorted(
            (
                record
                for record in self._tool_calls.values()
                if record.run_id == run.run_id
                and record.phase in {ToolCallPhase.PREPARED, ToolCallPhase.CLAIMED}
            ),
            key=lambda record: (record.step_index, record.ordinal),
        )
        return [(record, *build_terminal_tool_closure(record, now=now)) for record in records]

    @staticmethod
    def _activation_outcome(stop_reason: RunStopReason) -> ActivationOutcome:
        return {
            RunStopReason.COMPLETED: ActivationOutcome.COMPLETED,
            RunStopReason.CANCELLED: ActivationOutcome.CANCELLED,
            RunStopReason.OUTCOME_UNKNOWN: ActivationOutcome.OUTCOME_UNKNOWN,
        }.get(stop_reason, ActivationOutcome.FAILED)

    def _is_interaction_result(
        self,
        tool_call: RunToolCallRecord,
        result: ToolResult,
    ) -> bool:
        if tool_call.interaction_id is None:
            return False
        interaction = self._interactions.get(tool_call.interaction_id)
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

    def _current_commit(
        self,
        run: RunRecord,
        *,
        interaction: HumanInteraction | None = None,
    ) -> RunCommit:
        return deepcopy(
            RunCommit(
                run=run,
                checkpoint=self._checkpoints.get(run.run_id),
                interaction=interaction,
                events=(),
                result=self._results.get(run.run_id),
            )
        )


__all__ = ["InMemoryLifecycleStore"]
