"""一个会话的串行准入、输入队列和事件交付；持久事实由 Runner 管理。"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Literal

import pydantic as p

from ..exceptions import IrisCommandCleanupError, IrisRunNotFoundError, IrisRunStateError
from ..goal.models import GoalChanged
from ..goal.session import GoalSession
from ..hitl import HumanInteractionResponse, InteractionStatus
from ..lifecycle import (
    AgentRunOptions,
    AgentRunRequest,
    RunControlSnapshot,
    RunEvent,
    RunEventKind,
    RunPhase,
    RunResult,
    RunSnapshot,
)
from ..lifecycle.models import normalize_run_input
from ..message import DataBlock, Msg
from ..runtime import SteeringInput
from ._goal import _GoalControl
from .recovery_point import recovery_internal_operation, recovery_operation
from .runner import AgentRunner

if TYPE_CHECKING:
    from .streaming import CommandCleanupFailed, LivePublisher

logger = logging.getLogger(__name__)
type _RunTask = asyncio.Task[RunResult]
type SubmissionMode = Literal["steer", "follow_up"]
type SubmissionFailureReason = Literal[
    "target_terminal", "target_cancelling", "session_closed", "commit_failed", "start_failed"
]
_INPUT_ADAPTER = p.TypeAdapter(str | list[DataBlock])


def _validate_text(value: str, info: p.ValidationInfo) -> str:
    if not (text := value.strip()):
        raise ValueError(f"{info.field_name} 不能为空")
    return text


_RequiredText = Annotated[str, p.AfterValidator(_validate_text)]

class SubmitReceipt(p.BaseModel):
    """空闲会话直接创建 Run，忙碌会话接收排队输入。"""
    model_config = p.ConfigDict(frozen=True, extra="forbid")
    submission_id: _RequiredText
    run_id: _RequiredText
    mode: SubmissionMode | None
    state: Literal["pending", "delivered"]

    @p.model_validator(mode="after")
    def _validate_state(self) -> SubmitReceipt:
        if (self.mode is None) != (self.state == "delivered"):
            raise ValueError("idle receipt 必须 delivered，busy receipt 必须 pending")
        return self

class SubmissionEvent(p.BaseModel):
    """排队输入的状态变化，仅在当前进程投递。"""
    model_config = p.ConfigDict(frozen=True, extra="forbid")
    submission_id: _RequiredText
    run_id: _RequiredText
    mode: SubmissionMode
    state: Literal["pending", "delivered", "failed"]
    reason: SubmissionFailureReason | None = None

    @p.model_validator(mode="after")
    def _validate_reason(self) -> SubmissionEvent:
        if (self.state == "failed") != (self.reason is not None):
            raise ValueError("仅 failed submission event 必须包含 reason")
        return self

class ResumeReceipt(p.BaseModel):
    """HITL 恢复已接纳的即时回执。"""
    model_config = p.ConfigDict(frozen=True, extra="forbid")
    run_id: str
    interaction_id: str

@dataclass(frozen=True, slots=True)
class RestoreReceipt:
    """显式接管 Run 后的处理结果。"""
    run_id: str
    disposition: Literal["already_managed", "attached_waiting", "recovery_started", "settled"]


type SessionEvent = RunEvent | SubmissionEvent | GoalChanged

@dataclass(frozen=True, slots=True)
class _PendingInput:
    """已接纳的输入，follow-up 在入队时分配新的 Run 标识。"""
    submission_id: str
    input: str | list[DataBlock]
    mode: SubmissionMode
    run_id: str
    options: AgentRunOptions | None

@dataclass(slots=True)
class _Cursor:
    """每个 Run 只记录交付进度和已知的持久事件上界。"""
    sent: int
    seen: int
    settled: bool = False

@dataclass(slots=True)
class _MixedEvents:
    """输入事件按入队时的进度排序，Goal 合并到最新一条，持久事件分页回读。"""
    runner: AgentRunner
    capacity: int
    runs: int
    released: Callable[[], None]
    _run_trackers: dict[str, _Cursor] = field(default_factory=dict)
    pending: deque[tuple[SubmissionEvent, dict[str, int]]] = field(default_factory=deque)
    reserved: int = 0
    page: deque[RunEvent] = field(default_factory=deque)
    goal: GoalChanged | None = None
    barriers: set[str] = field(default_factory=set)
    wakeup: asyncio.Queue[None] = field(default_factory=lambda: asyncio.Queue(maxsize=1))
    closed: bool = False

    def _notify(self) -> None:
        if self.wakeup.empty():
            self.wakeup.put_nowait(None)

    def try_register_run(self, run_id: str, *, after_sequence: int) -> bool:
        """从当前进度开始观察，容量用尽时暂停新 Run。"""
        if len(self._run_trackers) >= self.runs:
            return False
        self._run_trackers[run_id] = _Cursor(after_sequence, after_sequence)
        return True

    def discard_run(self, run_id: str) -> None:
        """释放尚未创建或已交付完毕的 Run。"""
        if self._run_trackers.pop(run_id, None):
            self.barriers.discard(run_id)
            self.released()

    def observe_run_event(self, event: RunEvent) -> None:
        """合并来自 Runner 的增量通知和补发。"""
        self.advance(event.run_id, event.sequence, event.kind is RunEventKind.RUN_TERMINAL)

    def advance(self, run_id: str, sequence: int, settled: bool) -> None:
        """普通执行和直接取消均按持久序号推进，同一事实最多交付一次。"""
        if not self.closed and (cursor := self._run_trackers.get(run_id)):
            cursor.settled |= settled
            cursor.seen = max(cursor.seen, sequence)
            if cursor.settled and cursor.sent == cursor.seen:
                self.discard_run(run_id)
            self._notify()

    def add(self, event: SubmissionEvent | GoalChanged) -> None:
        """每次 pending 同时预留一次 delivered 或 failed 的空间。"""
        runs = self._run_trackers.items()
        if isinstance(event, GoalChanged):
            self.goal = event
            self.barriers.update(key for key, c in runs if c.settled)
        else:
            self.reserved += 1 if event.state == "pending" else -1
            self.pending.append((event, {key: c.seen for key, c in runs if c.seen > c.sent}))
        self._notify()

    async def __aiter__(self) -> AsyncIterator[SessionEvent]:
        """先交付排在输入前的持久事实，目标变化只需等待旧轮终态。"""
        while True:
            limits = self.pending[0][1] if self.pending else None
            for key, cursor in self._run_trackers.items():
                end = cursor.seen if limits is None else limits.get(key, 0)
                if end > cursor.sent:
                    break
            else:
                if self.pending:
                    yield self.pending.popleft()[0]
                    continue
                if self.goal is None:
                    if self.closed:
                        return
                    await self.wakeup.get()
                    self.wakeup.task_done()
                    continue
            if self.goal is not None and not self.barriers:
                event, self.goal = self.goal, None
                yield event
                continue
            if not self.page:
                limit = min(64, end - cursor.sent)
                self.page.extend(self.runner.list_events(key, cursor.sent, limit=limit))
                if not self.page:
                    raise IrisRunStateError("durable event watermark 无法从 store 补齐", run_id=key)
            row = self.page.popleft()
            cursor.sent = row.sequence
            if cursor.settled and cursor.sent == cursor.seen:
                self.discard_run(key)
            yield row

    def close(self) -> None:
        """停止观察并唤醒消费者排空。"""
        for run_id in tuple(self._run_trackers):
            self.advance(run_id, 0, True)
        self.closed = True
        self._notify()

@dataclass(slots=True)
class _SessionSteeringPort:
    """只在当前激活的安全边界取出 steer，持久提交后确认。"""
    manager: SessionManager
    claimed: dict[str, _PendingInput] = field(default_factory=dict)

    async def claim(self, run_id: str, activation_id: str) -> SteeringInput | None:
        """在锁内核对激活和取消状态。"""
        manager = self.manager
        async with manager._lock:
            if manager._closed or manager._current_run_id != run_id or not manager._steer:
                return None
            run = manager._runner.get_run_control(run_id)
            if (
                run.phase is not RunPhase.ACTIVE or run.current_activation_id != activation_id
                or run.cancellation_requested_at is not None or manager._steer[0].run_id != run_id
            ):
                return None
            item = manager._steer.popleft()
            self.claimed[item.submission_id] = item
            return SteeringInput.model_construct(
                submission_id=item.submission_id,
                message=Msg.user(
                    item.input, metadata={"submission_id": item.submission_id, "mode": "steer"}
                ),
            )

    def acknowledge(self, submission_id: str) -> None:
        """确认输入已持久化。"""
        self.manager._emit(self.claimed.pop(submission_id), "delivered")

    def fail(self, submission_id: str, reason: str) -> None:
        """确认输入提交失败。"""
        self.manager._emit(self.claimed.pop(submission_id), "failed", "commit_failed")

class SessionManager:
    """绑定一个 Runner 和会话，串行接纳输入、恢复、取消和关闭。"""
    def __init__(
        self, runner: AgentRunner, session_id: str, *,
        max_pending_steer: int = 64, max_pending_follow_up: int = 64,
        max_buffered_submission_events: int = 256, max_tracked_durable_runs: int = 64,
        submission_publisher: LivePublisher | None = None,
        observation_mode: Literal["mixed", "broker_only"] = "mixed",
    ) -> None:
        self._session_id = session_id.strip()
        if not self._session_id:
            raise IrisRunStateError("session_id 不能为空")
        if observation_mode == "broker_only" and submission_publisher is None:
            raise IrisRunStateError("broker_only observation 需要 submission_publisher")
        if min(max_pending_steer, max_pending_follow_up, max_buffered_submission_events,
               max_tracked_durable_runs) <= 0:
            raise ValueError("SessionManager 容量必须是正数")

        self._runner = runner
        self._recovery = runner._recovery
        self._submission_publisher = submission_publisher
        self._lock = asyncio.Lock()
        self._steer: deque[_PendingInput] = deque(maxlen=max_pending_steer)
        self._follow_up: deque[_PendingInput] = deque(maxlen=max_pending_follow_up)
        self._admitting: _PendingInput | None = None
        self._steering = _SessionSteeringPort(self)
        self._current_run_id: str | None = None
        self._current_task: _RunTask | None = None
        self._interrupt_task: _RunTask | None = None
        self._managed_tasks: set[_RunTask] = set()
        self._closed = self._close_complete = self._cancel_on_close = False
        self._close_task: asyncio.Task[None] | None = None
        self._admission_wakeup = asyncio.Event()
        self._maintenance_handoffs: set[str] = set()
        self._tracker_reconcile_task: asyncio.Task[None] | None = None
        self._event_consumer_started = False
        self._event_buffer = (
            _MixedEvents(runner, max_buffered_submission_events,
                         max_tracked_durable_runs, self._schedule_tracker_reconcile)
            if observation_mode == "mixed" else None
        )
        self._fact_callback = self._on_run_fact if self._recovery or runner._goal_service else None
        if self._fact_callback:
            runner._register_session_fact_callback(self._session_id, self._fact_callback)
        self._goal_control = (
            _GoalControl(self, runner._goal_service) if runner._goal_service is not None else None
        )
        self.goal: GoalSession | None = self._goal_control.api if self._goal_control else None
        runner._hook_lifecycle.subscribe(self._session_id, self._on_finished)

    @recovery_operation
    async def submit(
        self, input: str | list[DataBlock], *, mode: SubmissionMode | Literal["auto"] | None = None,
        options: AgentRunOptions | None = None,
    ) -> SubmitReceipt:
        """空闲时创建 Run，忙时 auto 路由到 steer，follow_up 在当前 Run 结束后执行。"""
        try:
            content = normalize_run_input(_INPUT_ADAPTER.validate_python(input))
        except ValueError as exc:
            raise IrisRunStateError("input 必须包含有效文字或图片") from exc
        hooks = self._runner._hook_lifecycle
        while True:
            async with self._lock:
                self._require_open()
                if hooks.admission_error:
                    raise hooks.admission_error
                current = await self._reconcile_locked()
                if mode in (None, "auto") and hooks.has_pending(self._session_id):
                    self._admission_wakeup.clear()
                else:
                    return await self._submit_locked(content, mode, options, current)
            await self._admission_wakeup.wait()

    async def _submit_locked(
        self, content: str | list[DataBlock], mode: SubmissionMode | Literal["auto"] | None,
        options: AgentRunOptions | None, current: RunControlSnapshot | None,
    ) -> SubmitReceipt:
        run_id = self._current_run_id
        buffer = self._event_buffer
        submission_id = f"sub_{uuid.uuid4().hex}"
        if run_id is None:
            if mode not in (None, "auto"):
                raise IrisRunStateError("idle submit 的 mode 必须为 None")
            if self._goal_control:
                self._goal_control.cancel_candidate()
            run_id = self._new_run_id()
            if buffer and not buffer.try_register_run(run_id, after_sequence=0):
                raise IrisRunStateError("durable run tracker 容量已满")
            await self._start(run_id, content, options)
            return SubmitReceipt.model_construct(
                submission_id=submission_id, run_id=run_id, mode=None, state="delivered"
            )
        if mode == "auto":
            mode, options = "steer", None
        if mode not in ("steer", "follow_up"):
            raise IrisRunStateError("busy submit 必须显式提供 steer 或 follow_up mode")
        if mode == "steer" and options is not None:
            raise IrisRunStateError("steer mode 不接受 options")
        if current is None:
            raise IrisRunStateError("current run admission 尚未完成")
        if mode == "steer":
            if current.phase is RunPhase.TERMINAL:
                raise IrisRunStateError("terminal run 不接受新的 steer input")
            if current.cancellation_requested_at is not None:
                self._fail(self._steer, "target_cancelling")
                raise IrisRunStateError("cancelling run 不接受新的 steer input")
            queue = self._steer
        else:
            queue = self._follow_up
            run_id = self._new_run_id()
        if len(queue) == queue.maxlen:
            raise IrisRunStateError(f"{mode} input 队列容量已满")
        if buffer and len(buffer.pending) + buffer.reserved + 2 > buffer.capacity:
            raise IrisRunStateError("submission event buffer 容量已满")
        item = _PendingInput(submission_id, content, mode, run_id, options)
        queue.append(item)
        self._emit(item, "pending")
        return SubmitReceipt.model_construct(
            submission_id=submission_id, run_id=run_id, mode=mode, state="pending"
        )

    async def resume(self, *, interaction_id: str, response: HumanInteractionResponse) -> RunResult:
        """接纳 HITL 响应并等待结果，取消等待不影响执行。"""
        _, task = await self._admit_resume(interaction_id, response)
        return await asyncio.shield(task)

    async def admit_resume(
        self, *, interaction_id: str, response: HumanInteractionResponse
    ) -> ResumeReceipt:
        """接纳 HITL 响应，仅等待激活启动。"""
        receipt, _ = await self._admit_resume(interaction_id, response)
        return receipt

    @recovery_operation
    async def _admit_resume(
        self, interaction_id: str, response: HumanInteractionResponse
    ) -> tuple[ResumeReceipt, _RunTask]:
        async with self._lock:
            self._require_open()
            await self._reconcile_locked()
            run_id = self._require_current_run()
            run = self._runner.get_run(run_id)
            if run.phase is not RunPhase.WAITING or run.cancellation_requested_at is not None:
                raise IrisRunStateError("current run 不处于可恢复的 waiting phase", run_id=run_id)
            if self._current_task is not None:
                raise IrisRunStateError("current run 已有 managed continuation", run_id=run_id)
            if run.pending_interaction_id != interaction_id.strip():
                raise IrisRunStateError("interaction_id 不是 current waiting interaction")
            started = asyncio.Event()
            task = asyncio.create_task(self._runner._resume_managed(
                run_id, interaction_id=interaction_id, response=response, steering=self._steering,
                durable_event_callback=self._relay_run_event, activation_started=started,
            ))
            self._attach_settlement_callback(task, run_id)
            await self._wait_for_admission(task, started)
            return ResumeReceipt(run_id=run_id, interaction_id=interaction_id.strip()), task

    @recovery_operation
    async def restore(
        self, run_id: str, *, expected_activation_id: str | None = None
    ) -> RestoreReceipt:
        """附着等待人工回答的 Run，其他未完成的 Run 交由 Runner 恢复。"""
        async with self._lock:
            self._require_open()
            run = self._runner.get_run(run_id)
            run_id = run.run_id
            if run.session_id != self._session_id:
                raise IrisRunStateError("restore 目标不属于 bound session", run_id=run_id)
            previous = self._current_run_id
            if previous not in (None, run_id):
                raise IrisRunStateError("manager 已拥有另一 Run", run_id=previous)
            if self._current_task and not self._current_task.done():
                return RestoreReceipt(run_id, "already_managed")
            if run.phase is RunPhase.TERMINAL:
                if previous:
                    await self._reconcile_locked()
                return RestoreReceipt(run_id, "settled")
            if self._runner.store.load_session_lane(self._session_id) != run_id:
                raise IrisRunStateError("restore 目标不是当前 session lane", run_id=run_id)
            buffer = self._event_buffer
            fresh = buffer is not None and run_id not in buffer._run_trackers
            if fresh and not buffer.try_register_run(
                run_id, after_sequence=run.last_event_sequence
            ):
                raise IrisRunStateError("durable run tracker 容量已满")
            self._current_run_id, self._current_task = run_id, None
            if (
                run.phase is RunPhase.WAITING and run.cancellation_requested_at is None
                and run.pending_interaction_id
                and (answer := self._runner.store.load_interaction(run.pending_interaction_id))
                and answer.status is InteractionStatus.PENDING
            ):
                return RestoreReceipt(run_id, "attached_waiting")
            task, started = self._create_recovery_task_locked(run_id, expected_activation_id)
            try:
                await self._wait_for_admission(task, started)
            except Exception:
                if self._runner.get_run(run_id).revision == run.revision:
                    self._current_run_id, self._current_task = previous, None
                    if fresh:
                        buffer.discard_run(run_id)
                raise
            if self._runner.get_run_control(run_id).phase is RunPhase.TERMINAL:
                await self._reconcile_locked()
                return RestoreReceipt(run_id, "settled")
            return RestoreReceipt(run_id, "recovery_started")

    @recovery_operation
    async def interrupt(self, *, reason: str | None = None) -> RunSnapshot | None:
        """提交取消请求，待真正结算之后才允许 follow-up。"""
        async with self._lock:
            self._require_open()
            goal_error = None
            stopped = False
            if self._goal_control:
                try:
                    stopped = self._goal_control.interrupt_locked(reason)
                except Exception as exc:
                    goal_error = exc
                    self._goal_control.fail(exc)
            await self._reconcile_locked()
            if not self._current_run_id:
                if goal_error:
                    raise goal_error
                if stopped:
                    return None
            run_id = self._require_current_run()
            try:
                run = self._runner.request_cancel(run_id, reason=reason)
            except Exception as exc:
                raise exc from goal_error
            if self._event_buffer:
                self._event_buffer.advance(
                    run_id, run.last_event_sequence, run.phase is RunPhase.TERMINAL
                )
            self._fail(self._steer, "target_cancelling")
            previous = self._current_task
            if run.phase is RunPhase.TERMINAL:
                await self._reconcile_locked()
            elif (run.phase is RunPhase.WAITING or previous is None) and not self._interrupt_task:
                if previous:
                    previous.cancel()
                self._interrupt_task = asyncio.create_task(self._cancel(run_id, previous, reason))
                self._attach_settlement_callback(self._interrupt_task, run_id)
            if goal_error:
                goal_error.add_note(f"已对 Run {run_id} 提交取消请求")
                raise goal_error
            return run

    async def _cancel(self, run_id: str, old: _RunTask | None, reason: str | None) -> RunResult:
        if old:
            outcome = (await asyncio.gather(old, return_exceptions=True))[0]
            if isinstance(outcome, IrisCommandCleanupError):
                raise outcome
        result = await self._runner.cancel(run_id, reason=reason)
        if self._event_buffer:
            self._event_buffer.advance(run_id, result.run.last_event_sequence, True)
        return result

    def events(self) -> AsyncIterator[SessionEvent]:
        """返回唯一的混合事件流，关闭后排空已接收的事件。"""
        if not self._event_buffer:
            raise IrisRunStateError("broker_only observation 不提供 SessionManager.events()")
        if self._event_consumer_started:
            raise IrisRunStateError("SessionManager events 只允许一个 consumer")
        self._event_consumer_started = True
        return aiter(self._event_buffer)

    @recovery_internal_operation
    async def close(self, *, cancel_run: bool = False, reason: str | None = None) -> None:
        """停止接纳，默认脱离当前 Run，也可取消并等待清理，可重试失败的关闭。"""
        if self._recovery:
            await self._recovery.wait_for_saves()
        async with self._lock:
            if self._close_complete:
                return
            if not self._closed:
                self._closed = True
                self._cancel_on_close = cancel_run
                self._admission_wakeup.set()
                self._runner._hook_lifecycle.unsubscribe(self._session_id, self._on_finished)
                if self._goal_control:
                    self._goal_control.close_locked()
                if self._fact_callback:
                    self._runner._unregister_session_fact_callback(
                        self._session_id, self._fact_callback,
                    )
                if self._admitting:
                    self._finish_admission("session_closed")
                self._fail(self._steer, "session_closed")
                self._fail(self._follow_up, "session_closed")
                for run_id in tuple(self._maintenance_handoffs):
                    self._release_maintenance_handoff(run_id)
            if self._close_task is None or self._close_task.done():
                self._close_task = asyncio.create_task(self._finish_close(reason))
                if self._recovery:
                    self._recovery.track_task(self._close_task)
        try:
            await asyncio.shield(self._close_task)
        finally:
            if self._event_buffer:
                self._event_buffer.close()

    async def _finish_close(self, reason: str | None) -> None:
        if self._goal_control:
            await self._goal_control.wait_closed()
        hooks = self._runner._hook_lifecycle
        if self._cancel_on_close:
            with hooks.cancelling_session(self._session_id):
                await hooks.cancel_session(self._session_id)
                if self._current_run_id:
                    await self._cancel(self._current_run_id, None, reason)
                await asyncio.gather(*self._managed_tasks, return_exceptions=True)
        self._current_run_id = self._current_task = self._interrupt_task = None
        self._close_complete = True

    def _create_recovery_task_locked(
        self, run_id: str, expected_activation_id: str | None
    ) -> tuple[_RunTask, asyncio.Event]:
        started = asyncio.Event()
        task = asyncio.create_task(self._runner._recover_managed(
            run_id, expected_activation_id=expected_activation_id, steering=self._steering,
            durable_event_callback=self._relay_run_event, activation_started=started,
        ))
        self._attach_settlement_callback(task, run_id)
        return task, started

    async def _start(
        self, run_id: str, content: str | list[DataBlock], options: AgentRunOptions | None
    ) -> None:
        started = asyncio.Event()
        task = asyncio.create_task(self._runner._start_managed(
            AgentRunRequest.model_construct(
                input=content, session_id=self._session_id, run_id=run_id
            ),
            options=options, steering=self._steering,
            durable_event_callback=self._relay_run_event, activation_started=started,
        ))
        self._attach_settlement_callback(task, run_id)
        try:
            await self._wait_for_admission(task, started)
        except Exception:
            if self._admitting:
                self._finish_admission("start_failed")
                return
            self._forget(run_id)
            raise

    def _forget(self, run_id: str) -> None:
        self._current_run_id = self._current_task = None
        if self._event_buffer:
            self._event_buffer.discard_run(run_id)

    def _finish_admission(self, failure: SubmissionFailureReason | None = None) -> None:
        # 只有一个正在创建的后继。正常由 RUN_STARTED 结算，异常或关闭再查询持久事实。
        item, self._admitting = self._admitting, None
        assert item is not None
        self._release_maintenance_handoff(item.run_id)
        if failure and self._runner.store.load_run(item.run_id) is None:
            if self._current_task:
                self._current_task.cancel()
            self._forget(item.run_id)
            self._emit(item, "failed", failure)
            self._fail(self._follow_up, failure)
        else:
            self._emit(item, "delivered")

    def _attach_settlement_callback(self, task: _RunTask, run_id: str) -> None:
        self._current_run_id, self._current_task = run_id, task
        self._managed_tasks.add(task)
        if self._recovery:
            self._recovery.track_task(task)
        task.add_done_callback(
            lambda done: asyncio.create_task(self._settle_managed_task(done, run_id))
        )

    async def _wait_for_admission(self, task: _RunTask, started: asyncio.Event) -> None:
        waiter = asyncio.create_task(started.wait())
        try:
            await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
            if not started.is_set():
                task.result()
        finally:
            waiter.cancel()

    @recovery_internal_operation
    async def _settle_managed_task(self, task: _RunTask, run_id: str) -> None:
        error = None if task.cancelled() else task.exception()
        async with self._lock:
            self._managed_tasks.discard(task)
            if self._closed:
                return
            if self._current_task is task and self._current_run_id == run_id:
                if self._goal_control:
                    self._goal_control.execution_finished(run_id, error)
                if self._admitting:
                    self._finish_admission("start_failed")
                await self._advance()
            elif self._goal_control:
                self._goal_control.schedule_locked()

    async def _reconcile_locked(self) -> RunControlSnapshot | None:
        hooks = self._runner._hook_lifecycle
        buffer = self._event_buffer
        # 后继在准入信号返回前就可能完成，继续处理到第一个未决 Run。
        while True:
            if self._goal_control:
                self._goal_control.reconcile_locked()
            run = None
            if run_id := self._current_run_id:
                if self._current_task and self._current_task.done():
                    self._current_task = self._interrupt_task = None
                try:
                    run = self._runner.get_run_control(run_id)
                except IrisRunNotFoundError:
                    if self._current_task is None:
                        self._forget(run_id)
                    return None
                if run.phase is not RunPhase.TERMINAL:
                    return run
                if buffer:
                    buffer.advance(run_id, run.last_event_sequence, True)
                self._fail(self._steer, "target_terminal")
            if hooks.has_pending(self._session_id):
                return run
            self._current_run_id = self._current_task = self._interrupt_task = None
            if not self._follow_up:
                break
            item = self._follow_up[0]
            if hooks.admission_error:
                self._release_maintenance_handoff(item.run_id)
                self._fail(self._follow_up, "start_failed")
                raise hooks.admission_error
            if buffer and not buffer.try_register_run(item.run_id, after_sequence=0):
                self._release_maintenance_handoff(item.run_id)
                break
            self._admitting = self._follow_up.popleft()
            self._reserve_maintenance_handoff(item.run_id)
            await self._start(item.run_id, item.input, item.options)
        if self._goal_control:
            self._goal_control.schedule_locked()
        return None

    def _on_run_fact(self, fact: RunEvent | CommandCleanupFailed) -> None:
        if self._goal_control:
            self._goal_control.on_fact(fact)
        elif isinstance(fact, RunEvent) and fact.kind is RunEventKind.RUN_TERMINAL:
            self._on_finished()

    def _on_finished(self) -> None:
        self._admission_wakeup.set()
        self._schedule_tracker_reconcile()

    def _schedule_tracker_reconcile(self) -> None:
        if not self._closed and self._tracker_reconcile_task is None:
            self._tracker_reconcile_task = asyncio.create_task(self._on_release())

    @recovery_internal_operation
    async def _on_release(self) -> None:
        async with self._lock:
            self._tracker_reconcile_task = None
            if not self._closed:
                await self._advance()

    async def _advance(self) -> None:
        try:
            await self._reconcile_locked()
        except Exception as exc:
            if self._goal_control:
                self._goal_control.fail(exc)
            logger.exception("SessionManager 后续调度失败 session=%s", self._session_id)

    def _relay_run_event(self, event: RunEvent) -> None:
        if self._event_buffer:
            self._event_buffer.observe_run_event(event)
        if self._closed or event.run_id != self._current_run_id:
            return
        if event.kind is RunEventKind.RUN_STARTED and self._admitting:
            self._finish_admission()
        if event.kind is RunEventKind.RUN_TERMINAL:
            if self._follow_up:
                self._reserve_maintenance_handoff(self._follow_up[0].run_id)
            elif self._goal_control and event.payload.get("stop_reason") == "completed":
                self._goal_control.reserve_successor(event.run_id)

    def _reserve_maintenance_handoff(self, run_id: str) -> None:
        if self._runner._maintenance and run_id not in self._maintenance_handoffs:
            self._maintenance_handoffs.add(run_id)
            self._runner._maintenance.foreground_enter()

    def _release_maintenance_handoff(self, run_id: str) -> None:
        if run_id in self._maintenance_handoffs:
            self._maintenance_handoffs.remove(run_id)
            self._runner._maintenance.foreground_exit()

    def _fail(self, queue: deque[_PendingInput], reason: SubmissionFailureReason) -> None:
        while queue:
            self._emit(queue.popleft(), "failed", reason)

    def _emit(
        self, item: _PendingInput, state: Literal["pending", "delivered", "failed"],
        reason: SubmissionFailureReason | None = None,
    ) -> None:
        self._publish(SubmissionEvent.model_construct(
            submission_id=item.submission_id, run_id=item.run_id, mode=item.mode, state=state,
            reason=reason,
        ))

    def _publish(self, event: GoalChanged | SubmissionEvent) -> None:
        from .streaming import SessionSubmissionEvent

        if self._event_buffer:
            self._event_buffer.add(event)
        if self._submission_publisher:
            fact = (SessionSubmissionEvent(self._session_id, event)
                    if isinstance(event, SubmissionEvent) else event)
            try:
                self._submission_publisher.publish(fact)
            except Exception:
                logger.warning("live publisher 处理会话事件失败", exc_info=True)

    def _require_open(self) -> None:
        if self._closed:
            raise IrisRunStateError("SessionManager is closed")

    def _require_current_run(self) -> str:
        if self._current_run_id is None:
            raise IrisRunStateError("SessionManager 没有 current run")
        return self._current_run_id

    @staticmethod
    def _new_run_id() -> str:
        return f"run_{uuid.uuid4().hex}"
