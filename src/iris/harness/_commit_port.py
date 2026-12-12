"""将当前激活的运行事实提交给 LifecycleStore。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import InitVar, dataclass, field
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast
from uuid import uuid4

from .. import lifecycle as lc
from ..exceptions import (
    IrisCancellationRequestedError,
    IrisRunConflictError,
    IrisRunNotFoundError,
    IrisRunStateError,
)
from ..hitl import HumanInteraction, HumanInteractionRequest, HumanInteractionService
from ..hitl.models import SubagentProxyOrigin, ToolCallSnapshot
from ..runtime import RuntimeCursor, RuntimeStreamEvent
from ..runtime import commit as rt
from ..tools import ToolResult
from ..tools.subagent import ChildWaiting, SubagentParentCall, SubagentRouteTable
from .streaming import _RunEventCollector

if TYPE_CHECKING:
    from ..goal.service import GoalService

@dataclass(kw_only=True)
class _SubagentCommits:
    """活动父任务和等待中的父任务共享代理交互及结果提交。"""
    store: lc.LifecycleStore
    clock: Callable[[], datetime]
    event_collector: _RunEventCollector
    workspace_root: Path
    interaction_service: HumanInteractionService = field(default_factory=HumanInteractionService)
    subagent_routes: SubagentRouteTable | None = None
    publish_live_fact: Callable[[RuntimeStreamEvent], None] | None = None

    def _tool(self, run_id: str, call_id: str) -> lc.RunToolCallRecord:
        tool = self.store.load_tool_call(run_id, call_id)
        if tool is None:
            raise IrisRunConflictError("durable prepared tool call 不存在", tool_call_id=call_id)
        return tool

    def rebind(self, *, parent_run: lc.RunRecord, call: SubagentParentCall,
               waiting: ChildWaiting,
               replaced_proxy: HumanInteraction | None = None) -> lc.RunCommit:
        """首次挂起或替换已回答的代理交互。"""
        tool = self._tool(call.parent_run_id, call.parent_tool_call_id)
        now, child = self.clock(), waiting.child_interaction
        selector = tool.arguments.get("agent")
        request = HumanInteractionRequest.model_construct(
            tool_call=ToolCallSnapshot.model_construct(
                tool_call_id=tool.tool_call_id, tool_name=tool.tool_name, arguments=tool.arguments,
                workspace_root=str(self.workspace_root), fingerprint=tool.fingerprint),
            prompt=child.request.prompt, subagent_origin=SubagentProxyOrigin.model_construct(
                child_run_id=waiting.child_run_id, child_interaction_id=child.interaction_id,
                agent_selector=self.subagent_routes.default if selector is None else selector,
                expiry_owner=waiting.expiry_owner))
        proxy = self.interaction_service.create_subagent_proxy(
            request, parent=lc.snapshot_run(parent_run).model_copy(update={"updated_at": now}),
            step_index=tool.step_index, expires_at=waiting.proxy_expires_at)
        commit = self.store.rebind_subagent_proxy(lc.RebindSubagentProxy(
            parent_run_id=call.parent_run_id, expected_parent_run_revision=parent_run.revision,
            parent_activation_id=parent_run.current_activation_id,
            parent_tool_call_id=tool.tool_call_id, expected_parent_tool_version=tool.version,
            pending_proxy=proxy, now=now,
            replaced_proxy_interaction_id=replaced_proxy and replaced_proxy.interaction_id))
        if replaced_proxy:
            self.event_collector.record(commit.events)
        return commit

    def finalize(self, *, parent_run: lc.RunRecord, parent_checkpoint: lc.RunCheckpoint,
                 call: SubagentParentCall, result: ToolResult, cursor_after: RuntimeCursor,
                 proxy: HumanInteraction | None = None) -> lc.RunCommit:
        """原子提交父工具结果，等待中的父任务同时创建恢复激活。"""
        tool = self._tool(call.parent_run_id, call.parent_tool_call_id)
        resume_id = f"act_{uuid4().hex}" if proxy else None
        checkpoint = parent_checkpoint.model_copy(update={
            "sequence": parent_checkpoint.sequence + 1,
            "activation_id": resume_id or parent_run.current_activation_id,
            "session_revision": parent_checkpoint.session_revision + 1,
            "engine_cursor": cursor_after.model_dump(mode="json")})
        commit = self.store.finalize_subagent_result(lc.FinalizeSubagentResult(
            parent_run_id=call.parent_run_id, expected_parent_run_revision=parent_run.revision,
            parent_activation_id=parent_run.current_activation_id,
            expected_parent_session_revision=parent_checkpoint.session_revision,
            parent_tool_call_id=tool.tool_call_id, expected_parent_tool_version=tool.version,
            proxy_interaction_id=proxy and proxy.interaction_id, resume_activation_id=resume_id,
            result=result, message_delta=[result.to_msg()], checkpoint=checkpoint,
            now=self.clock()))
        if proxy:
            self.event_collector.record(commit.events)
            publish = cast(Callable[[RuntimeStreamEvent], None], self.publish_live_fact)
            publish(RuntimeStreamEvent(
                "tool.completed", run_id=parent_run.run_id, session_id=parent_run.session_id,
                activation_id=parent_checkpoint.activation_id, step_index=tool.step_index,
                tool_call_id=tool.tool_call_id, tool_name=tool.tool_name, tool_ordinal=tool.ordinal,
                tool_result=result))
        return commit

class _Active(TypedDict):
    """每次写入随命令交给 store 原子核对的版本与激活身份。"""
    run_id: str
    expected_run_revision: int
    activation_id: str
    now: datetime

@dataclass(kw_only=True)
class StoreRuntimeCommitPort(_SubagentCommits, rt.RuntimeCommitPort):
    """保存当前激活最近一次成功提交的记录、检查点与游标。"""
    run: lc.RunRecord
    cursor: RuntimeCursor
    activation_id: str
    goal_service: InitVar[GoalService | None] = None
    _writable: bool = field(init=False, default=True)

    def __post_init__(self, goal_service: GoalService | None) -> None:
        if self.run.current_activation_id != self.activation_id:
            raise IrisRunStateError("commit port 必须绑定当前 active activation")
        checkpoint = self.store.load_checkpoint(self.run.run_id)
        if checkpoint is None or checkpoint.activation_id != self.activation_id:
            raise IrisRunConflictError("commit port checkpoint activation 不匹配")
        if checkpoint.engine_cursor != self.cursor.model_dump(mode="json"):
            raise IrisRunConflictError("commit port cursor 与 durable checkpoint 不匹配")
        self.checkpoint = checkpoint
        self._session_revision = checkpoint.session_revision
        self._goal = goal_service and goal_service.store.get_goal_run(self.run.run_id)
        self._reusable_model_reservation = (
            checkpoint.model_steps_reserved == checkpoint.model_steps_committed + 1)

    def revoke(self) -> None:
        """撤销当前激活的后续写入。"""
        self._writable = False

    def _active(self, before: RuntimeCursor | None = None) -> _Active:
        if not self._writable:
            raise IrisRunStateError("activation commit port 已结算或撤销")
        if before is not None and before != self.cursor:
            raise IrisRunConflictError("runtime cursor 与 durable checkpoint 不匹配")
        return _Active(run_id=self.run.run_id, expected_run_revision=self.run.revision,
                       activation_id=self.activation_id, now=self.clock())

    def _next(self, cursor: RuntimeCursor, revision: int, usage: lc.RunUsage | None = None,
              resumability: lc.CheckpointResumability | None = None) -> lc.RunCheckpoint:
        usage = usage or self.run.usage
        return self.checkpoint.model_copy(update={
            "sequence": self.checkpoint.sequence + 1, "session_revision": revision,
            "engine_cursor": cursor.model_dump(mode="json"),
            "model_steps_reserved": usage.model_steps_reserved,
            "model_steps_committed": usage.model_steps_committed,
            "resumability": resumability or self.checkpoint.resumability})

    def _accept(self, stored: lc.RunCommit, cursor: RuntimeCursor | None = None) -> RuntimeCursor:
        self.run = stored.run
        self.checkpoint = stored.checkpoint or self.checkpoint
        self.cursor = cursor or self.cursor
        if stored.session_revision is not None:
            self._session_revision = stored.session_revision
        self.event_collector.record(stored.events)
        return self.cursor

    def load_session_header(self) -> lc.SessionHeader:
        """读输入准备所需的会话版本。"""
        header = self.store.load_session_header(self.run.session_id)
        self._session_revision = header.revision
        return header

    def load_model_context(self, *, include_tool_discovery: bool) -> lc.SessionContextSnapshot:
        """读本轮历史和同一版本的工具发现状态。"""
        context = self.store.load_run_context(
            self.run.run_id, include_tool_discovery=include_tool_discovery)
        self._session_revision = context.header.revision
        return context

    def commit_run_input(self, commit: rt.RuntimeRunInputCommit) -> RuntimeCursor:
        """一次提交输入和初始上下文窗口。"""
        messages, window = list(commit.message_delta), commit.initial_context_window
        if goal := self._goal:
            messages[-1] = messages[-1].model_copy(update={"sender": "context", "metadata": {
                **messages[-1].metadata, "context_kind": "goal_continuation",
                "goal_id": goal.goal_id, "round_no": goal.round_no}})
        revision = self._session_revision + bool(messages or window is not None)
        return self._accept(self.store.commit_run_input(lc.CommitRunInput(
            **self._active(commit.cursor_before), expected_session_revision=self._session_revision,
            message_delta=messages, initial_context_window=window,
            checkpoint=self._next(commit.cursor_after, revision))), commit.cursor_after)

    def reserve_model_step(self, cursor: RuntimeCursor) -> rt.ModelStepReservation:
        """恢复时复用已预留的步骤，普通调用先申请额度。"""
        active = self._active(cursor)
        granted = self._reusable_model_reservation
        if granted:
            self.cancellation_requested()
            self._reusable_model_reservation = False
        else:
            reservation = self.store.reserve_model_step(lc.ReserveModelStep(**active))
            self._accept(reservation.commit)
            self._writable = granted = reservation.granted
        remaining = self.run.options.limits.max_model_steps - self.run.usage.model_steps_reserved
        return rt.ModelStepReservation(
            granted=granted, step_index=cursor.step_index, cursor=cursor,
            remaining_model_steps=remaining if granted else 0,
            remaining_deadline_seconds=self.remaining_deadline_seconds())

    def record_compaction_usage(self, usage: lc.TokenUsage) -> None:
        """独立累计已返回的摘要费用。"""
        self.cancellation_requested()
        self._accept(self.store.record_compaction_usage(
            lc.RecordCompactionUsage(**self._active(), usage=usage)))

    def commit_context_projection(self, commit: rt.RuntimeContextProjectionCommit) -> RuntimeCursor:
        """采用正文增量并保持模型步预留。"""
        revision = commit.expected_session_revision
        return self._accept(self.store.commit_context_projection(lc.CommitContextProjection(
            **self._active(commit.cursor_before), expected_session_revision=revision,
            additions=commit.additions, checkpoint=self._next(self.cursor, revision + 1))))

    def commit_compaction(self, commit: rt.RuntimeCompactionCommit) -> RuntimeCursor:
        """安装摘要并保持执行位置。"""
        revision = commit.expected_session_revision
        return self._accept(self.store.commit_compaction(lc.CommitCompaction(
            **self._active(commit.cursor_before), expected_session_revision=revision,
            compaction=commit.compaction, context_window=commit.context_window,
            checkpoint=self._next(self.cursor, revision + 1),
            before_input_tokens=commit.before_input_tokens,
            after_input_tokens=commit.after_input_tokens)))

    def _new_prepared_records(self, calls: tuple[rt.RuntimeToolCall, ...], *,
                              now: datetime) -> list[lc.RunToolCallRecord]:
        existing = {}
        if calls and self.cursor.position == "tool_batch":
            existing = {tool.tool_call_id: tool for tool in self.store.list_tool_calls(
                self.run.run_id, step_index=self.cursor.step_index)}
        records = []
        for call in calls:
            if stored := existing.get(call.tool_call_id):
                self._match(stored, call)
                if stored.phase != lc.ToolCallPhase.PREPARED or stored.version != call.tool_version:
                    raise IrisRunConflictError("工具已离开原 prepared 版本")
                continue
            records.append(lc.RunToolCallRecord.model_construct(
                run_id=call.run_id, step_index=call.step_index, ordinal=call.ordinal,
                tool_call_id=call.tool_call_id, tool_name=call.tool_name, arguments=call.arguments,
                fingerprint=call.fingerprint, interaction_id=call.interaction_id,
                phase=lc.ToolCallPhase.PREPARED, version=call.tool_version,
                created_at=now, updated_at=now))
        return records

    def _model(self, active: _Active,
               commit: rt.RuntimeModelStepCommit | rt.RuntimeSuspension,
               cursor: RuntimeCursor, interaction: HumanInteraction | None = None) -> lc.RunCommit:
        usage = self.run.usage
        if commit.cursor_before.position == "before_model":
            usage = lc.RunUsage(
                model_steps_reserved=usage.model_steps_reserved,
                model_steps_committed=usage.model_steps_committed + 1,
                tool_calls_committed=usage.tool_calls_committed, compaction=usage.compaction,
                input_tokens=usage.input_tokens + commit.input_tokens,
                output_tokens=usage.output_tokens + commit.output_tokens,
                total_tokens=usage.total_tokens + commit.total_tokens)
        elif any((commit.message_delta, commit.input_tokens, commit.output_tokens,
                  commit.total_tokens)):
            raise IrisRunStateError("已有工具批次不能重复提交模型事实")
        revision = self._session_revision + bool(commit.message_delta)
        checkpoint = self._next(cursor, revision, usage, commit.resumability)
        records = self._new_prepared_records(commit.prepared_tool_calls, now=active["now"])
        if interaction is None:
            command, submit = lc.CommitModelStep, self.store.commit_model_step
        else:
            command = partial(lc.SuspendRun, pending_interaction=interaction)
            submit = self.store.suspend_run
        request = command(**active, expected_session_revision=self._session_revision,
                          message_delta=list(commit.message_delta), prepared_tool_calls=records,
                          checkpoint=checkpoint, assistant_message=commit.assistant_message,
                          usage=usage)
        return submit(request)

    def commit_model_step(self, commit: rt.RuntimeModelStepCommit) -> RuntimeCursor:
        """提交模型响应与工具意图。"""
        stored = self._model(self._active(commit.cursor_before), commit, commit.cursor_after)
        return self._accept(stored, commit.cursor_after)

    def suspend(self, suspension: rt.RuntimeSuspension) -> rt.RuntimeSuspensionResult:
        """将待回答交互与本步事实一起提交。"""
        active = self._active(suspension.cursor_before)
        now, expires = active["now"], suspension.expires_at
        timeout = self.run.options.limits.interaction_timeout_seconds
        if expires is None and timeout is not None:
            expires = now + timedelta(seconds=timeout)
        interaction = self.interaction_service.create_pending(
            suspension.interaction_request, step_index=suspension.cursor.step_index,
            run=lc.snapshot_run(self.run).model_copy(update={"updated_at": now}),
            expires_at=expires)
        stored = self._model(active, suspension, suspension.cursor, interaction)
        return self._waiting(stored, suspension.cursor)

    def _waiting(self, stored: lc.RunCommit, cursor: RuntimeCursor) -> rt.RuntimeSuspensionResult:
        self._accept(stored, cursor)
        self.revoke()
        return rt.RuntimeSuspensionResult(
            cursor=cursor, interaction=cast(HumanInteraction, stored.interaction))

    def _match(self, tool: lc.RunToolCallRecord, call: rt.RuntimeToolCall) -> None:
        if (call.run_id != self.run.run_id or call.activation_id != self.activation_id
                or tool.step_index != call.step_index or tool.ordinal != call.ordinal
                or tool.tool_name != call.tool_name or tool.arguments != call.arguments
                or tool.fingerprint != call.fingerprint):
            raise IrisRunConflictError("runtime tool call 与 durable prepared subject 不匹配")

    def claim_tool_call(self, call: rt.RuntimeToolCall) -> rt.ToolCallClaim:
        """核对实际调用，store 原子认领成功后才返回凭据。"""
        self._match(self._tool(self.run.run_id, call.tool_call_id), call)
        try:
            self._accept(self.store.claim_tool_call(lc.ClaimToolCall(
                **self._active(), tool_call_id=call.tool_call_id, fingerprint=call.fingerprint,
                expected_tool_version=call.tool_version)))
        except (IrisRunStateError, IrisRunConflictError) as exc:
            if self.cancellation_requested():
                raise IrisCancellationRequestedError("activation 已请求取消") from exc
            raise
        return self._claim(call)

    @staticmethod
    def _claim(call: rt.RuntimeToolCall) -> rt.ToolCallClaim:
        return rt.ToolCallClaim(
            run_id=call.run_id, activation_id=call.activation_id, tool_call_id=call.tool_call_id,
            tool_name=call.tool_name, fingerprint=call.fingerprint,
            tool_version=call.tool_version + 1)

    def commit_tool_result(self, commit: rt.RuntimeToolResultCommit) -> RuntimeCursor:
        """即使执行期间请求取消，已认领的工具仍需提交结果。"""
        self.cancellation_requested()
        call, claim = commit.tool_call, commit.claim
        self._match(self._tool(self.run.run_id, call.tool_call_id), call)
        if claim and claim != self._claim(call):
            raise IrisRunConflictError("tool result claim 与 runtime tool call 不匹配")
        revision = self._session_revision + bool(commit.message_delta)
        return self._accept(self.store.commit_tool_result(lc.CommitToolResult(
            **self._active(), expected_session_revision=self._session_revision,
            tool_call_id=call.tool_call_id, result=commit.result,
            message_delta=list(commit.message_delta),
            expected_tool_version=claim.tool_version if claim else call.tool_version,
            checkpoint=self._next(commit.cursor_after, revision))), commit.cursor_after)

    def cancellation_requested(self) -> bool:
        """仅合并同一激活的一次外部取消，其他版本变化仍交给恢复流程。"""
        run = self.run
        control = self.store.load_run_control(run.run_id)
        if control is None:
            raise IrisRunNotFoundError("commit port 绑定的 run 不存在", run_id=run.run_id)
        if all(getattr(run, key) == value for key, value in control):
            return run.cancellation_requested_at is not None
        if (control.run_id != run.run_id or control.session_id != run.session_id
                or control.current_activation_id != self.activation_id
                or control.revision != run.revision + 1 or control.updated_at < run.updated_at
                or control.last_event_sequence != run.last_event_sequence + 1
                or run.cancellation_requested_at is not None
                or control.cancellation_requested_at is None):
            raise IrisRunConflictError("activation 期间出现非 cancellation mutation")
        events = self.store.list_events(run.run_id, run.last_event_sequence)
        if (len(events) != 1 or events[0].kind != lc.RunEventKind.CANCELLATION_REQUESTED
                or events[0].run_id != run.run_id or events[0].activation_id != self.activation_id
                or events[0].sequence != control.last_event_sequence
                or events[0].payload.get("reason") != control.cancellation_reason):
            raise IrisRunConflictError("cancellation event 与 control mutation 不匹配")
        self.run = run.model_copy(update=dict(control))
        self.event_collector.record(events)
        return True

    def remaining_deadline_seconds(self) -> float | None:
        """返回距绝对截止时间的非负秒数。"""
        deadline = self.run.options.limits.deadline_at
        return None if deadline is None else max(0.0, (deadline - self.clock()).total_seconds())

    def load_subagent_link(self, *, tool_call_id: str) -> lc.SubagentRunLink | None:
        """按父工具读取委派关系。"""
        return self.store.load_subagent_link(self.run.run_id, tool_call_id)

    def rebind_subagent_proxy(self, *, call: SubagentParentCall, waiting: ChildWaiting,
                              cursor: RuntimeCursor) -> rt.RuntimeSuspensionResult:
        """首次挂起父工具，保留原批次游标。"""
        self._active(cursor)
        return self._waiting(self.rebind(parent_run=self.run, call=call, waiting=waiting), cursor)

    def finalize_subagent_result(self, *, call: SubagentParentCall, result: ToolResult,
                                 cursor_after: RuntimeCursor) -> RuntimeCursor:
        """提交当前父任务唯一的子任务结果。"""
        self._active()
        return self._accept(self.finalize(parent_run=self.run, parent_checkpoint=self.checkpoint,
                                          call=call, result=result, cursor_after=cursor_after),
                            cursor_after)
