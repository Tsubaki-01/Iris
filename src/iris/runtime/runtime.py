"""从 durable cursor 推进一次 activation 的 low-level Agent engine。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import takewhile
from math import floor
from typing import Any, cast

from opentelemetry import trace

from .. import exceptions as errors
from .. import lifecycle as lc
from .. import message as ev
from ..command.models import CommandStopReceipt, CommandStopSlot
from ..context import ContextBuildOutput, ContextBuildScope, ContextSnapshot
from ..context.source import render_context_snapshot
from ..context.working_memory import read_working_memory, render_working_memory
from ..exceptions import IrisContextError, IrisRunConflictError
from ..hitl import HumanInteractionRequest, QuestionPrompt
from ..lifecycle import RunErrorInfo, SessionContextSnapshot, SessionContextWindow
from ..message import LLMRequest, LLMResponse, Msg, ToolUseBlock
from ..message.message import data_text
from ..providers.protocols import streaming_provider_for
from ..todo import TodoSnapshot, TodoStatus
from ..todo.context import render_todo_context
from ..todo.document import read_todo
from ..tools import CancellationSignal, PreparedToolCall, ToolBatchPlan, ToolResult
from ..tools._execution_control import ToolExecutionControlSlot
from ..tools.base import ToolTimeoutOwner
from ..tools.subagent import ChildWaiting, SubagentParentCall, SubagentTool
from . import _compaction_summary as summaries
from . import commit
from . import compaction as compact
from . import streaming as live
from ._context_projection import project_context_request, replay_context_request, with_context_refs
from .assembler import ToolContextSelection, select_tool_context
from .commit import CommitPortToolEffectGuard as EffectGuard
from .commit import RuntimeCommitPort, RuntimeToolCall
from .compaction import MeasuredRequest, project_history, snapshot_prompts
from .environment import RuntimeEnvironment
from .memory_context import load_context_windows, select_context_window
from .models import RuntimeActivationInput as Activation
from .models import RuntimeActivationOutcome as Outcome
from .models import RuntimeActivationResult as Result
from .models import RuntimeApprovedToolCall, RuntimeSteeringPort, SteeringInput
from .models import RuntimeCursor as Cursor
from .tool_bridge import ToolScope

_MAX_PARALLEL_TOOL_CALLS = 8
_logger = logging.getLogger(__name__)

@dataclass(frozen=True, slots=True)
class _ToolCompletion:
    """已确认工具结果及在收回结果前是否耗尽单次期限。"""
    result: ToolResult
    timed_out: bool

async def _execute_tool_with_timeout(
    operation: Awaitable[ToolResult], timeout: float | None, owner: ToolTimeoutOwner
) -> _ToolCompletion:
    if owner is ToolTimeoutOwner.TOOL:
        return _ToolCompletion(await operation, False)
    budget = asyncio.timeout(timeout)
    async with budget:
        result = await operation
    return _ToolCompletion(result, budget.expired())

def _task_cancellation_pending() -> bool:
    return cast(asyncio.Task[object], asyncio.current_task()).cancelling() > 0

class _RuntimeSinkEmissionError(Exception):
    """标记 model event sink error，使其绕过 provider error 归一化。"""

@dataclass(eq=False)
class AgentRuntime:
    """执行一次 activation inner loop；不拥有 logical-run lifecycle。"""

    environment: RuntimeEnvironment

    async def execute(
        self, activation: Activation, *, commits: RuntimeCommitPort,
        cancellation: CancellationSignal, steering: RuntimeSteeringPort | None = None,
        stream_sink: live.RuntimeEventSink | None = None,
    ) -> Result:
        """从检查点推进到结束或等待人工响应。"""
        execution = _Execution(self, activation, commits, cancellation, steering, stream_sink)
        return await execution.run()

    def _context_messages(self, snapshot: SessionContextSnapshot) -> SessionContextSnapshot:
        enabled = self.environment.agent_config.context_policy.enabled
        return with_context_refs(snapshot) if enabled else snapshot

    def _build_model_request(
        self, *, history: list[Msg], options: lc.RuntimeExecutionOptions,
        context_window: SessionContextWindow, tool_selection: ToolContextSelection,
    ) -> tuple[LLMRequest, ContextBuildOutput]:
        env = self.environment
        context_input = env.context_input.model_copy(update={"before_current_input": None})
        addendum = self._system_addendum(context_window)
        context_output = env.context_builder.build(context_input, system_addendum=addendum)
        request = env.assembler.build_request(
            agent_config=env.agent_config, context_output=context_output,
            history=history, current_input=None,
        )
        update = dict(options.request_options)
        if "provider_options" in update:
            update["provider_options"] = {**request.provider_options, **update["provider_options"]}
        update["tools"] = env.tool_bridge.tool_view.specs_for(tool_selection.names)
        update["tool_choice"] = tool_selection.tool_choice
        return request.model_copy(update=update), context_output

    def _system_addendum(self, context_window: SessionContextWindow) -> str:
        lines = ["<runtime_environment>", f"host_os: {self.environment.host_os}"]
        command = self.environment.command_environment
        if command is not None:
            lines.extend([
                f"command_mode: {command.mode.value}", f"command_os: {command.command_os}",
                f"command_shell: {command.command_shell}",
                "编写命令时，以 command_os 和 command_shell 为准。",
            ])
        lines.append("</runtime_environment>")
        environment = "\n".join(lines)
        if self.environment.memory_service is not None and context_window.memory_overview:
            return environment + "\n\n" + context_window.memory_overview
        return environment

    def _measure_model_request(
        self, request: LLMRequest, context_snapshot: ContextSnapshot | None
    ) -> MeasuredRequest:
        if context_snapshot is not None:
            messages = [*request.messages, render_context_snapshot(context_snapshot)]
            request = request.model_copy(update={"messages": messages})
        return compact.measure_request(request, self.environment.provider.estimate_input_tokens)

    async def _adopt_context_window(
        self, *, history: list[Msg], options: lc.RuntimeExecutionOptions, input_budget_tokens: int,
        context_snapshot: ContextSnapshot | None = None, tool_selection: ToolContextSelection,
    ) -> tuple[SessionContextWindow, MeasuredRequest]:
        env, config = self.environment, self.environment.agent_config
        active = env.tool_bridge.tool_view.active_tools if options.include_tools else []
        candidates = await load_context_windows(
            prompt_snapshot=env.prompt_snapshot, memory_service=env.memory_service,
            namespaces=config.memory.read_namespaces, tool_names=[t.name for t in active],
        )

        def build_request(window: SessionContextWindow) -> MeasuredRequest:
            request = self._build_model_request(
                history=history, options=options, context_window=window,
                tool_selection=tool_selection,
            )[0]
            return self._measure_model_request(request, context_snapshot)

        budget = config.compaction.input_budget_tokens * config.memory.overview.system_budget_ratio
        return select_context_window(
            candidates=candidates, build_request=build_request,
            memory_budget_tokens=floor(budget), input_budget_tokens=input_budget_tokens,
        )

@dataclass(slots=True)
class _ToolRun:
    """一次调用独占认领凭据和取消回执，窗口内只共享文件读取状态。"""
    prepared: PreparedToolCall
    guard: EffectGuard
    execution: _Execution
    control: ToolExecutionControlSlot = field(default_factory=ToolExecutionControlSlot)

    def before_effect(self, prepared: PreparedToolCall) -> None:
        """工具开始事件只能在认领事务成功后发出。"""
        self.guard.before_effect(prepared)
        self.execution._emit("tool.started", call=prepared.tool_use, ordinal=self.guard.ordinal)

    def failure(self, completion: _ToolCompletion) -> BaseException | None:
        """同时检查期限、工具控制和命令收尾结果。"""
        if completion.timed_out:
            return TimeoutError("工具执行超时")
        if self.control.control:
            return self.control.control.error
        slot = self.execution._slot(self.prepared)
        return slot.cleanup_error if slot else None

class _Execution:
    """单次激活的临时状态，只有提交成功才替换游标。"""

    def __init__(
        self, runtime: AgentRuntime, activation: Activation, commits: RuntimeCommitPort,
        cancellation: CancellationSignal, steering: RuntimeSteeringPort | None,
        sink: live.RuntimeEventSink | None,
    ) -> None:
        self.runtime, self.env = runtime, runtime.environment
        self.config, self.bridge = self.env.agent_config, self.env.tool_bridge
        self.activation, self.options = activation, activation.options
        self.commits, self.cancellation = commits, cancellation
        self.steering, self.sink = steering, sink
        self.cursor, self.projection = activation.cursor, activation.interaction_projection
        self.plan: ToolBatchPlan | None = None
        self.choice = self.options.request_options.get("tool_choice", self.config.model.tool_choice)
        self.scope = ToolScope(
            session_id=activation.session_id, run_id=activation.run_id, agent_id=self.config.name,
            workspace_root=self.env.workspace_root, permission_mode=self.config.permissions.writes,
            metadata={"activation_id": activation.activation_id}, cancellation=cancellation,
        )

    async def run(self) -> Result:
        """从检查点恢复输入、模型或工具批次。"""
        self.bridge.restore_read_state(self.activation.session_id, self.cursor.read_state)
        while True:
            with self.env.observability.bind({"iris.step.index": self.cursor.step_index}):
                if self.cursor.position == "outcome_ready":
                    return self._finish(Outcome.COMPLETED)
                if stopped := self._stop():
                    return stopped
                if self.cursor.position == "before_input":
                    result = await self._input()
                elif self.cursor.position == "before_model":
                    result = await self._model()
                else:
                    result = await self._tools()
                if result is not None:
                    return result

    def _finish(self, outcome: Outcome) -> Result:
        return Result(outcome=outcome, cursor=self.cursor,
                      assistant_message=self.cursor.assistant_message)

    def _cancelled(self) -> bool:
        return self.cancellation.requested or self.commits.cancellation_requested()

    def _expired(self) -> bool:
        remaining = self.commits.remaining_deadline_seconds()
        return remaining is not None and remaining <= 0

    def _stop(self, deadline: float | None = None) -> Result | None:
        if self._cancelled():
            return self._finish(Outcome.CANCELLED)
        if self._expired():
            return self._finish(Outcome.DEADLINE_EXCEEDED)
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            return _failed_activation(self.cursor, errors.IrisContextCompactionError(
                "自动摘要操作超时", code="CONTEXT_COMPACTION_TIMEOUT"
            ))
        return None

    def _emit(
        self, kind: live._RuntimeStreamEventKind, *, event: ev.ModelStreamEvent | None = None,
        call: ToolUseBlock | None = None, ordinal: int | None = None,
        result: ToolResult | None = None, step: int | None = None,
    ) -> None:
        if self.sink is not None:
            a = self.activation
            self.sink.emit(live.RuntimeStreamEvent(
                kind, a.run_id, a.session_id, a.activation_id,
                self.cursor.step_index if step is None else step, model_event=event,
                tool_call_id=call.id if call else None, tool_name=call.name if call else None,
                tool_ordinal=ordinal, tool_result=result,
            ))

    def _read_state(self) -> dict[str, Any] | None:
        state = self.bridge.read_state(self.activation.session_id)
        return None if state is None else state.model_dump(mode="json")

    def _history(self) -> SessionContextSnapshot:
        enabled = self.config.context_policy.deferred_tools
        discover = enabled and self.options.include_tools and self.choice != "none"
        return self.commits.load_model_context(include_tool_discovery=discover)

    def _select(self, snapshot: SessionContextSnapshot) -> ToolContextSelection:
        return select_tool_context(
            self.bridge.tool_view, snapshot.tool_discovery,
            include_tools=self.options.include_tools, tool_choice=self.choice,
        )

    async def _input(self) -> Result | None:
        header = self.commits.load_session_header()
        if header.session_id != self.activation.session_id:
            raise IrisRunConflictError("commit port 返回了跨 session history")
        initial = None
        try:
            before = self.env.context_builder.build_before_current_input(
                self.env.context_input.before_current_input
            )
            messages = self.env.assembler.build_turn_messages(
                before_current_input=before, current_input=Msg.user(self.activation.run_input)
            )
            if header.context_window is None:
                initial = SessionContextWindow()
                if self.env.memory_service is not None:
                    snapshot = self._history()
                    history = project_history(self.runtime._context_messages(snapshot),
                                              snapshot.compaction)
                    initial, _ = await self.runtime._adopt_context_window(
                        history=[*history, *messages], options=self.options,
                        input_budget_tokens=self.config.compaction.input_budget_tokens,
                        tool_selection=self._select(snapshot),
                    )
        except Exception as exc:
            return _failed_activation(self.cursor, exc)
        if stopped := self._stop():
            return stopped
        self.cursor = self.commits.commit_run_input(commit.RuntimeRunInputCommit(
            cursor_before=self.cursor, message_delta=tuple(messages),
            cursor_after=self.cursor.model_copy(update={"position": "before_model"}),
            initial_context_window=initial,
        ))
        return None

    async def _collect(
        self, remaining: float | None,
    ) -> tuple[ContextSnapshot | None, TodoSnapshot | None] | Result:
        source = self.env.context_source
        memory = self.config.context_policy.working_memory
        todo = self.config.todo.enabled
        if source is None and not memory and not todo:
            return None, None
        a, step = self.activation, self.cursor.step_index
        root, prompts = self.env.workspace_root, self.env.prompt_snapshot
        budget = asyncio.timeout(remaining)
        try:
            async with budget:
                context = ContextSnapshot()
                if source is not None:
                    context = await source.collect(ContextBuildScope(
                        session_id=a.session_id, run_id=a.run_id, step_index=step,
                        workspace_root=root, run_input=data_text(a.run_input),
                    ))
                items = list(context.contributions)
                keys = {item.key for item in items}
                if memory:
                    if "iris.working_memory" in keys:
                        raise IrisContextError("context_source 占用了保留 key iris.working_memory")
                    state = await asyncio.to_thread(read_working_memory, root, a.session_id)
                    items.append(render_working_memory(state, prompts))
                tasks = None
                if todo:
                    if "iris.todo" in keys:
                        raise IrisContextError("context_source 占用了保留 key iris.todo")
                    tasks = await read_todo(root, a.session_id)
                    remind = step == self.cursor.todo_reminder_step
                    items.append(render_todo_context(tasks, prompt_snapshot=prompts, remind=remind))
                return ContextSnapshot(tuple(items)), tasks
        except errors.IrisCancellationRequestedError:
            return self._finish(Outcome.CANCELLED)
        except Exception as exc:
            if budget.expired():
                return self._finish(Outcome.DEADLINE_EXCEEDED)
            if isinstance(exc, errors.IrisTodoError):
                raise
            raise IrisContextError(f"context_source 采集失败：{exc}") from exc

    async def _model(self) -> Result | None:
        cursor = self.cursor
        reservation = self.commits.reserve_model_step(cursor)
        if not reservation.granted:
            return self._finish(Outcome.BUDGET_EXHAUSTED)
        if reservation.cursor != cursor or reservation.step_index != cursor.step_index:
            raise IrisRunConflictError("model-step reservation 与当前 cursor 不匹配")
        remaining = reservation.remaining_deadline_seconds
        if remaining is not None and remaining <= 0:
            return self._finish(Outcome.DEADLINE_EXCEEDED)
        if self._cancelled():
            return self._finish(Outcome.CANCELLED)

        obs = self.env.observability
        with obs.scope("iris.context.prepare") as span:
            try:
                collected = await self._collect(remaining)
                if isinstance(collected, Result):
                    return collected
                context, todo = collected
            except Exception as exc:
                obs.error(span, exc)
                return _failed_activation(cursor, exc)
            if stopped := self._stop():
                return stopped
            snapshot = self._history()
            if snapshot.header.session_id != self.activation.session_id:
                raise IrisRunConflictError("commit port 返回了跨 session history")
            try:
                prepared = await self._prepare_request(snapshot, context)
            except Exception as exc:
                obs.error(span, exc)
                return _failed_activation(cursor, exc)
            if isinstance(prepared, Result):
                if prepared.error is not None:
                    obs.error(span, prepared.error.message)
                return prepared
            request, remaining = prepared

        self._emit("model.step.started")
        try:
            async with asyncio.timeout(remaining) as deadline_guard:
                response = await self._provider(request)
            if isinstance(response, Result):
                return response
            assistant = response.to_msg()
        except _RuntimeSinkEmissionError as exc:
            raise exc.args[0] from exc
        except TimeoutError as exc:
            if deadline_guard.expired() or (remaining is not None and self._expired()):
                return self._finish(Outcome.DEADLINE_EXCEEDED)
            return Result(outcome=Outcome.FAILED, cursor=cursor, error=RunErrorInfo(
                code="PROVIDER_TIMEOUT", message=str(exc) or "Provider operation timeout",
                source="provider",
            ))
        except Exception as exc:
            if deadline_guard.expired() or (remaining is not None and self._expired()):
                return Result(
                    outcome=Outcome.DEADLINE_EXCEEDED,
                    cursor=cursor,
                    model_failure_usage=_provider_error_usage(exc),
                )
            return _failed_activation(cursor, exc, model_failure_usage=_provider_error_usage(exc))
        if self._cancelled():
            return self._finish(Outcome.CANCELLED)
        names = tuple(t.name for t in request.tools)
        return await self._commit_model(response, assistant, names, todo,
                                        reservation.remaining_model_steps)

    async def _prepare_request(
        self, snapshot: SessionContextSnapshot, context: ContextSnapshot | None,
    ) -> tuple[LLMRequest, float | None] | Result:
        runtime, config = self.runtime, self.config.compaction
        model = runtime._context_messages(snapshot)
        start = snapshot.compaction.covered_message_count if snapshot.compaction else 0
        indices = {id(msg): i for i, msg in enumerate(model.raw_tail, start)}
        indices.update((id(msg), i) for i, msg in model.protected_prefix_messages)
        tools = self._select(snapshot)
        window = cast(SessionContextWindow, snapshot.header.context_window)
        request, output = runtime._build_model_request(
            history=project_history(model, snapshot.compaction), options=self.options,
            context_window=window, tool_selection=tools,
        )
        estimate = self.env.provider.estimate_input_tokens
        projection = project_context_request(
            runtime._measure_model_request(request, context), source_indices=indices,
            config=self.config.context_policy, trigger_tokens=config.trigger_tokens,
            target_tokens=config.prune_target_tokens, projections=window.result_projections,
            estimate_input_tokens=estimate, snapshot=context, select_optional=True,
            optional_tool_names=tools.optional_names,
        )
        measured = projection.measured
        request = measured.request
        if measured.input_tokens >= config.trigger_tokens:
            def replay(candidate: MeasuredRequest) -> MeasuredRequest:
                return replay_context_request(
                    candidate, source_indices=indices, projections=window.result_projections,
                    estimate_input_tokens=estimate,
                )

            def build(history: list[Msg]) -> MeasuredRequest:
                messages = self.env.assembler.build_conversation(
                    context_output=output, history=history, current_input=None
                ).messages
                candidate = request.model_copy(update={"messages": messages})
                return replay(runtime._measure_model_request(candidate, projection.snapshot))

            selected = ToolContextSelection(
                tuple(tool.name for tool in request.tools), (), request.tool_choice
            )
            compacted = await self._compact(
                measured, build, replay, model, projection.snapshot, selected, snapshot
            )
            if isinstance(compacted, Result):
                return compacted
            request = compacted.request

        remaining = self.commits.remaining_deadline_seconds()
        if remaining is not None and remaining <= 0:
            return self._finish(Outcome.DEADLINE_EXCEEDED)
        if self._cancelled():
            return self._finish(Outcome.CANCELLED)
        if projection.additions:
            self.commits.commit_context_projection(commit.RuntimeContextProjectionCommit(
                cursor_before=self.cursor, expected_session_revision=snapshot.header.revision,
                additions=projection.additions,
            ))
        return request, remaining

    async def _claim_input(self) -> tuple[RuntimeSteeringPort, SteeringInput] | None:
        steering = cast(RuntimeSteeringPort, self.steering)
        item = await steering.claim(self.activation.run_id, self.activation.activation_id)
        return (steering, item) if item else None

    async def _commit_model(
        self, response: LLMResponse, assistant: Msg, names: tuple[str, ...],
        todo: TodoSnapshot | None, remaining_steps: int,
    ) -> Result | None:
        cursor, state = self.cursor, self._read_state()
        step, reminder = cursor.step_index, cursor.todo_reminder_step
        prepared: tuple[RuntimeToolCall, ...] = ()
        claim = None
        self.plan = None
        if assistant.tool_calls:
            self.plan = self._plan(assistant, names)
            after = Cursor(
                position="tool_batch", visible_tool_names=names, todo_reminder_step=reminder,
                step_index=step, tool_calls=tuple(assistant.tool_calls),
                assistant_message=assistant, read_state=state,
            )
            prepared = self._facts(self.plan.calls)
        else:
            if self.steering is not None:
                if stopped := self._stop():
                    return stopped
                claim = await self._claim_input()
            remind = (
                claim is None and todo is not None and reminder is None
                and (todo.error is not None or any(
                    item.status is not TodoStatus.COMPLETED for item in todo.items
                ))
                and remaining_steps > 0 and not self._expired()
            )
            again = claim is not None or remind
            after = Cursor(
                position="before_model" if again else "outcome_ready", visible_tool_names=(),
                step_index=step + int(again), todo_reminder_step=step + 1 if remind else reminder,
                assistant_message=None if again else assistant, read_state=state,
            )
        with _steering_commit(assistant, claim) as delta:
            committed = self.commits.commit_model_step(commit.RuntimeModelStepCommit(
                cursor_before=cursor, message_delta=delta, assistant_message=assistant,
                input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                total_tokens=response.total_tokens, prepared_tool_calls=prepared,
                cursor_after=after,
                resumability=lc.CheckpointResumability.OUTCOME_READY
                if after.position == "outcome_ready" else lc.CheckpointResumability.SAFE,
            ))
            if committed != after:
                raise IrisRunConflictError("model-step commit 返回了意外 cursor")
            self.cursor = committed
        return None

    async def _summary_batch(self, request: LLMRequest, deadline: float) -> LLMResponse | Result:
        # 重试沿用本次压缩的绝对期限，已返回的用量先记账，再检查摘要内容。
        retryable = (errors.IrisAPIConnectionError, errors.IrisRateLimitExceededError, TimeoutError)
        retried = False
        while True:
            if stopped := self._stop(deadline):
                return stopped
            limits = (deadline - asyncio.get_running_loop().time(),
                      self.commits.remaining_deadline_seconds(), request.timeout)
            timeout = min(limit for limit in limits if limit is not None)
            try:
                with self.env.observability.bind({"iris.model.purpose": "compaction"}):
                    response = await asyncio.wait_for(self.env.provider.complete(
                        request.model_copy(update={"timeout": timeout})
                    ), timeout)
            except (errors.IrisProviderError, TimeoutError) as exc:
                if usage := _provider_error_usage(exc):
                    self.commits.record_compaction_usage(usage)
                if not isinstance(exc, retryable):
                    raise
                if stopped := self._stop(deadline):
                    return stopped
                if retried:
                    raise
                retried = True
                continue
            self.commits.record_compaction_usage(_usage(response))
            return self._stop(deadline) or response

    async def _summarize(
        self, request: LLMRequest, snapshot: SessionContextSnapshot, end: int, deadline: float,
    ) -> lc.SessionCompaction | Result:
        prompts = snapshot_prompts(self.env.prompt_source)
        system = compact.render_prompt(prompts, "compaction", {
            "working_memory_enabled": self.config.context_policy.working_memory
        }).strip()
        previous = snapshot.compaction
        summary = previous.summary if previous else None
        start = previous.covered_message_count if previous else 0
        records = summaries.serialize_history(list(snapshot.raw_tail[:end - start]), start)
        position = (0, 0)
        while position[0] < len(records):
            batch = summaries.next_summary_batch(
                request, summary, records, position, self.config.compaction,
                self.env.provider.estimate_input_tokens, system_prompt=system,
                prompt_snapshot=prompts,
            )
            response = await self._summary_batch(batch.request, deadline)
            if isinstance(response, Result):
                return response
            summary = summaries.consume_summary_response(response)
            position = batch.next_position
        return lc.SessionCompaction.model_construct(summary=summary, covered_message_count=end)

    async def _compact(
        self, measured: MeasuredRequest, build: Callable[[list[Msg]], MeasuredRequest],
        replay: Callable[[MeasuredRequest], MeasuredRequest], model: SessionContextSnapshot,
        context: ContextSnapshot | None, tools: ToolContextSelection,
        snapshot: SessionContextSnapshot,
    ) -> MeasuredRequest | Result:
        config = self.config.compaction
        before = measured.input_tokens
        end = compact.select_compaction_end(snapshot=model, config=config, build_request=build)
        if end is None:
            if before <= config.input_budget_tokens:
                return measured
            raise errors.IrisContextCompactionError(
                "输入超过预算且没有新增可压缩历史", code="CONTEXT_COMPACTION_UNAVAILABLE"
            )
        if capture := self.env.capture_port:
            capture.request_capture(self.activation.run_id, snapshot.header.message_count)
        deadline = asyncio.get_running_loop().time() + config.timeout_seconds
        self._emit("context.compaction.started")
        completed = False
        try:
            compaction = await self._summarize(measured.request, snapshot, end, deadline)
            if isinstance(compaction, Result):
                return compaction
            history = project_history(model, compaction)
            window = cast(SessionContextWindow, snapshot.header.context_window)
            if self.env.memory_service is None and not window.memory_overview:
                updated, candidate = SessionContextWindow(), build(history)
            else:
                updated, candidate = await self.runtime._adopt_context_window(
                    history=history, options=self.options, context_snapshot=context,
                    input_budget_tokens=config.trigger_tokens, tool_selection=tools,
                )
                candidate = replay(candidate)
            retained = tuple(p for p in window.result_projections if p.message_index >= end)
            if retained:
                updated = updated.model_copy(update={"result_projections": retained})
            if stopped := self._stop(deadline):
                return stopped
            after = candidate.input_tokens
            if after > config.trigger_tokens or after >= before:
                raise errors.IrisContextCompactionError(
                    "摘要后的完整请求未缩小或仍超过自动摘要额度", code="CONTEXT_COMPACTION_FAILED"
                )
            self.commits.commit_compaction(commit.RuntimeCompactionCommit(
                cursor_before=self.cursor, expected_session_revision=snapshot.header.revision,
                compaction=compaction, context_window=updated,
                before_input_tokens=before, after_input_tokens=after,
            ))
            completed = True
            return candidate
        except errors.IrisCancellationRequestedError:
            return self._finish(Outcome.CANCELLED)
        except Exception as exc:
            error = RunErrorInfo(
                code="PROVIDER_TIMEOUT", message=str(exc) or "摘要请求超时", source="provider"
            ) if isinstance(exc, TimeoutError) else _normalize_run_error(exc)
            if error.source == "provider":
                error = error.model_copy(update={
                    "details": {**error.details, "operation": "compaction"}
                })
            return Result(outcome=Outcome.FAILED, cursor=self.cursor, error=error)
        finally:
            self._emit("context.compaction.completed" if completed else "context.compaction.failed")

    async def _provider(self, request: LLMRequest) -> LLMResponse | Result:
        cursor = self.cursor
        with self.env.observability.bind({"iris.model.purpose": "main"}):
            request = request.model_copy(update={"stream": self.sink is not None})
            if self.sink is None:
                return await self.env.provider.complete(request)
            provider = streaming_provider_for(self.env.provider)
            if provider is None:
                raise errors.IrisProviderStreamError(
                    "Provider 不支持 runtime streaming capability",
                    provider=self.config.model.provider,
                )
            event_stream = provider.stream(request)
            usage: lc.TokenUsage | None = None
            try:
                async for event in event_stream:
                    if isinstance(event, ev.ModelUsageUpdated):
                        usage = _usage(event.usage)
                    try:
                        self._emit("model.event", event=event)
                    except Exception as exc:
                        raise _RuntimeSinkEmissionError(exc) from exc
                    if isinstance(event, ev.ModelResponseCompleted):
                        return event.response
                    if isinstance(event, (ev.ModelResponseFailed, ev.ModelResponseCancelled)):
                        return _provider_stream_failure(cursor, event, usage)
            finally:
                # Terminal 会提前结束 async for，仍需释放 provider iterator 及其底层连接。
                close = getattr(event_stream, "aclose", None)
                if close is not None:
                    try:
                        await close()
                    except Exception:
                        _logger.warning("关闭 provider typed stream 失败", exc_info=True)

            interrupted = errors.IrisProviderStreamInterruptedError(
                "Provider stream 在合法终态前结束", provider=self.config.model.provider
            )
            return _failed_activation(cursor, interrupted, model_failure_usage=usage)

    def _plan(self, assistant: Msg, names: tuple[str, ...]) -> ToolBatchPlan:
        start = self.cursor.next_tool_index
        for i, call in enumerate(assistant.tool_calls[start:], start + 1):
            self._emit("tool.preparing", call=call, ordinal=i)
        # 已关联的子任务从原调用继续，不再经过外层权限预检。
        subagents = self.bridge.callable_names(names, subagents_only=True)
        projection = self.projection
        projected = (projection.tool_use_id if isinstance(projection, ToolResult)
                     else projection.tool_call_id if projection else None)
        linked = {
            call.id for call in assistant.tool_calls if call.name in subagents
            and (call.id == projected or self.commits.load_subagent_link(tool_call_id=call.id))
        }
        return self.bridge.preflight_once(
            assistant_message=assistant, visible_tool_names=names, continuations=linked,
            **self.scope,
        )

    def _fact(self, item: PreparedToolCall, ordinal: int | None = None) -> RuntimeToolCall:
        return commit.build_runtime_tool_call(
            activation=self.activation, cursor=self.cursor, prepared=item,
            workspace_root=self.env.workspace_root, ordinal=ordinal,
        )

    def _facts(self, calls: Sequence[PreparedToolCall]) -> tuple[RuntimeToolCall, ...]:
        start = self.cursor.next_tool_index
        return tuple(self._fact(item, i) for i, item in enumerate(calls[start:], start + 1))

    def _suspend(self, calls: Sequence[PreparedToolCall], item: PreparedToolCall) -> Result:
        cursor, request = self.cursor, cast(HumanInteractionRequest, item.human_request)
        suspended = self.commits.suspend(commit.RuntimeSuspension(
            cursor_before=cursor, assistant_message=cast(Msg, cursor.assistant_message),
            prepared_tool_calls=self._facts(calls), cursor=cursor, interaction_request=request,
        ))
        interaction, a = suspended.interaction, self.activation
        if (suspended.cursor != cursor or interaction.session_id != a.session_id
                or interaction.run_id != a.run_id or interaction.step_index != cursor.step_index
                or interaction.request != request):
            raise IrisRunConflictError("suspension commit 返回了意外 projection")
        self._record_tool_decision(
            item, "suspended", interaction_id=suspended.interaction.interaction_id,
            interaction_kind=request.prompt.kind.value,
        )
        return self._waiting(suspended)

    def _waiting(self, suspended: commit.RuntimeSuspensionResult) -> Result:
        return Result(outcome=Outcome.SUSPENDED, cursor=suspended.cursor,
                      assistant_message=self.cursor.assistant_message,
                      suspension=suspended.interaction)

    def _slot(self, item: PreparedToolCall) -> CommandStopSlot | None:
        return self.env.command_stop_slots.get((self.activation.run_id, item.tool_use.id))

    def _release(self, item: PreparedToolCall) -> None:
        self.env.command_stop_slots.pop((self.activation.run_id, item.tool_use.id), None)

    async def _tools(self) -> Result | None:
        cursor = self.cursor
        if self.plan is None:
            self.plan = self._plan(cast(Msg, cursor.assistant_message), cursor.visible_tool_names)
        calls, index = self.plan.calls, cursor.next_tool_index
        item = calls[index]
        projection, self.projection = self.projection, None
        if projection is not None:
            _validate_interaction_projection(projection, self._fact(item), item.human_request)
        elif item.human_request is not None:
            return self._suspend(calls, item)
        elif self.options.tool_error_policy is lc.ToolErrorPolicy.RETURN_TO_MODEL:
            safe = self.bridge.tool_executor._is_read_only_concurrency_safe
            window = list(takewhile(safe, calls[index:index + _MAX_PARALLEL_TOOL_CALLS]))
            if len(window) > 1:
                return await self._parallel(window)

        ready = projection if isinstance(projection, ToolResult) else item.preflight_result
        if ready is not None:
            kind = "interaction" if ready is projection else "preflight"
            self._record_tool_decision(item, kind, code=ready.error.code if ready.error else None)
            return await self._settle(item, ready)
        approved = projection if isinstance(projection, RuntimeApprovedToolCall) else None
        if isinstance(item.tool, SubagentTool):
            return await self._child(item, approved is not None)
        if self._cancelled():
            return self._finish(Outcome.CANCELLED)
        run = self._tool_run(index, item, approved)
        try:
            completion = await self._invoke(run)
        except errors.IrisToolOutcomeUnknownError as exc:
            return _unknown_tool_outcome(cursor, item, exc.message,
                                         stop_receipt=exc.stop_receipt, stop_slot=self._slot(item))
        except (errors.IrisCancellationRequestedError, TimeoutError) as exc:
            cancelled = isinstance(exc, errors.IrisCancellationRequestedError)
            if run.guard.claim_for(item.tool_use.id) is not None:
                reason = "工具 claim 后收到取消" if cancelled else "工具 claim 后执行超时"
                return _unknown_tool_outcome(cursor, item, reason, stop_slot=self._slot(item))
            if cancelled or self._expired():
                return self._finish(Outcome.CANCELLED if cancelled else Outcome.DEADLINE_EXCEEDED)
            return Result(outcome=Outcome.FAILED, cursor=cursor,
                          assistant_message=cursor.assistant_message, error=_tool_timeout_error())
        return await self._settle(item, completion.result, run.guard, run.failure(completion))

    async def _child(self, item: PreparedToolCall, approved: bool) -> Result | None:
        call_id = item.tool_use.id
        call = SubagentParentCall(self.activation.run_id, call_id)
        linked = self.commits.load_subagent_link(tool_call_id=call_id) is not None
        if not linked:
            self._emit("tool.started", call=item.tool_use, ordinal=self.cursor.next_tool_index + 1)
        outcome = await self.bridge.execute_subagent_prepared(
            item, **self.scope, approved_tool_call_id=call_id if approved else None,
            linked_continuation=linked,
        )
        if stopped := self._stop():
            slot = self._slot(item)
            return stopped.model_copy(update={
                "stop_receipt": slot.receipt if slot else None, "stop_call_id": call_id
            })
        if isinstance(outcome, ChildWaiting):
            self._release(item)
            return self._waiting(self.commits.rebind_subagent_proxy(
                call=call, waiting=outcome, cursor=self.cursor
            ))
        linked = self.commits.load_subagent_link(tool_call_id=call_id) is not None
        return await self._settle(item, outcome, child=call if linked else None)

    def _tool_run(
        self, index: int, item: PreparedToolCall, approval: RuntimeApprovedToolCall | None = None,
    ) -> _ToolRun:
        guard = EffectGuard(
            activation=self.activation, cursor=self.cursor, commits=self.commits,
            workspace_root=self.env.workspace_root, tool_index=index,
            interaction_id=approval.interaction_id if approval else None,
        )
        return _ToolRun(item, guard, self)

    async def _invoke(self, run: _ToolRun) -> _ToolCompletion:
        limits = (self.commits.remaining_deadline_seconds(), self.options.tool_timeout_seconds)
        timeout = min((limit for limit in limits if limit is not None), default=None)
        approved = run.prepared.tool_use.id if run.guard.interaction_id else None
        operation = self.bridge.execute_prepared(
            run.prepared, **self.scope, effect_guard=run, execution_control=run.control,
            approved_tool_call_id=approved, tool_timeout_seconds=self.options.tool_timeout_seconds,
        )
        return await _execute_tool_with_timeout(operation, timeout, run.prepared.timeout_owner)

    async def _settle(
        self, item: PreparedToolCall, result: ToolResult, guard: EffectGuard | None = None,
        control: BaseException | None = None, child: SubagentParentCall | None = None,
    ) -> Result | None:
        assistant, slot = self.cursor.assistant_message, self._slot(item)
        receipt = slot.receipt if slot else None
        cleanup = slot.cleanup_error if slot else None
        error = control or cleanup
        await self._commit_tool(item, result, guard, error is None, child)
        stopped = _post_tool_control_outcome(
            cursor=self.cursor, assistant_message=assistant, run_cancelled=self._cancelled(),
            deadline_expired=self._expired(), error=error, stop_receipt=receipt,
            stop_call_id=item.tool_use.id, cleanup_error=cleanup,
        )
        if stopped is not None:
            return stopped
        if _stops_on_tool_error(result, self.options.tool_error_policy):
            return Result(
                outcome=Outcome.FAILED, cursor=self.cursor, assistant_message=assistant,
                error=_tool_run_error(result), stop_receipt=receipt,
                stop_call_id=item.tool_use.id if receipt or cleanup else None,
            )
        self._release(item)
        return None

    async def _commit_tool(
        self, item: PreparedToolCall, result: ToolResult, guard: EffectGuard | None,
        allow_steering: bool, child: SubagentParentCall | None = None,
    ) -> None:
        cursor, call_id = self.cursor, item.tool_use.id
        call = (guard.call_for(call_id) if guard else None) or self._fact(item)
        after = _project_tool_result_cursor(cursor, result, read_state=self._read_state())
        claim = None
        if (allow_steering and child is None and after.position == "before_model"
                and self.steering is not None and not _task_cancellation_pending()
                and not _stops_on_tool_error(result, self.options.tool_error_policy)
                and not self._cancelled() and not self._expired()):
            claim = await self._claim_input()
        with _steering_commit(result.to_msg(), claim) as delta:
            if child is not None:
                committed = self.commits.finalize_subagent_result(
                    call=child, result=result, cursor_after=after
                )
            else:
                committed = self.commits.commit_tool_result(commit.RuntimeToolResultCommit(
                    tool_call=call, claim=guard.claim_for(call_id) if guard else None,
                    result=result, message_delta=delta, cursor_after=after,
                ))
            if committed != after:
                raise IrisRunConflictError("tool-result commit 返回了意外 cursor")
            self.cursor = committed
        self._emit("tool.completed", call=item.tool_use, ordinal=call.ordinal,
                   result=result, step=call.step_index)

    async def _parallel(self, window: list[PreparedToolCall]) -> Result | None:
        self.bridge._initialize_parallel_read_state(self.activation.session_id, window)
        start = self.cursor.next_tool_index
        runs = [self._tool_run(i, item) for i, item in enumerate(window, start)]
        tasks = [asyncio.create_task(self._invoke(run)) for run in runs]
        positions = {task: index for index, task in enumerate(tasks)}
        pending = set(tasks)
        stop_index = None
        failure: BaseException | None = None
        external: asyncio.CancelledError | None = None
        cancelled = expired = False
        try:
            while pending and failure is None:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for i in sorted(positions[task] for task in done):
                    try:
                        failure = runs[i].failure(tasks[i].result())
                    except BaseException as exc:
                        failure = exc
                    cancelled, expired = self._cancelled(), self._expired()
                    if failure is None and (cancelled or expired):
                        failure = errors.IrisCancellationRequestedError("工具窗口停止")
                    if failure is not None:
                        stop_index = i
                        break
        except asyncio.CancelledError as exc:
            external = exc

        # 首次停止后只取消一次。即使外层再次取消，也要收回所有任务的实际结果。
        for task in pending:
            task.cancel()
        while pending:
            try:
                _, pending = await asyncio.wait(pending)
            except asyncio.CancelledError as exc:
                external = exc
        # 按原顺序提交第一个中断点之前的结果，后缀只回收异常。
        assistant = self.cursor.assistant_message
        gap = len(tasks)
        for i, (task, run) in enumerate(zip(tasks, runs, strict=True)):
            if task.cancelled() or task.exception() is not None:
                gap = min(gap, i)
            elif i < gap:
                await self._commit_tool(run.prepared, task.result().result, run.guard,
                                        failure is None and external is None)
        if external is not None:
            raise external
        if _task_cancellation_pending():
            raise asyncio.CancelledError
        if failure is not None and not isinstance(failure, (
            errors.IrisCancellationRequestedError, errors.IrisToolOutcomeUnknownError,
            errors.IrisCommandCleanupError, TimeoutError,
        )):
            raise failure

        slots = [self._slot(run.prepared) for run in runs]
        stop_index = next((i for i, slot in enumerate(slots) if slot and slot.cleanup_error),
                          stop_index)
        slot = slots[stop_index] if stop_index is not None else None
        receipt = slot.receipt if slot else None
        cleanup = slot.cleanup_error if slot else None
        if isinstance(failure, errors.IrisToolOutcomeUnknownError):
            receipt = receipt or failure.stop_receipt
        if isinstance(failure, errors.IrisCommandCleanupError):
            cleanup = cleanup or failure
        call_id = (runs[stop_index].prepared.tool_use.id
                   if stop_index is not None and (receipt or cleanup) else None)

        # 缺口之后即使已有结果也不能越序提交，已认领的调用不能重放。
        for run in runs[gap:]:
            if run.guard.claim_for(run.prepared.tool_use.id) is not None:
                unknown = _unknown_tool_outcome(
                    self.cursor, run.prepared, "并发工具窗口存在未提交的 claimed 调用",
                    stop_receipt=receipt,
                )
                return unknown.model_copy(update={"cleanup_error": cleanup,
                                                  "stop_call_id": call_id})
        stopped = _post_tool_control_outcome(
            cursor=self.cursor, assistant_message=assistant, error=failure,
            run_cancelled=cancelled if failure else self._cancelled(),
            deadline_expired=expired if failure else self._expired(),
            stop_receipt=receipt, stop_call_id=call_id, cleanup_error=cleanup,
        )
        if stopped is None:
            for run in runs:
                self._release(run.prepared)
        return stopped

    def _record_tool_decision(
        self, prepared: PreparedToolCall, decision: str, *, code: str | None = None,
        interaction_id: str | None = None, interaction_kind: str | None = None,
    ) -> None:
        obs = self.env.observability
        if not obs.enabled:
            return
        fields = {
            "gen_ai.tool.call.id": prepared.tool_use.id, "gen_ai.tool.name": prepared.tool_use.name,
            "iris.tool.decision": decision, "iris.tool.code": code,
            "iris.interaction.id": interaction_id, "iris.interaction.kind": interaction_kind,
        }
        obs.event(trace.get_current_span(), "iris.tool.decision",
                  {k: v for k, v in fields.items() if v is not None})

def _project_tool_result_cursor(
    cursor: Cursor, result: ToolResult, *, read_state: dict[str, Any] | None,
) -> Cursor:
    next_index = cursor.next_tool_index + 1
    if next_index == len(cursor.tool_calls):
        return Cursor(
            position="before_model", step_index=cursor.step_index + 1,
            todo_reminder_step=cursor.todo_reminder_step, read_state=read_state,
            visible_tool_names=(),
        )
    return cursor.model_copy(update={
        "next_tool_index": next_index, "tool_results": (*cursor.tool_results, result),
        "read_state": read_state,
    })

def _provider_stream_failure(
    cursor: Cursor, event: ev.ModelResponseFailed | ev.ModelResponseCancelled,
    usage: lc.TokenUsage | None,
) -> Result:
    error = event.error
    return Result(
        outcome=Outcome.FAILED, cursor=cursor, assistant_message=cursor.assistant_message,
        model_failure_usage=usage,
        error=RunErrorInfo(
            code=error.code if error is not None else "PROVIDER_STREAM_ERROR",
            message=error.message if error is not None else "Provider stream cancelled",
            source="provider",
            details={
                "retryable": error.retryable if error is not None else False,
                "semantic_output_emitted": event.semantic_output_emitted,
                "model_stream_id": event.scope.model_stream_id,
            },
        ),
    )

@contextmanager
def _steering_commit(
    message: Msg, claim: tuple[RuntimeSteeringPort, SteeringInput] | None,
) -> Iterator[tuple[Msg, ...]]:
    if claim is None:
        yield (message,)
        return
    steering, item = claim
    committed = False
    try:
        yield message, item.message
        committed = True
    finally:
        try:
            if committed:
                steering.acknowledge(item.submission_id)
            else:
                steering.fail(item.submission_id, "commit_failed")
        except Exception:
            _logger.exception("Steering 回执失败 %s", item.submission_id)

def _validate_interaction_projection(
    projection: ToolResult | RuntimeApprovedToolCall, subject: RuntimeToolCall,
    request: HumanInteractionRequest | None,
) -> None:
    call_id = (projection.tool_use_id if isinstance(projection, ToolResult)
               else projection.tool_call_id)
    if call_id != subject.tool_call_id or projection.tool_name != subject.tool_name:
        raise IrisRunConflictError("interaction projection 与 pending gate 不匹配")
    question = request is not None and isinstance(request.prompt, QuestionPrompt)
    if isinstance(projection, RuntimeApprovedToolCall):
        if question or projection.fingerprint != subject.fingerprint:
            raise IrisRunConflictError("interaction projection 与 pending gate 不匹配")
        return
    if question:
        if projection.is_error:
            raise IrisRunConflictError("question interaction projection 必须是回答结果")
        return
    error = projection.error
    if not projection.is_error or error is None or error.code != "USER_REJECTED":
        raise IrisRunConflictError("permission interaction projection 必须是批准或拒绝")

def _post_tool_control_outcome(
    *, cursor: Cursor, assistant_message: Msg | None, run_cancelled: bool, deadline_expired: bool,
    error: BaseException | None, stop_receipt: CommandStopReceipt | None, stop_call_id: str | None,
    cleanup_error: errors.IrisCommandCleanupError | None,
) -> Result | None:
    if _task_cancellation_pending():
        raise asyncio.CancelledError
    if isinstance(error, asyncio.CancelledError):
        raise error
    run_error = None
    if isinstance(error, errors.IrisToolOutcomeUnknownError):
        outcome = Outcome.OUTCOME_UNKNOWN
        run_error = _normalize_run_error(error)
        stop_receipt = stop_receipt or error.stop_receipt
    elif deadline_expired:
        outcome = Outcome.DEADLINE_EXCEEDED
    elif run_cancelled or isinstance(error, errors.IrisCancellationRequestedError):
        outcome = Outcome.CANCELLED
    elif isinstance(error, TimeoutError):
        outcome = Outcome.FAILED
        run_error = _tool_timeout_error()
    elif cleanup_error is not None or isinstance(error, errors.IrisCommandCleanupError):
        cleanup_error = cleanup_error or cast(errors.IrisCommandCleanupError, error)
        outcome = Outcome.FAILED
        run_error = _normalize_run_error(cleanup_error)
    elif error is not None:
        raise error
    else:
        return None
    return Result(
        outcome=outcome, cursor=cursor, assistant_message=assistant_message, error=run_error,
        stop_receipt=stop_receipt,
        stop_call_id=stop_call_id if stop_receipt or cleanup_error else None,
        cleanup_error=cleanup_error,
    )

def _normalize_run_error(error: Exception) -> RunErrorInfo:
    if isinstance(error, errors.IrisError):
        return RunErrorInfo(
            code=error.runtime_code, message=str(error), source=cast(Any, error.runtime_source),
            details=dict(error.context),
        )
    return RunErrorInfo(code="RUNTIME_ERROR", message=str(error), source="runtime")

def _usage(value: LLMResponse | ev.ModelUsageSnapshot) -> lc.TokenUsage:
    return lc.TokenUsage.model_construct(input_tokens=value.input_tokens,
                                         output_tokens=value.output_tokens,
                                         total_tokens=value.total_tokens)

def _provider_error_usage(error: Exception) -> lc.TokenUsage | None:
    usage = error.context.get("usage") if isinstance(error, errors.IrisProviderError) else None
    return lc.TokenUsage.model_construct(**usage) if usage is not None else None

def _failed_activation(
    cursor: Cursor, error: Exception, *, model_failure_usage: lc.TokenUsage | None = None,
) -> Result:
    return Result(
        outcome=Outcome.FAILED, cursor=cursor, assistant_message=cursor.assistant_message,
        error=_normalize_run_error(error), model_failure_usage=model_failure_usage,
    )

def _tool_run_error(result: ToolResult) -> RunErrorInfo:
    if result.error is None:
        return RunErrorInfo(code="TOOL_ERROR", message="工具执行失败", source="tool")
    return RunErrorInfo(
        code=result.error.code, message=result.error.message, source="tool",
        details=result.error.details,
    )

def _stops_on_tool_error(result: ToolResult, policy: lc.ToolErrorPolicy) -> bool:
    hook = result.error is not None and result.error.code in {"HOOK_REJECTED", "HOOK_ERROR"}
    return result.is_error and policy is lc.ToolErrorPolicy.STOP and not hook

def _unknown_tool_outcome(
    cursor: Cursor, prepared: PreparedToolCall, message: str, *,
    stop_receipt: CommandStopReceipt | None = None, stop_slot: CommandStopSlot | None = None,
) -> Result:
    cleanup_error = None if stop_slot is None else stop_slot.cleanup_error
    if stop_slot is not None:
        stop_receipt = stop_receipt or stop_slot.receipt
    return Result(
        outcome=Outcome.OUTCOME_UNKNOWN, cursor=cursor, assistant_message=cursor.assistant_message,
        stop_receipt=stop_receipt,
        stop_call_id=prepared.tool_use.id if stop_receipt or cleanup_error else None,
        cleanup_error=cleanup_error,
        error=RunErrorInfo(
            code="TOOL_OUTCOME_UNKNOWN", message=message, source="tool",
            details={"tool_call_id": prepared.tool_use.id},
        ),
    )

def _tool_timeout_error() -> RunErrorInfo:
    return RunErrorInfo(code="TOOL_TIMEOUT", message="工具执行超时", source="tool")
