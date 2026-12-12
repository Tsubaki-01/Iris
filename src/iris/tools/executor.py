"""工具预检、权限刷新、执行与结果归一化。"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, cast

from pydantic import BaseModel, ValidationError

from ..command.models import CommandStatus, CommandStopSlot
from ..command.service import CommandBinding
from ..exceptions import (
    IrisCancellationRequestedError,
    IrisToolExecutionError,
    IrisToolNotFoundError,
    IrisToolValidationError,
)
from ..hitl import models as hitl
from ..hooks.dispatcher import HookDispatcher
from ..hooks.models import ToolAfterEvent, ToolBeforeEvent
from ..message import ToolUseBlock
from ..observability.service import Observability
from . import subagent
from ._execution_control import CONTROL_ERRORS, ToolExecutionControlSlot
from ._hooks import consume_tool_hook_control, drain_hook_commands
from ._io import run_tool_io
from ._read_state import ReadFileState
from .artifacts import artifact_store_for, truncate_tool_result
from .base import BaseTool, ToolErrorInfo, ToolExecutionContext, ToolResult, ToolTimeoutOwner
from .circuit import CircuitBreaker
from .discovery import ToolSearchTool
from .middleware import ToolCall, ToolMiddleware, _drain_operation, _run_middleware_chain
from .permissions import (
    DefaultPermissionPolicy,
    PermissionDecision,
    PermissionEffect,
    PermissionPolicy,
)
from .registry import ToolRegistry


class ToolEffectGuard(Protocol):
    """工具进入中间件、执行和产物写入前的副作用登记入口。"""

    def before_effect(self, prepared: PreparedToolCall) -> None:
        """仅在 durable effect claim 成功后返回。"""


@dataclass(frozen=True, slots=True)
class PreparedToolCall:
    """无副作用预检后的一条工具调用计划。"""

    tool_use: ToolUseBlock
    tool: BaseTool | None = None
    validated_input: BaseModel | dict[str, Any] | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    permission: PermissionDecision | None = None
    human_request: hitl.HumanInteractionRequest | None = None
    preflight_result: ToolResult | None = None
    timeout_owner: ToolTimeoutOwner = ToolTimeoutOwner.RUNTIME

    @property
    def _limit(self) -> int | None:
        return self.tool.definition.max_result_chars if self.tool else None

    def _denied(self, decision: PermissionDecision, reason: str | None = None) -> ToolResult:
        return _error(self.tool_use, "PERMISSION_ERROR", reason or decision.reason, self._limit, {
            "require_confirmation": decision.effect is PermissionEffect.REQUIRE_HUMAN,
            "effect": decision.effect.value, **decision.metadata,
        })

    def _blocked(self, approved_id: str | None) -> ToolResult | None:
        if self.preflight_result is not None:
            return self.preflight_result
        if self.human_request and isinstance(self.human_request.prompt, hitl.QuestionPrompt):
            message = "human interaction 必须由 runtime 处理"
            return _error(self.tool_use, "HITL_REQUIRED", message, self._limit)
        decision = self.permission
        if decision and decision.effect is PermissionEffect.REQUIRE_HUMAN:
            return None if approved_id == self.tool_use.id else self._denied(decision)
        return None

    def _request(
        self, decision: PermissionDecision, context: ToolExecutionContext, tool: BaseTool
    ) -> hitl.HumanInteractionRequest | None:
        prompt: hitl.PermissionPrompt | hitl.QuestionPrompt | None = None
        if tool.definition.group == "human":
            builder = getattr(tool, "build_interaction_prompt", None)
            if callable(builder):
                prompt = builder(params=self.validated_input)
        elif decision.effect is PermissionEffect.REQUIRE_HUMAN:
            prompt = hitl.PermissionPrompt(reason=decision.reason)
        if prompt is None:
            return None
        fields = dict(
            tool_call_id=self.tool_use.id, tool_name=tool.name, arguments=self.arguments,
            workspace_root=str(context.workspace_root.resolve()),
        )
        fingerprint = hitl.make_call_fingerprint(
            session_id=context.session_id, run_id=str(context.metadata.get("run_id", "")), **fields
        )
        return hitl.HumanInteractionRequest(
            tool_call=hitl.ToolCallSnapshot(**fields, fingerprint=fingerprint), prompt=prompt
        )

@dataclass(frozen=True, slots=True)
class ToolBatchPlan:
    """保持原始顺序的一组工具预检结果。"""
    calls: tuple[PreparedToolCall, ...] = ()

    @property
    def first_human_gate(self) -> PreparedToolCall | None:
        """返回第一个需要人工交互的调用。"""
        return next((call for call in self.calls if call.human_request is not None), None)

def _error(
    call: ToolUseBlock, code: str, message: str, limit: int | None = None,
    details: dict[str, object] | None = None,
) -> ToolResult:
    result = ToolResult(
        tool_use_id=call.id, tool_name=call.name, is_error=True,
        error=ToolErrorInfo(code=code, message=message, details=details or {}),
    )
    if limit is not None and len(result.model_content) > limit:
        return truncate_tool_result(
            result, max_chars=limit, preview_chars=limit, suffix="\n[错误说明已截断]"
        )
    return result

def _execution_error(
    call: ToolUseBlock, exc: Exception, *, structured: bool, limit: int | None = None
) -> ToolResult:
    if isinstance(exc, (IrisToolValidationError, ValidationError)):
        return _error(call, "VALIDATION_ERROR", str(exc), limit)
    if not isinstance(exc, IrisToolExecutionError):
        return _error(call, "EXECUTION_ERROR", str(exc), limit)
    if structured or exc.message.startswith("ARTIFACT_ERROR:"):
        if match := re.match(r"^([A-Z][A-Z0-9_]+):\s*(.*)$", exc.message):
            return _error(call, match[1], match[2], limit)
    return _error(call, "EXECUTION_ERROR", exc.message, limit)

class ToolExecutor:
    """负责工具预检、执行前授权与调用生命周期。"""

    def __init__(
        self, registry: ToolRegistry, *,
        permission_policy: PermissionPolicy | None = None,
        middleware: Sequence[ToolMiddleware] | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        hook_dispatcher: HookDispatcher | None = None,
        command_binding: CommandBinding | None = None,
        observability: Observability | None = None,
    ) -> None:
        self.registry = registry
        self.permission_policy = permission_policy or DefaultPermissionPolicy()
        self.middleware = list(middleware or ())
        self.circuit_breaker = circuit_breaker
        self.hook_dispatcher, self.command_binding = hook_dispatcher, command_binding
        self.observability = observability if observability is not None else Observability()

    def _prepare_input(self, call: ToolUseBlock) -> PreparedToolCall:
        tool = None
        try:
            tool = self.registry.get(call.name)
            params = tool.validate_input(call.input)
            arguments = params.model_dump() if isinstance(params, BaseModel) else dict(params)
            return PreparedToolCall(call, tool, params, arguments, timeout_owner=tool.timeout_owner)
        except CONTROL_ERRORS:
            raise
        except IrisToolNotFoundError:
            tool = None
            code, message = "NOT_FOUND", f"工具不存在: {call.name}"
        except (IrisToolValidationError, ValidationError) as exc:
            code, message = "VALIDATION_ERROR", str(exc)
        except Exception as exc:
            code, message = "PERMISSION_ERROR", str(exc)
        limit = tool.definition.max_result_chars if tool else None
        return PreparedToolCall(call, tool, preflight_result=_error(call, code, message, limit))

    def _refresh(self, plan: PreparedToolCall, ctx: ToolExecutionContext) -> PreparedToolCall:
        """使用已校验的输入重新裁决，替换上次预检的授权和交互快照。"""
        tool = plan.tool
        if tool is None or plan.validated_input is None:
            return plan
        failure = request = None
        try:
            decision = self.permission_policy.check(tool, plan.arguments, ctx)
            effect = decision.effect
            if effect is PermissionEffect.DENY:
                failure = plan._denied(decision)
            elif effect is PermissionEffect.REQUIRE_HUMAN and tool.definition.group == "human":
                failure = plan._denied(decision, "human interaction tool 不能同时要求额外人工授权")
            else:
                request = plan._request(decision, ctx, tool)
        except CONTROL_ERRORS:
            raise
        except Exception as exc:
            decision = None
            failure = _error(plan.tool_use, "PERMISSION_ERROR", str(exc), plan._limit)
        return replace(plan, permission=decision, human_request=request, preflight_result=failure)

    def prepare_many(
        self, tool_uses: Sequence[ToolUseBlock], context: ToolExecutionContext
    ) -> ToolBatchPlan:
        """只预检，不触发执行生命周期。"""
        plans = (self._prepare_input(call) for call in tool_uses)
        return ToolBatchPlan(tuple(self._refresh(plan, context) for plan in plans))

    async def execute_one(
        self, tool_use: ToolUseBlock, context: ToolExecutionContext, *,
        approved_tool_call_id: str | None = None,
    ) -> ToolResult:
        """校验原始输入并执行一次。"""
        return await self.execute_prepared(
            self._prepare_input(tool_use), context, approved_tool_call_id=approved_tool_call_id
        )

    async def execute_prepared(
        self, prepared: PreparedToolCall, context: ToolExecutionContext, *,
        approved_tool_call_id: str | None = None, effect_guard: ToolEffectGuard | None = None,
    ) -> ToolResult:
        """执行前刷新权限，保留预检时解析的参数。"""
        return await self._execute_current(
            self._refresh(prepared, context), context, approved_tool_call_id, effect_guard
        )

    async def execute_many(
        self, tool_uses: Sequence[ToolUseBlock], context: ToolExecutionContext
    ) -> list[ToolResult]:
        """连续只读调用并行执行，遇到串行调用先收回前一批。"""
        results: list[ToolResult] = []
        batch: list[PreparedToolCall] = []

        def isolated() -> ToolExecutionContext:
            return context.model_copy(update={
                "metadata": deepcopy(context.metadata), "command_stop_slot": CommandStopSlot(),
                "execution_control": None,
            })

        async def flush() -> None:
            if not batch:
                return
            if context.read_state is None and any(p.tool.definition.group == "file" for p in batch):
                context.read_state = ReadFileState()
            tasks = (self._execute_current(p, isolated()) for p in batch)
            results.extend(await asyncio.gather(*tasks))
            batch.clear()

        for call in tool_uses:
            plan = self._refresh(self._prepare_input(call), context)
            if self._is_read_only_concurrency_safe(plan):
                batch.append(plan)
                continue
            await flush()
            local = isolated()
            results.append(await self._execute_current(plan, local))
            if context.read_state is None:
                context.read_state = local.read_state
        await flush()
        return results

    def _is_read_only_concurrency_safe(self, prepared: PreparedToolCall) -> bool:
        tool, args = prepared.tool, prepared.arguments
        if tool is None or prepared.preflight_result or prepared.human_request:
            return False
        try:
            return tool.is_read_only(args) and tool.is_concurrency_safe(args)
        except Exception:
            return False

    def prepare_subagent_continuation(
        self, tool_use: ToolUseBlock, context: ToolExecutionContext
    ) -> PreparedToolCall:
        """恢复已有子调用的原始输入。"""
        return self._prepare_input(tool_use)

    async def execute_subagent_prepared(
        self, prepared: PreparedToolCall, context: ToolExecutionContext, *,
        parent_call: subagent.SubagentParentCall, approved_tool_call_id: str | None = None,
        linked_continuation: bool = False,
    ) -> subagent.SubagentExecutionOutcome:
        """关联的子调用延续原授权，由子运行负责副作用。"""
        plan = prepared if linked_continuation else self._refresh(prepared, context)

        async def delegate() -> subagent.SubagentExecutionOutcome:
            tool = cast(subagent.SubagentTool, plan.tool)
            if context.cancellation is not None:
                context.cancellation.raise_if_requested()
            params = cast(subagent.SubagentCallInput, plan.validated_input)
            outcome = await tool.execute_subagent(params, context, parent_call=parent_call)
            if isinstance(outcome, subagent.ChildWaiting):
                return outcome
            return await self._finalize_result(
                tool_use=plan.tool_use, tool=tool, result=outcome, context=context
            )

        return await self._invoke(plan, context, approved_tool_call_id, delegate)

    async def _execute_current(
        self, plan: PreparedToolCall, ctx: ToolExecutionContext,
        approved: str | None = None, guard: ToolEffectGuard | None = None,
    ) -> ToolResult:
        return await self._invoke(
            plan, ctx, approved, lambda: self._execute_authorized(plan, ctx, guard)
        )

    async def _invoke[T: subagent.SubagentExecutionOutcome](
        self, plan: PreparedToolCall, ctx: ToolExecutionContext,
        approved: str | None, execute: Callable[[], Awaitable[T]],
    ) -> ToolResult | T:
        """两个执行入口共享授权与观测，子调用等待和取消都没有最终正文。"""
        call, obs = plan.tool_use, self.observability
        attributes = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": call.name, "gen_ai.tool.call.id": call.id,
        }
        with obs.scope(f"execute_tool {call.name}", attributes=attributes) as span:
            result: ToolResult | T | None = None
            try:
                result = plan._blocked(approved)
                if result is None:
                    ctx.call_id, ctx.tool_name = call.id, call.name
                    result = await execute()
                return result
            except (IrisCancellationRequestedError, asyncio.CancelledError):
                obs.attributes(span, {"iris.driver.outcome": "cancelled"})
                raise
            finally:
                final = result if isinstance(result, ToolResult) else None
                obs.record_tool(span, plan.arguments, final)
                if final and final.is_error:
                    obs.error(span, final.error.message if final.error else "Tool execution failed")

    async def _execute_authorized(
        self, plan: PreparedToolCall, ctx: ToolExecutionContext, guard: ToolEffectGuard | None
    ) -> ToolResult:
        tool, call = cast(BaseTool, plan.tool), plan.tool_use
        breaker, dispatcher = self.circuit_breaker, self.hook_dispatcher
        if breaker is not None:
            try:
                breaker.before_call(tool.name)
            except IrisToolExecutionError as exc:
                code = str(exc.context.get("code", "CIRCUIT_OPEN"))
                return _error(call, code, exc.message, plan._limit, exc.context)
        signal = ctx.cancellation
        if signal is not None:
            signal.raise_if_requested()
        if guard is not None:
            guard.before_effect(plan)
            if signal is not None:
                signal.raise_if_requested()

        control = ToolExecutionControlSlot()
        body: ToolResult | None = None
        last: ToolResult | None = None
        revealed: tuple[str, ...] | None = None
        feedback: tuple[str, ...] = ()

        def remember(value: ToolResult) -> None:
            nonlocal last
            if body is not None:
                last = value

        def failure(exc: Exception) -> ToolResult:
            return _execution_error(call, exc, structured=tool.definition.group == "file")

        async def leaf() -> ToolResult:
            """熔断和发现只采纳真实执行结果，保留原异常供中间件处理。"""
            nonlocal body, last, revealed
            try:
                if signal is not None:
                    signal.raise_if_requested()
                body = await tool.arun(plan.validated_input, ctx)
            except CONTROL_ERRORS as exc:
                control.record(exc)
                raise
            except Exception as exc:
                body = failure(exc)
                raise
            finally:
                if body is not None:
                    last = body
                    if breaker is not None:
                        breaker.after_result(tool.name, body)
            if isinstance(tool, ToolSearchTool) and not body.is_error:
                revealed = tuple(body.metadata["context_revealed_tools"])
            return body

        async def operation() -> ToolResult:
            nonlocal feedback
            run_id, activation_id = ctx.metadata.get("run_id"), ctx.metadata.get("activation_id")
            if dispatcher is not None:
                fields = dict(
                    agent_id=ctx.agent_id, session_id=ctx.session_id, run_id=run_id,
                    activation_id=activation_id, workspace=str(ctx.workspace_root),
                    call_id=call.id, tool_name=call.name, arguments=plan.arguments,
                )
                before = await dispatcher.dispatch(ToolBeforeEvent(**fields), cancellation=signal)
                if before.control is not None:
                    await consume_tool_hook_control(
                        before.control, ctx, self.command_binding, body_known=False
                    )
                if before.rejection is not None:
                    return _error(call, before.rejection.code, before.rejection.reason)
            try:
                if self.middleware:
                    snapshot = ToolCall(
                        call.id, call.name, deepcopy(plan.arguments), ctx.agent_id, ctx.session_id,
                        run_id, activation_id, ctx.workspace_root,
                    )
                    result = await _run_middleware_chain(
                        self.middleware, snapshot, leaf, control=control, remember_result=remember,
                        middleware_error=lambda err: _error(call, "MIDDLEWARE_ERROR", str(err)),
                    )
                else:
                    result = await leaf()
            except CONTROL_ERRORS:
                raise
            except Exception as exc:
                result = failure(exc)
            remember(result)
            slot = ctx.command_stop_slot
            if (
                dispatcher is not None and body is not None and control.control is None
                and slot.cleanup_error is None
                and slot.status not in {
                    CommandStatus.CANCELLED, CommandStatus.ENVIRONMENT_INTERRUPTED
                }
                and not (signal is not None and signal.requested)
                and (slot.receipt is None or slot.status is CommandStatus.TIMED_OUT)
            ):
                if slot.receipt is not None:
                    await drain_hook_commands(ctx, self.command_binding)
                event = ToolAfterEvent(
                    **fields, body_status="error" if body.is_error else "success",
                    result=result.model_copy(update={
                        "tool_use_id": call.id, "tool_name": call.name, "hook_feedback": (),
                    }),
                )
                after = await dispatcher.dispatch(event, cancellation=signal)
                feedback = after.feedback
                if after.control is not None:
                    await consume_tool_hook_control(
                        after.control, ctx, self.command_binding, body_known=True
                    )
            return result

        try:
            task = asyncio.create_task(operation())
            await _drain_operation(task, control, signal=signal)
            result = task.result()
        except CONTROL_ERRORS as exc:
            control.record(exc)
        except Exception as exc:
            result = failure(exc)
        if control.control is not None:
            if last is None or ctx.execution_control is None:
                raise control.control.error
            ctx.execution_control.record(control.control.error)
            result = last
        return await self._finalize_result(
            tool_use=call, tool=tool, context=ctx, revealed_tools=revealed,
            result=result.model_copy(update={"hook_feedback": feedback}),
        )

    async def _finalize_result(
        self, *, tool_use: ToolUseBlock, tool: BaseTool, result: ToolResult,
        context: ToolExecutionContext, revealed_tools: tuple[str, ...] | None = None,
    ) -> ToolResult:
        """在同一工作线程绑定真实身份和发现结果，按最终正文预算落盘一次。"""
        spec = tool.definition

        def persist() -> ToolResult:
            metadata = result.metadata.copy()
            for key in ("context_retention", "context_tool_name", "context_revealed_tools"):
                metadata.pop(key, None)
            if isinstance(extra := metadata.get("extra"), dict):
                metadata["extra"] = extra.copy()
                metadata["extra"].pop("context_revealed_tools", None)
            if revealed_tools is not None and not result.is_error:
                metadata["context_revealed_tools"] = list(revealed_tools)
            metadata.update(context_retention=spec.context_retention, context_tool_name=spec.name)
            normalized = result.model_copy(update={
                "tool_use_id": tool_use.id, "tool_name": tool_use.name, "metadata": metadata,
            })
            store = artifact_store_for(
                context, preview_chars=spec.preview_chars, preview_mode=spec.preview_mode
            )
            return store.persist_if_large(normalized, max_chars=spec.max_result_chars)

        try:
            return await run_tool_io(persist)
        except IrisToolExecutionError as exc:
            return _execution_error(tool_use, exc, structured=True, limit=spec.max_result_chars)
