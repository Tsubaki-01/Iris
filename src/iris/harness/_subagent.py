"""Sub Agent 的 shared-store child 编排与最小工具结果投影。"""

from __future__ import annotations

import asyncio
import logging
import sys
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from .. import exceptions as err
from ..agents import AgentConfig, load_agent_config
from ..command import CommandStopSlot
from ..hitl import models as hitl
from ..hitl.models import SubagentExpiryOwner
from ..lifecycle.models import (
    AgentRunRequest,
    RunPhase,
    RunRecord,
    RunResult,
    RunStopReason,
)
from ..lifecycle.store import AdmitChildRun, LifecycleStore
from ..message import TextBlock
from ..providers import CompletionProvider
from ..runtime import _assembly as assembly
from ..tools import ToolErrorInfo, ToolResult
from ..tools import subagent as sub
from ._command_lifecycle import wait_for_cleanup

if TYPE_CHECKING:
    from ..observability.service import Observability
    from ..prompts import PromptSource
    from ._command_lifecycle import CommandLifecycle
    from .runner import AgentRunner, Clock
    from .streaming import LivePublisher

logger = logging.getLogger(__name__)

class ChildProviderFactory(Protocol):
    """按选中 child 的普通配置构造独立 provider。"""
    def __call__(self, config: AgentConfig, *, config_path: Path) -> CompletionProvider:
        """接收已加载的 child 配置，构造独立 provider。"""
        ...

@dataclass(kw_only=True)
class HarnessSubagentController:
    """通过共享存储为每次委派驱动唯一的子运行。"""
    routes: sub.SubagentRouteTable
    store: LifecycleStore
    parent_boundary: assembly.RuntimeAssemblyBoundary
    prompt_source: PromptSource
    child_provider_factory: ChildProviderFactory | None
    clock: Clock
    command_lifecycle: CommandLifecycle = field(init=False)
    observability: Observability = field(init=False)
    live_publisher: LivePublisher | None = None
    _live_children: dict[str, tuple[AgentRunner, asyncio.Task[RunResult]]] = field(
        init=False, default_factory=dict,
    )

    def _parent_observation(
        self, parent_run_id: str, parent_tool_call_id: str
    ) -> AbstractContextManager[None]:
        """仅启用时构造已知父级关联，child 会重新绑定自身业务身份。"""
        if not self.observability.enabled:
            return nullcontext()
        return self.observability.bind(
            {"iris.parent.run_id": parent_run_id, "iris.parent.tool_call_id": parent_tool_call_id}
        )

    async def execute(self, invocation: sub.SubagentInvocation) -> sub.SubagentExecutionOutcome:
        """Fresh admission 或按 exact link 继续，返回 child WAITING/TERMINAL。"""
        parent_call = invocation.parent_call
        call_id = parent_call.parent_tool_call_id
        parent = self._load_run(parent_call.parent_run_id)
        parent_activation_id = cast(str, parent.current_activation_id)
        link = self.store.load_subagent_link(parent_call.parent_run_id, call_id)
        route = invocation.call.route
        if link is not None:
            route = self.routes.routes[link.agent_selector]
            return await self._continue_linked(route, parent, link.child_run_id, call_id)
        try:
            runner = self._assemble_child(route)
        except err.IrisConfigError as exc:
            code = (
                "SUBAGENT_WORKSPACE_DISJOINT"
                if "parent_workspace" in exc.context
                else "SUBAGENT_CONFIG_ERROR"
            )
            return _error_result(route.selector, code, "Selected child configuration is invalid")
        async with self._owned_child_runner(route, runner):
            try:
                await runner.aprepare()
            except (err.IrisConfigError, err.IrisMCPError, err.IrisCommandError):
                return _error_result(
                    route.selector, "SUBAGENT_PREPARE_ERROR",
                    "Selected child resource preparation failed",
                )
            request = AgentRunRequest.model_construct(
                input=invocation.call.prompt, session_id=f"session_{uuid.uuid4().hex}",
                run_id=f"run_{uuid.uuid4().hex}", metadata={},
            )
            child_create, _ = runner._build_start_facts(request, options=None)
            # 准备新增了 await，admission 使用最新 parent revision 与取消事实。
            parent = self._load_run(parent_call.parent_run_id)
            tool = self.store.load_tool_call(parent.run_id, call_id)
            if tool is None:
                raise err.IrisRunNotFoundError("parent tool call 不存在", tool_call_id=call_id)
            runner._hook_lifecycle.check_admission(child_create.request.session_id)
            link = self.store.admit_child_run(
                AdmitChildRun(
                    parent_run_id=parent.run_id, expected_parent_run_revision=parent.revision,
                    parent_activation_id=parent_activation_id,
                    parent_tool_call_id=tool.tool_call_id,
                    expected_parent_tool_version=tool.version, child_create=child_create,
                    agent_selector=route.selector,
                )
            )
            if link.child_run_id == child_create.request.run_id:
                start = partial(runner._run_admitted_start, run_id=link.child_run_id,
                                activation_id=child_create.start_activation_id)
                return await self._run_child(
                    route, parent, self._load_run(link.child_run_id), call_id, runner, start,
                )
        # admission 命中已有 child 时，先释放本次未使用的资源，再重建 continuation。
        return await self._continue_linked(route, parent, link.child_run_id, call_id)

    @asynccontextmanager
    async def _owned_child_runner(
        self, route: sub.SubagentRoute, runner: AgentRunner | None = None,
    ) -> AsyncIterator[AgentRunner]:
        """覆盖同步装配后的整个操作，保持原结果并完成不可中断的资源关闭。"""
        if runner is None:
            runner = self._assemble_child(route)
        try:
            yield runner
        finally:
            body_failed = sys.exception() is not None
            interrupted = None
            cleanup = asyncio.create_task(runner.aclose())
            if runner._recovery is not None:
                runner._recovery.track_task(cleanup)
            try:
                interrupted = await wait_for_cleanup(cleanup)
            except Exception:
                logger.exception(
                    "child 资源关闭失败",
                    extra={"child_agent": runner.runtime.environment.agent_config.name},
                )
            if interrupted and not body_failed:
                raise asyncio.CancelledError

    def _assemble_child(self, route: sub.SubagentRoute) -> AgentRunner:
        """只加载 selected ordinary config，直接消费 CHILD boundary 与独立 provider。"""
        from ._context_access import ContextAccess
        from .runner import AgentRunner

        config = load_agent_config(route.config_path)
        boundary = assembly.resolve_runtime_boundary(
            config, config_path=route.config_path, parent_boundary=self.parent_boundary
        )
        factory = self.child_provider_factory
        provider = factory(config, config_path=route.config_path) if factory else None
        runtime = assembly.assemble_runtime(
            config, config_path=route.config_path, provider=provider,
            prompt_source=self.prompt_source,
            observability=self.observability, execution_scope=assembly.RuntimeExecutionScope.CHILD,
            boundary=boundary, context_access=ContextAccess(self.store),
        )
        runner = AgentRunner(
            runtime=runtime, store=self.store, clock=self.clock, live_publisher=self.live_publisher
        )
        runner._command_lifecycle = self.command_lifecycle
        runner._hook_lifecycle = runner._command_lifecycle.root._hook_lifecycle
        runner._recovery = runner._command_lifecycle.root._recovery
        runner._command_target = partial(self.open_command_target, route)
        return runner

    def _bind_child_live(self, runner: AgentRunner, run_id: str) -> None:
        """执行前读取一次持久关系，此后每个 token 直接使用固定 lineage。"""
        if self.live_publisher is None:
            return
        from .streaming import SubagentLinked, _LineagePublisher

        lineage = runner.get_run_lineage(run_id)
        assert lineage is not None
        publisher = _LineagePublisher(self.live_publisher, lineage)
        runner._live_publisher = publisher
        try:
            publisher.publish(SubagentLinked(lineage))
        except Exception:
            logger.warning("live publisher 处理子任务关系失败", exc_info=True)

    @asynccontextmanager
    async def open_command_target(
        self, route: sub.SubagentRoute, run_id: str
    ) -> AsyncIterator[AgentRunner]:
        """按 exact run 借用活动 child，或重建仅供期限/清理结算的临时 runner。"""
        live = self._live_children.get(run_id)
        if live is not None:
            yield live[0]
            return
        async with self._owned_child_runner(route) as runner:
            self._bind_child_live(runner, run_id)
            yield runner

    def _handoff_settlement_receipt(
        self, parent_run_id: str,
        parent_tool_call_id: str, child_run_id: str
    ) -> None:
        """消费当前 child 终态的一次停止事实，交给当前父调用而不写入历史。"""
        receipt = self.command_lifecycle.take_settlement_receipt(child_run_id)
        if receipt is not None:
            slot = self.parent_boundary.command_stop_slots.setdefault(
                (parent_run_id, parent_tool_call_id), CommandStopSlot()
            )
            slot.receipt = receipt

    async def resume_proxy(
        self, *, parent_run: RunRecord, proxy: hitl.HumanInteraction,
    ) -> sub.SubagentExecutionOutcome:
        """从已保存 response 和 durable selector 继续原 child，不重新 admission。"""
        origin = cast(hitl.SubagentProxyOrigin, proxy.request.subagent_origin)
        link = self.store.load_subagent_link(parent_run.run_id, proxy.tool_call_id)
        if link is None or link.child_run_id != origin.child_run_id:
            raise err.IrisRunConflictError("proxy 与 exact child link 不匹配")
        route = self.routes.routes.get(origin.agent_selector)
        if route is None:
            raise err.IrisRunRecoveryError(
                "proxy selector 不在当前 catalog", selector=origin.agent_selector
            )
        return await self._continue_linked(
            route, parent_run, link.child_run_id, proxy.tool_call_id, proxy,
        )

    async def _continue_linked(
        self, route: sub.SubagentRoute, parent: RunRecord, child_run_id: str,
        parent_tool_call_id: str,
        proxy: hitl.HumanInteraction | None = None,
    ) -> sub.SubagentExecutionOutcome:
        child = self._load_run(child_run_id)
        if proxy and child.phase is RunPhase.WAITING:
            original = proxy.request.subagent_origin.child_interaction_id
            if child.pending_interaction_id == original:
                async with self._owned_child_runner(route) as runner:
                    resume = partial(runner.resume, child_run_id, interaction_id=original,
                                     response=proxy.response)
                    return await self._run_child(
                        route, parent, child, parent_tool_call_id, runner, resume,
                    )
            previous = self.store.load_interaction(original)
            if (previous is None or previous.status is not hitl.InteractionStatus.CLOSED
                    or previous.response != proxy.response):
                raise err.IrisRunConflictError("child 当前 interaction 无法由 proxy response 解释")
        if child.phase is RunPhase.ACTIVE:
            async with self._owned_child_runner(route) as runner:
                recover = partial(runner.recover, child_run_id,
                                  expected_activation_id=child.current_activation_id)
                return await self._run_child(
                    route, parent, child, parent_tool_call_id, runner, recover,
                )
        result = self.store.load_result(child_run_id)
        if result is None:
            raise err.IrisRunStateError("linked child 缺少 durable result", run_id=child_run_id)
        if child.phase is RunPhase.TERMINAL:
            self._handoff_settlement_receipt(parent.run_id, parent_tool_call_id, child_run_id)
        projected = self._project_outcome(route.selector, parent, child, result)
        if (
            isinstance(projected, sub.ChildWaiting)
            and projected.proxy_expires_at is not None
            and self.clock.now() >= projected.proxy_expires_at
        ):
            return await self._expire_child(
                parent_run_id=parent.run_id, parent_tool_call_id=parent_tool_call_id,
                child_run_id=child.run_id, selector=route.selector, owner=projected.expiry_owner,
            )
        return projected

    async def _run_child(
        self, route: sub.SubagentRoute, parent: RunRecord, child: RunRecord,
        parent_tool_call_id: str,
        runner: AgentRunner, operation: Callable[[], Coroutine[Any, Any, RunResult]],
    ) -> sub.SubagentExecutionOutcome:
        """本次调用持有 child task；absolute timer 与取消都先完成 child settlement。"""
        self._bind_child_live(runner, child.run_id)
        deadline = _outer_deadline(parent, child)
        # WAITING continuation 没有 parent activation timer，仍需在 child await 期间响应 deadline。
        parent_deadline = parent.options.limits.deadline_at
        if parent.phase is RunPhase.WAITING and parent_deadline is not None:
            deadline = parent_deadline if deadline is None else min(deadline, parent_deadline)
        remaining = None if deadline is None else (deadline - self.clock.now()).total_seconds()

        cancel = partial(self.cancel_linked, parent_run_id=parent.run_id,
                         parent_tool_call_id=parent_tool_call_id)
        async def timeout() -> ToolResult:
            await cancel(reason="subagent timeout")
            return _error_result(
                route.selector, "SUBAGENT_TIMEOUT", "Child agent timed out", child.run_id,
            )

        if remaining is not None and remaining <= 0:
            return await timeout()
        with self._parent_observation(parent.run_id, parent_tool_call_id):
            task = asyncio.create_task(operation())
        self._live_children[child.run_id] = (runner, task)
        try:
            try:
                result = await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
            except TimeoutError:
                return await timeout()
            except asyncio.CancelledError:
                cleanup = asyncio.create_task(cancel(reason="parent execution interrupted"))
                await wait_for_cleanup(cleanup)
                raise
            if result.run.phase is RunPhase.TERMINAL:
                self._handoff_settlement_receipt(parent.run_id, parent_tool_call_id, child.run_id)
            return self._project_outcome(
                route.selector, parent, self._load_run(child.run_id), result
            )
        finally:
            self._live_children.pop(child.run_id, None)

    async def cancel_linked(
        self, *, parent_run_id: str,
        parent_tool_call_id: str, reason: str
    ) -> None:
        """Exact child 先收到普通取消；本地等待原 task，非本地 ACTIVE 使用原 fence 恢复。"""
        with self._parent_observation(parent_run_id, parent_tool_call_id):
            link = self.store.load_subagent_link(parent_run_id, parent_tool_call_id)
            if link is None:
                return
            child = self._load_run(link.child_run_id)
            live = self._live_children.get(child.run_id)
            if live is not None:
                runner, task = live
                await runner.cancel(child.run_id, reason=reason)
                await asyncio.gather(task, return_exceptions=True)
            elif child.phase is not RunPhase.TERMINAL:
                route = self.routes.routes[link.agent_selector]
                async with self._owned_child_runner(route) as runner:
                    self._bind_child_live(runner, child.run_id)
                    cancelled = runner.request_cancel(child.run_id, reason=reason)
                    if cancelled.phase is RunPhase.ACTIVE:
                        await runner.recover(
                            child.run_id, expected_activation_id=cancelled.current_activation_id
                        )
                    elif cancelled.phase is RunPhase.WAITING:
                        await runner.cancel(child.run_id, reason=reason)
            self._handoff_settlement_receipt(parent_run_id, parent_tool_call_id, child.run_id)

    async def expire_proxy(
        self, *, parent_run: RunRecord, proxy: hitl.HumanInteraction,
    ) -> ToolResult:
        """消费 durable child-owned expiry；不伪造回答或改写 canonical owner。"""
        origin = cast(hitl.SubagentProxyOrigin, proxy.request.subagent_origin)
        return await self._expire_child(
            parent_run_id=parent_run.run_id, parent_tool_call_id=proxy.tool_call_id,
            child_run_id=origin.child_run_id, selector=origin.agent_selector,
            owner=origin.expiry_owner,
        )

    async def _expire_child(
        self, *, parent_run_id: str,
        parent_tool_call_id: str, child_run_id: str, selector: str,
        owner: SubagentExpiryOwner | None,
    ) -> ToolResult:
        """ACTIVE recovery 与 durable proxy 共用 child 到期执行。"""
        with self._parent_observation(parent_run_id, parent_tool_call_id):
            if owner in {
                SubagentExpiryOwner.OUTER_TOOL_TIMEOUT,
                SubagentExpiryOwner.PARENT_RUN_DEADLINE,
                SubagentExpiryOwner.PARENT_INTERACTION_TIMEOUT,
            }:
                await self.cancel_linked(
                    parent_run_id=parent_run_id, parent_tool_call_id=parent_tool_call_id,
                    reason="subagent timeout",
                )
            else:
                child = self._load_run(child_run_id)
                if child.phase is not RunPhase.TERMINAL:
                    async with self._owned_child_runner(self.routes.routes[selector]) as runner:
                        self._bind_child_live(runner, child.run_id)
                        await runner.recover(
                            child.run_id, expected_activation_id=child.current_activation_id
                        )
                self._handoff_settlement_receipt(parent_run_id, parent_tool_call_id, child_run_id)
            return _error_result(
                selector, "SUBAGENT_TIMEOUT", "Child agent timed out", child_run_id
            )

    def _load_run(self, run_id: str) -> RunRecord:
        """读取必须存在的 durable run；缺失不创建替代。"""
        run = self.store.load_run(run_id)
        if run is None:
            raise err.IrisRunNotFoundError("Sub Agent run 不存在", run_id=run_id)
        return run

    def _project_outcome(
        self, selector: str, parent: RunRecord, child: RunRecord, result: RunResult,
    ) -> sub.SubagentExecutionOutcome:
        """仅投影等待所需事实或最终 assistant 文本，usage 留在 child。"""
        if child.phase is RunPhase.WAITING:
            interaction = result.pending_interaction
            seconds = parent.options.limits.interaction_timeout_seconds
            expiry = None if seconds is None else self.clock.now() + timedelta(seconds=seconds)
            candidates = (
                (parent.options.limits.deadline_at, SubagentExpiryOwner.PARENT_RUN_DEADLINE),
                (expiry, SubagentExpiryOwner.PARENT_INTERACTION_TIMEOUT),
                (interaction.expires_at, SubagentExpiryOwner.CHILD_INTERACTION_EXPIRY),
                (child.options.limits.deadline_at, SubagentExpiryOwner.CHILD_EFFECTIVE_DEADLINE),
                (_outer_deadline(parent, child), SubagentExpiryOwner.OUTER_TOOL_TIMEOUT),
            )
            present = [(time, owner) for time, owner in candidates if time is not None]
            expires_at, owner = min(present, key=lambda item: item[0], default=(None, None))
            return sub.ChildWaiting(child.run_id, interaction, expires_at, owner)
        if result.run.stop_reason is RunStopReason.COMPLETED:
            if result.assistant_message is not None:  # 仅向父运行交付最终文本
                return ToolResult(
                    tool_use_id="", tool_name="subagent",
                    content=[TextBlock(text=result.assistant_message.text)],
                    metadata={"agent_selector": selector, "child_run_id": child.run_id},
                )
            return _error_result(
                selector, "SUBAGENT_FAILED", "Child agent completed without an assistant message",
                child.run_id,
            )
        code, message = {
            RunStopReason.FAILED: ("SUBAGENT_FAILED", "Child agent failed"),
            RunStopReason.BUDGET_EXHAUSTED: (
                "SUBAGENT_BUDGET_EXHAUSTED", "Child agent exhausted its model-step budget",
            ),
            RunStopReason.DEADLINE_EXCEEDED: ("SUBAGENT_TIMEOUT", "Child agent timed out"),
            RunStopReason.INTERACTION_EXPIRED: ("SUBAGENT_TIMEOUT", "Child agent timed out"),
            RunStopReason.CANCELLED: ("SUBAGENT_CANCELLED", "Child agent was cancelled"),
            RunStopReason.OUTCOME_UNKNOWN: (
                "SUBAGENT_OUTCOME_UNKNOWN", "Child agent outcome is unknown",
            ),
        }[cast(RunStopReason, result.run.stop_reason)]
        return _error_result(selector, code, message, child.run_id)

def _error_result(
    selector: str, code: str, message: str, child_run_id: str | None = None
) -> ToolResult:
    """构造最小、不可自动重试的模型可见 child 失败。"""
    metadata = {"agent_selector": selector}
    if child_run_id is not None:
        metadata["child_run_id"] = child_run_id
    return ToolResult(
        tool_use_id="", tool_name="subagent", is_error=True,
        error=ToolErrorInfo(code=code, message=message, retryable=False), metadata=metadata,
    )

def _outer_deadline(parent: RunRecord, child: RunRecord) -> datetime | None:
    """Outer budget 只以 durable child admission 时间为 anchor。"""
    timeout = parent.options.runtime.tool_timeout_seconds
    return None if timeout is None else child.created_at + timedelta(seconds=timeout)
