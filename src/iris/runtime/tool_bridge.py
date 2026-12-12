"""Runtime 工具桥接。"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NotRequired, TypedDict, Unpack

from .. import tools
from ..command.models import CommandStopSlot
from ..message import Msg, ToolUseBlock
from ..tools._execution_control import ToolExecutionControlSlot
from ..tools.subagent import SubagentExecutionOutcome, SubagentParentCall, SubagentTool


class ToolScope(TypedDict):
    """一次激活共享的工具参数，调用状态在执行时单独绑定。"""
    session_id: str
    run_id: str
    agent_id: str
    workspace_root: Path
    permission_mode: str
    metadata: NotRequired[Mapping[str, Any] | None]
    cancellation: NotRequired[tools.CancellationSignal | None]

class ToolBridge:
    """执行一次 assistant tool call bridge。"""

    def __init__(self, *, tool_view: tools.ToolRegistryView,
                 tool_executor: tools.ToolExecutor) -> None:
        self.tool_view = tool_view
        self.tool_executor = tool_executor
        self.lifecycle_source_id: str | None = None
        self._read_states: dict[str, tools.ReadFileState] = {}
        self.command_stop_slots: dict[tuple[str, str], CommandStopSlot] = {}

    def preflight_once(
        self, *, assistant_message: Msg, visible_tool_names: tuple[str, ...],
        continuations: frozenset[str] | set[str] = frozenset(), **scope: Unpack[ToolScope],
    ) -> tools.ToolBatchPlan:
        """无副作用预检当前 assistant 消息中的所有活动工具调用。"""
        active_names = self.callable_names(visible_tool_names)
        context = self._execution_context(**scope)
        active_calls = [call for call in assistant_message.tool_calls
                        if call.name in active_names and call.id not in continuations]
        prepared = iter(self.tool_executor.prepare_many(active_calls, context).calls)
        calls: list[tools.PreparedToolCall] = []
        for call in assistant_message.tool_calls:
            if call.name not in active_names:
                calls.append(tools.PreparedToolCall(
                    tool_use=call, preflight_result=_not_allowed_result(call)
                ))
            elif call.id in continuations:
                calls.append(self.tool_executor.prepare_subagent_continuation(call, context))
            else:
                calls.append(next(prepared))
        return tools.ToolBatchPlan(calls=tuple(calls))

    def callable_names(self, visible_tool_names: tuple[str, ...], *,
                       subagents_only: bool = False) -> set[str]:
        """将冻结 canonical 集合与当前 base 目录求交后展开 aliases。"""
        selected = set(visible_tool_names)
        return {
            name for tool in self.tool_view.available_tools
            if tool.name in selected and (not subagents_only or isinstance(tool, SubagentTool))
            for name in (tool.name, *tool.definition.aliases)
        }

    def read_state(self, session_id: str) -> tools.ReadFileState | None:
        """返回 session 当前保存的文件读取状态。"""
        return self._read_states.get(session_id)

    def restore_read_state(self, session_id: str, state: dict[str, Any] | None) -> None:
        """从 checkpoint 恢复 session 的文件读取状态。"""
        if state is None:
            self._read_states.pop(session_id, None)
            return
        self._read_states[session_id] = tools.ReadFileState.model_validate(state)

    def _initialize_parallel_read_state(
        self, session_id: str, prepared_calls: Sequence[tools.PreparedToolCall],
    ) -> None:
        files = (p.tool and p.tool.definition.group == "file" for p in prepared_calls)
        if session_id not in self._read_states and any(files):
            self._read_states[session_id] = tools.ReadFileState()

    async def execute_prepared(
        self, prepared: tools.PreparedToolCall, *, effect_guard: tools.ToolEffectGuard,
        approved_tool_call_id: str | None = None, tool_timeout_seconds: float | None = None,
        execution_control: ToolExecutionControlSlot | None = None, **scope: Unpack[ToolScope],
    ) -> tools.ToolResult:
        """用 shared signal 与 required effect guard 执行一条预检调用。"""
        context = self._execution_context(
            **scope, tool_call_id=prepared.tool_use.id, tool_timeout_seconds=tool_timeout_seconds,
            execution_control=execution_control,
        )
        result = await self.tool_executor.execute_prepared(
            prepared, context, approved_tool_call_id=approved_tool_call_id,
            effect_guard=effect_guard,
        )
        if context.read_state is not None:
            self._read_states[scope["session_id"]] = context.read_state
        return result

    def prepare_subagent_continuation(
        self, tool_use: ToolUseBlock, **scope: Unpack[ToolScope],
    ) -> tools.PreparedToolCall:
        """委托 raw-only continuation prepare；link 选择由 lifecycle caller 决定。"""
        context = self._execution_context(**scope)
        return self.tool_executor.prepare_subagent_continuation(tool_use, context)

    async def execute_subagent_prepared(
        self, prepared: tools.PreparedToolCall, *, approved_tool_call_id: str | None = None,
        linked_continuation: bool = False, **scope: Unpack[ToolScope],
    ) -> SubagentExecutionOutcome:
        """只在此构造 parent identity，然后驱动专用 child 执行入口。"""
        context = self._execution_context(**scope, tool_call_id=prepared.tool_use.id)
        return await self.tool_executor.execute_subagent_prepared(
            prepared, context,
            parent_call=SubagentParentCall(scope["run_id"], prepared.tool_use.id),
            approved_tool_call_id=approved_tool_call_id, linked_continuation=linked_continuation,
        )

    async def _normalize_subagent_result(
        self, tool_use: ToolUseBlock, result: tools.ToolResult, **scope: Unpack[ToolScope],
    ) -> tools.ToolResult:
        context = self._execution_context(**scope, tool_call_id=tool_use.id)
        return await self.tool_executor._finalize_result(
            tool_use=tool_use, tool=self.tool_view.get(tool_use.name), result=result,
            context=context,
        )

    def _execution_context(
        self, *, session_id: str, run_id: str, agent_id: str, workspace_root: Path,
        permission_mode: str, metadata: Mapping[str, Any] | None = None,
        cancellation: tools.CancellationSignal | None = None, tool_call_id: str | None = None,
        tool_timeout_seconds: float | None = None,
        execution_control: ToolExecutionControlSlot | None = None,
    ) -> tools.ToolExecutionContext:
        stop_slot = CommandStopSlot()
        if tool_call_id is not None:
            stop_slot = self.command_stop_slots.setdefault((run_id, tool_call_id), stop_slot)
        tool_metadata = {**dict(metadata or {}), "run_id": run_id}
        if self.lifecycle_source_id is not None:
            tool_metadata["lifecycle_source_id"] = self.lifecycle_source_id
        return tools.ToolExecutionContext(
            workspace_root=workspace_root, session_id=session_id, agent_id=agent_id,
            permission_mode=permission_mode, metadata=tool_metadata,
            read_state=self._read_states.get(session_id), cancellation=cancellation,
            tool_timeout_seconds=tool_timeout_seconds, command_stop_slot=stop_slot,
            execution_control=execution_control,
        )

def _not_allowed_result(call: ToolUseBlock) -> tools.ToolResult:
    return tools.ToolResult(
        tool_use_id=call.id, tool_name=call.name, is_error=True,
        error=tools.ToolErrorInfo(code="TOOL_NOT_ALLOWED",
                                  message=f"工具未暴露给当前模型: {call.name}"),
    )
