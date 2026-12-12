"""两个 store 共用的工具结果提交分类。

Example:
    claimless = is_preflight_result(result)
"""

# region imports
from collections.abc import Callable
from copy import deepcopy

from ..exceptions import IrisRunConflictError, IrisRunStateError
from ..hitl.models import (
    HumanInteraction,
    InteractionStatus,
    PermissionInteractionResponse,
    QuestionInteractionResponse,
)
from ..lifecycle.models import RunRecord, RunToolCallRecord, ToolCallPhase
from ..lifecycle.store import ClaimToolCall, CommitToolResult
from ..message.message import TextBlock
from ..tools.base import ToolErrorInfo, ToolResult

# endregion


def is_preflight_result(result: ToolResult) -> bool:
    """判断结果是否来自 executor 在 effect claim 前的明确短路。"""
    return (
        result.is_error
        and result.error is not None
        and (
            result.error.code
            in {
                "NOT_FOUND",
                "PERMISSION_ERROR",
                "TOOL_NOT_ALLOWED",
                "VALIDATION_ERROR",
                "CIRCUIT_OPEN",
            }
            or result.tool_name == "subagent"
            and result.error.code
            in {
                "SUBAGENT_CONFIG_ERROR",
                "SUBAGENT_WORKSPACE_DISJOINT",
                "SUBAGENT_PREPARE_ERROR",
            }
        )
    )


def validate_claim(run: RunRecord, tool_call: RunToolCallRecord, command: ClaimToolCall) -> None:
    """先核对调用版本和指纹，再判断阶段和取消状态。"""
    if tool_call.version != command.expected_tool_version:
        raise IrisRunConflictError("tool call version 已变化", tool_call_id=command.tool_call_id)
    if tool_call.fingerprint != command.fingerprint:
        raise IrisRunConflictError(
            "tool call fingerprint 不匹配", tool_call_id=command.tool_call_id
        )
    if tool_call.phase is not ToolCallPhase.PREPARED:
        raise IrisRunStateError("只有 prepared tool call 可以 claim")
    if run.cancellation_requested_at is not None:
        raise IrisRunStateError("已请求取消的 run 不接受新的 tool call claim")


def matches_tool_subject(interaction: HumanInteraction, tool: RunToolCallRecord) -> bool:
    """逐项核对交互工具身份、步骤和实际授权的调用内容。"""
    subject = interaction.request.tool_call
    return (
        interaction.tool_call_id == tool.tool_call_id
        and interaction.step_index == tool.step_index
        and subject.tool_call_id == tool.tool_call_id
        and subject.tool_name == tool.tool_name
        and subject.arguments == tool.arguments
        and subject.fingerprint == tool.fingerprint
    )


def _matches_interaction_result(
    interaction: HumanInteraction | None, tool_call: RunToolCallRecord, result: ToolResult
) -> bool:
    """只有已恢复的交互才能授权完全匹配的结果。"""
    if (
        interaction is None
        or interaction.status is not InteractionStatus.CLOSED
        or interaction.response is None
        or interaction.close_reason != "resumed"
    ):
        return False
    response = interaction.response
    if interaction.run_id != tool_call.run_id or not matches_tool_subject(interaction, tool_call):
        return False
    subject = interaction.request.tool_call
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


def validate_tool_result(
    tool_call: RunToolCallRecord,
    command: CommitToolResult,
    lookup: Callable[[str], HumanInteraction | None],
) -> None:
    """检查结果身份，仅在需要交互授权时读取对应交互。"""
    if tool_call.version != command.expected_tool_version:
        raise IrisRunConflictError("tool call version 已变化", tool_call_id=command.tool_call_id)
    if command.result.tool_use_id != tool_call.tool_call_id:
        raise IrisRunConflictError("tool result identity 不匹配", tool_call_id=command.tool_call_id)
    if command.result.tool_name != tool_call.tool_name:
        raise IrisRunConflictError("tool result name 不匹配", tool_call_id=command.tool_call_id)
    if (
        tool_call.phase is ToolCallPhase.PREPARED
        and not is_preflight_result(command.result)
        and (
            tool_call.interaction_id is None
            or not _matches_interaction_result(
                lookup(tool_call.interaction_id), tool_call, command.result
            )
        )
    ):
        raise IrisRunStateError("可能包含副作用的工具结果必须先 claim")
    if tool_call.phase not in {ToolCallPhase.PREPARED, ToolCallPhase.CLAIMED}:
        raise IrisRunStateError("当前 tool call phase 不能提交 result")


def bind_interaction_tool(
    interaction: HumanInteraction, interaction_tool: RunToolCallRecord | None
) -> RunToolCallRecord:
    """核对完整工具主体并绑定当前交互。"""
    if interaction_tool is None or interaction_tool.phase is not ToolCallPhase.PREPARED:
        raise IrisRunConflictError("interaction 缺少对应 prepared tool call")
    if not matches_tool_subject(interaction, interaction_tool):
        raise IrisRunConflictError("interaction 与 prepared tool call subject 不匹配")
    if interaction_tool.interaction_id not in {None, interaction.interaction_id}:
        raise IrisRunConflictError("prepared tool call 已绑定其他 interaction")
    return interaction_tool.model_copy(update={"interaction_id": interaction.interaction_id})


def validate_prepared_calls(
    run: RunRecord, calls: list[RunToolCallRecord], exists: Callable[[str], bool]
) -> list[RunToolCallRecord]:
    """按输入顺序检查本批和已存调用身份，隔离候选对象。"""
    identities: set[str] = set()
    result: list[RunToolCallRecord] = []
    for tool_call in calls:
        if tool_call.run_id != run.run_id or tool_call.phase is not ToolCallPhase.PREPARED:
            raise IrisRunStateError("prepared tool call 的 run/phase 不一致")
        if tool_call.tool_call_id in identities or exists(tool_call.tool_call_id):
            raise IrisRunConflictError("tool_call_id 已存在", tool_call_id=tool_call.tool_call_id)
        identities.add(tool_call.tool_call_id)
        result.append(deepcopy(tool_call))
    return result
