"""自动摘要的历史投影与完整消息组切点。"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..agents import CompactionConfig
from ..exceptions import IrisContextError, IrisTemplateError
from ..lifecycle import SessionCompaction, SessionContextSnapshot
from ..lifecycle.history import is_ordinary_user
from ..message import LLMRequest, Msg
from ..prompts import PromptSnapshot, PromptSource


@dataclass(frozen=True, slots=True)
class MeasuredRequest:
    """已完成计量的请求；正文和选项变化时必须构造并计量新候选。"""
    request: LLMRequest
    input_tokens: int

def measure_request(
    request: LLMRequest, estimate_input_tokens: Callable[[LLMRequest], int]
) -> MeasuredRequest:
    """对当前完整请求计量一次，并保留对应请求。"""
    return MeasuredRequest(request, estimate_input_tokens(request))

def project_history(
    snapshot: SessionContextSnapshot, compaction: SessionCompaction | None,
) -> list[Msg]:
    """构造摘要、已覆盖锚点和未覆盖原文组成的模型历史视图。"""
    if compaction is None:
        return list(snapshot.raw_tail)
    return _project_with_summary(snapshot, compaction.covered_message_count, compaction.summary)

def select_compaction_end(
    *, snapshot: SessionContextSnapshot, config: CompactionConfig,
    build_request: Callable[[list[Msg]], MeasuredRequest],
) -> int | None:
    """选择新增摘要前缀的完整组边界，以 K 为近期原文保留目标。"""
    start = snapshot.compaction.covered_message_count if snapshot.compaction else 0
    count = snapshot.header.message_count
    protected = snapshot.protected_indices
    first = next((i for i in range(start, count) if i not in protected), count)
    ends = [start + i for i in _history_group_ends(list(snapshot.raw_tail)) if start + i > first]
    if not ends:
        return None

    def tokens(end: int) -> int:
        return build_request(_project_with_summary(snapshot, end, "")).input_tokens

    base = tokens(count)
    selected = ends[-1]
    limit = config.trigger_tokens - config.summary_tokens
    for end in reversed(ends):
        size = base if end == count else tokens(end)
        if size > limit:
            break
        selected = end
        if size - base >= config.keep_recent_tokens:
            break
    return selected

def _project_with_summary(
    snapshot: SessionContextSnapshot, covered_count: int, summary: str,
) -> list[Msg]:
    start = snapshot.compaction.covered_message_count if snapshot.compaction else 0
    prefix = dict(snapshot.protected_prefix_messages)
    anchors = [
        prefix[index] if index < start else snapshot.raw_tail[index - start]
        for index in snapshot.protected_indices
        if index < covered_count
    ]
    message = Msg.user(f"<summary>\n{summary}\n</summary>", sender="context")
    return [message, *anchors, *snapshot.raw_tail[covered_count - start:]]

def _history_group_ends(messages: list[Msg]) -> list[int]:
    ends: list[int] = []
    pending_calls: set[str] = set()
    for index, message in enumerate(messages):
        pending_calls.update(call.id for call in message.tool_calls)
        pending_calls.difference_update(result.tool_use_id for result in message.tool_results)
        if pending_calls:
            continue
        before = message.metadata.get("context_kind") == "before_current_input"
        if before and index + 1 < len(messages) and is_ordinary_user(messages[index + 1]):
            continue
        ends.append(index + 1)
    return ends

def compaction_input_variables(previous: str | None, history: str) -> dict[str, Any]:
    """摘要模板与示例共用相同的变量。"""
    summary = "(none)" if previous is None else previous
    return {"previous_summary_or_none": summary, "serialized_history": history}

def compaction_prompt_descriptions() -> dict[str, tuple[str, dict[str, Any]]]:
    """说明自然语言摘要与真实模板变量，不创建结构化输出协议。"""
    return {
        "compaction": (
            "working_memory_enabled 表示是否启用会话工作记忆。输出非空自然语言摘要。",
            {"working_memory_enabled": False},
        ),
        "compaction_input": (
            "previous_summary_or_none 是旧摘要或 (none)，serialized_history 是本批已提交历史。"
            "输出仍是自然语言摘要，不改变程序的选材与分批规则。",
            compaction_input_variables(None, "[message:0] user: 示例任务"),
        ),
    }

def snapshot_prompts(source: PromptSource) -> PromptSnapshot:
    """取得操作快照，将读取失败归属 runtime 的 context 边界。"""
    try:
        return source.snapshot()
    except IrisTemplateError as exc:
        raise IrisContextError(exc.message, **exc.context) from exc

def render_prompt(snapshot: PromptSnapshot, prompt_id: str, context: dict[str, Any]) -> str:
    """渲染 runtime 文案并保留模板错误的 context 来源。"""
    try:
        return snapshot.render(prompt_id, context)
    except IrisTemplateError as exc:
        raise IrisContextError(exc.message, **exc.context) from exc
