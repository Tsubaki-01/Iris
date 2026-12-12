"""加载已发布概览，在窗口采用边界选择核心事实与知识范围或仅知识范围。"""

from collections.abc import Callable, Sequence
from typing import Any

from ..exceptions import IrisContextError
from ..lifecycle import MemoryOverviewSource
from ..lifecycle import SessionContextWindow as Window
from ..memory import MemoryService
from ..prompts import PromptSnapshot
from .compaction import MeasuredRequest, render_prompt


async def load_context_windows(
    *, prompt_snapshot: PromptSnapshot, memory_service: MemoryService | None,
    namespaces: Sequence[str], tool_names: Sequence[str],
) -> tuple[Window, Window]:
    """一次读取发布物，构造共享来源的 full 和 navigation 候选。"""
    if memory_service is None or not namespaces:
        empty = Window()
        return empty, empty
    documents = await memory_service.aload_overviews(namespaces)

    sources = tuple(MemoryOverviewSource.model_construct(
        namespace=d.namespace, path=d.path.as_posix(), source_revision=d.source_revision
    ) for d in documents)
    template_context: dict[str, Any] = {
        "documents": documents, "namespaces": namespaces,
        "has_memory_search": "memory_search" in tool_names,
        "has_memory_fetch": "memory_fetch" in tool_names,
    }
    def window(mode: str) -> Window:
        text = render_prompt(prompt_snapshot, "memory_context", {**template_context, "mode": mode})
        return Window.model_construct(memory_overview=text, mode=mode, sources=sources)

    navigation = window("navigation")
    has_overview = any(doc.source_revision is not None for doc in documents)
    return window("full") if has_overview else navigation, navigation

def select_context_window(
    *, candidates: tuple[Window, Window],
    build_request: Callable[[Window], MeasuredRequest], memory_budget_tokens: int,
    input_budget_tokens: int,
) -> tuple[Window, MeasuredRequest]:
    """返回窗口及未裁剪的已计量请求；专用额度只计算 addendum 的增量。"""
    full, navigation = candidates
    base = build_request(Window()).input_tokens
    try:
        request = build_request(full)
    except IrisContextError as exc:
        detail = exc.context
        if full is navigation or detail.get("section") != "system" or "limit" not in detail:
            raise
    else:
        if request.input_tokens <= min(input_budget_tokens, base + memory_budget_tokens):
            return full, request
    if full is not navigation:
        request = build_request(navigation)
    cost = request.input_tokens - base
    if cost > memory_budget_tokens:
        raise IrisContextError(
            "memory 完整知识范围超过窗口预算", section="memory_overview",
            actual=cost, limit=memory_budget_tokens,
        )
    return navigation, request
