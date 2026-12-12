"""稳定工具正文重放、完整请求选材与批量裁剪规划。"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import cast

from ..agents import ContextPolicyConfig
from ..context import ContextSnapshot
from ..context.source import render_context_snapshot
from ..lifecycle import SessionContextSnapshot, SessionToolResultProjection
from ..message import DataBlock, ImageBlock, LLMRequest, Msg, TextBlock, ToolResultBlock
from .compaction import MeasuredRequest, _history_group_ends, measure_request


@dataclass(frozen=True, slots=True)
class ContextProjectionResult:
    """本步最终选材与待采用正文增量；候选本身不写入 session。"""
    measured: MeasuredRequest
    snapshot: ContextSnapshot | None
    additions: tuple[SessionToolResultProjection, ...] = ()

@dataclass(frozen=True, slots=True)
class _Observation:
    """当前请求中的一个完整观察结果及其原文位置。"""
    position: tuple[int, int]
    ref: str
    block: ToolResultBlock
    key: tuple[str, str, str] | None

def replay_context_request(
    measured: MeasuredRequest, *, source_indices: Mapping[int, int],
    projections: tuple[SessionToolResultProjection, ...],
    estimate_input_tokens: Callable[[LLMRequest], int],
) -> MeasuredRequest:
    """在当前有效历史中重放已采用文字，摘要候选也只调用这一纯投影。"""
    if not projections:
        return measured
    positions = {source_indices[id(m)]: i for i, m in enumerate(measured.request.messages)
                 if id(m) in source_indices}
    replacements = {(positions[p.message_index], p.block_index): p.text
                    for p in projections if p.message_index in positions}
    if not replacements:
        return measured
    return measure_request(_replace_contents(measured.request, replacements), estimate_input_tokens)

def project_context_request(
    measured: MeasuredRequest, *, source_indices: Mapping[int, int], config: ContextPolicyConfig,
    trigger_tokens: int, target_tokens: int, estimate_input_tokens: Callable[[LLMRequest], int],
    projections: tuple[SessionToolResultProjection, ...] = (),
    snapshot: ContextSnapshot | None = None, select_optional: bool = False,
    optional_tool_names: tuple[str, ...] = (),
) -> ContextProjectionResult:
    """先重放，再按尾部选材、正文批量裁剪、可选工具的顺序解除压力。"""
    # 重放会替换消息对象，绝对位置必须从原请求取得。
    originals = measured.request.messages
    measured = replay_context_request(
        measured, source_indices=source_indices, projections=projections,
        estimate_input_tokens=estimate_input_tokens,
    )
    request, tokens = measured.request, measured.input_tokens
    if tokens < trigger_tokens:
        return ContextProjectionResult(measured, snapshot)

    # 动态快照在尾部，先解除这部分压力，尽量保留已经发送的历史与工具目录。
    if select_optional and snapshot is not None:
        optional = (part for part in reversed(snapshot.contributions) if not part.required)
        for contribution in sorted(optional, key=lambda part: part.priority):
            snapshot = ContextSnapshot(tuple(
                part for part in snapshot.contributions if part.key != contribution.key
            ))
            messages = [*request.messages[:-1], render_context_snapshot(snapshot)]
            request = request.model_copy(update={"messages": messages})
            measured = measure_request(request, estimate_input_tokens)
            tokens = measured.input_tokens
            if tokens < trigger_tokens:
                return ContextProjectionResult(measured, snapshot)

    baseline = measured
    adopted = {(item.message_index, item.block_index) for item in projections}
    positions = {i: source_indices[id(m)] for i, m in enumerate(originals)
                 if id(m) in source_indices}
    groups = []
    if config.enabled and _can_read_context(request):
        groups = _closed_observations(request, positions, adopted)
    recent = config.preserve_recent_tool_groups
    older = [item for group in (groups[:-recent] if recent else groups) for item in group]
    latest = {item.key: item for group in groups for item in group if item.key is not None}
    representatives: set[tuple[int, int]] = set()
    additions: dict[tuple[int, int], SessionToolResultProjection] = {}

    def replace_observation(item: _Observation, text: str) -> bool:
        nonlocal measured, request, tokens
        if len(text) >= len(item.block.text):
            return False
        candidate = _replace_contents(request, {item.position: text})
        size = estimate_input_tokens(candidate)
        if size >= tokens:
            return False
        request, tokens = candidate, size
        measured = MeasuredRequest(request, tokens)
        i, j = item.position
        additions[item.position] = SessionToolResultProjection.model_construct(
            message_index=positions[i], block_index=j, text=text
        )
        return True

    for item in older:
        if tokens <= target_tokens:
            break
        if item.key is None or latest[item.key] is item:
            continue
        text = f"本次工具调用成功；重复正文已折叠。原文：{item.ref}（context_read 可分页读取）。"
        if replace_observation(item, text):
            representatives.add(latest[item.key].position)

    preview_chars = config.old_result_preview_chars
    for item in older:
        if tokens <= target_tokens:
            break
        if item.position in additions or item.position in representatives:
            continue
        content = item.block.text
        if len(content) <= preview_chars:
            continue
        head = preview_chars * 3 // 4
        tail = preview_chars - head
        text = (
            "[本次工具调用成功；历史正文已移出当前窗口]\n"
            f"工具：{item.block.name}\n原文：{item.ref}（context_read 可分页读取）"
        )
        if preview_chars:
            text += f"\n预览：{content[:head]}{content[-tail:] if tail else ''}"
        replace_observation(item, text)

    # 工具定义可能位于请求前缀，正文仍不能解除压力时才撤下可选定义。
    if select_optional and tokens >= trigger_tokens:
        for name in reversed(optional_tool_names):
            tools = [tool for tool in request.tools if tool.name != name]
            request = request.model_copy(update={"tools": tools})
            measured = measure_request(request, estimate_input_tokens)
            tokens = measured.input_tokens
            if tokens < trigger_tokens:
                break

    if additions and tokens >= trigger_tokens:
        # 摘要接收原始材料；未采用的新正文不能残留在最终请求或污染摘要候选。
        if request.tools != baseline.request.tools:
            restored = baseline.request.model_copy(update={"tools": request.tools})
            baseline = measure_request(restored, estimate_input_tokens)
        return ContextProjectionResult(baseline, snapshot)
    return ContextProjectionResult(
        measured, snapshot,
        tuple(sorted(additions.values(), key=lambda item: (item.message_index, item.block_index))),
    )

def _can_read_context(request: LLMRequest) -> bool:
    choice = request.tool_choice
    if choice == "none" or (isinstance(choice, dict) and choice["name"] != "context_read"):
        return False
    return any(tool.name == "context_read" for tool in request.tools)

def _closed_observations(
    request: LLMRequest, positions: Mapping[int, int], adopted: set[tuple[int, int]]
) -> list[list[_Observation]]:
    groups: list[list[_Observation]] = []
    start = 0
    for end in _history_group_ends(request.messages):
        calls = {c.id: c for m in request.messages[start:end] for c in m.tool_calls}
        indices = range(start, end)
        start = end
        if not calls:
            continue
        group: list[_Observation] = []
        for i in indices:
            for j, block in enumerate(request.messages[i].blocks):
                if not isinstance(block, ToolResultBlock) or block.is_error:
                    continue
                meta = block.metadata.get("extra", {})
                if (positions[i], j) in adopted or meta.get("context_retention") != "observation":
                    continue
                key = None
                images = any(isinstance(part, ImageBlock) for part in block.content)
                if "artifact" not in block.metadata and not images:
                    args = json.dumps(calls[block.tool_use_id].input, sort_keys=True)
                    key = meta["context_tool_name"], args, block.text
                group.append(_Observation((i, j), f"result:{positions[i]}:{j}", block, key))
        groups.append(group)
    return groups

def _replace_contents(
    request: LLMRequest, replacements: Mapping[tuple[int, int], str]
) -> LLMRequest:
    messages = list(request.messages)
    for (message_index, block_index), content in replacements.items():
        message = messages[message_index]
        blocks = message.blocks
        result = cast(ToolResultBlock, blocks[block_index])
        parts: list[DataBlock] = []
        text_replaced = False
        for part in result.content:
            if isinstance(part, ImageBlock):
                parts.append(part)
            elif not text_replaced:
                parts.append(TextBlock(text=content))
                text_replaced = True
        blocks[block_index] = result.model_copy(update={"content": parts})
        messages[message_index] = message.model_copy(update={"content": blocks})
    return request.model_copy(update={"messages": messages})

def with_context_refs(snapshot: SessionContextSnapshot) -> SessionContextSnapshot:
    """按绝对位置只投影有效后缀与保护前缀，不遍历已覆盖的其它原文。"""
    start = snapshot.compaction.covered_message_count if snapshot.compaction else 0
    tail = tuple(_with_message_refs(m, i) for i, m in enumerate(snapshot.raw_tail, start))
    prefix = tuple((i, _with_message_refs(m, i)) for i, m in snapshot.protected_prefix_messages)
    return replace(snapshot, raw_tail=tail, protected_prefix_messages=prefix)

def _with_message_refs(message: Msg, index: int) -> Msg:
    blocks = message.blocks
    changed = False
    for j, block in enumerate(blocks):
        if isinstance(block, ToolResultBlock) and "artifact" in block.metadata:
            ref = f"result:{index}:{j}"
            note = TextBlock(text=f"[历史原文：{ref}；使用 context_read 分页读取 text 或 raw。]")
            blocks[j] = block.model_copy(update={"content": [*block.content, note]})
            changed = True
    return message.model_copy(update={"content": blocks}) if changed else message
