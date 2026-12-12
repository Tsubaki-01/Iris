"""稳定工具正文重放、完整请求选材与批量裁剪规划。"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import cast

from ..agents import ContextPolicyConfig
from ..context import ContextSnapshot
from ..context.source import render_context_snapshot
from ..lifecycle import SessionToolResultProjection
from ..message import DataBlock, ImageBlock, LLMRequest, TextBlock, ToolResultBlock
from ._context_diagnostics import ContextPreparationRecorder
from ._request_measurement import MeasuredRequest, measure_request
from .compaction import _history_group_ends
from .diagnostics import ContextDecision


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
    measured: MeasuredRequest,
    *,
    source_indices: Mapping[int, int],
    projections: tuple[SessionToolResultProjection, ...],
    estimate_input_tokens: Callable[[LLMRequest], int],
) -> MeasuredRequest:
    """在当前有效历史中重放已采用文字，摘要候选也只调用这一纯投影。"""
    if not projections:
        return measured
    positions = {
        source_indices[id(message)]: index
        for index, message in enumerate(measured.request.messages)
        if id(message) in source_indices
    }
    replacements = {
        (positions[item.message_index], item.block_index): item.text
        for item in projections
        if item.message_index in positions
    }
    if not replacements:
        return measured
    return measure_request(_replace_contents(measured.request, replacements), estimate_input_tokens)


def project_context_request(
    measured: MeasuredRequest,
    *,
    source_indices: Mapping[int, int],
    config: ContextPolicyConfig,
    trigger_tokens: int,
    target_tokens: int,
    estimate_input_tokens: Callable[[LLMRequest], int],
    projections: tuple[SessionToolResultProjection, ...] = (),
    snapshot: ContextSnapshot | None = None,
    select_optional: bool = False,
    optional_tool_names: tuple[str, ...] = (),
    diagnostics: ContextPreparationRecorder | None = None,
) -> ContextProjectionResult:
    """先重放，再按尾部选材、正文批量裁剪、可选工具的顺序解除压力。

    Args:
        measured: 已装配完整 context、历史、动态快照与工具定义的请求及计量。
        source_indices: 原历史 message identity 到 session 绝对消息下标的映射。
        config: 已校验的正文保留策略。
        trigger_tokens: 开启新一批处理的高水位。
        target_tokens: 正文裁剪尽力达到的低水位。
        estimate_input_tokens: 当前 provider 的完整请求计量器。
        projections: 当前窗口已经采用的固定文字。
        snapshot: 本步动态材料。
        select_optional: 是否允许选择动态材料与可选工具。
        optional_tool_names: 可撤工具按优先级从高到低排列。
        diagnostics: 复用已有计量记录准备过程。

    Returns:
        最终计量、动态选择和主请求发送前需要提交的正文增量。
    """
    positions = {
        index: source_indices[id(message)]
        for index, message in enumerate(measured.request.messages)
        if id(message) in source_indices
    }
    before_replay = measured.input_tokens
    measured = replay_context_request(
        measured,
        source_indices=source_indices,
        projections=projections,
        estimate_input_tokens=estimate_input_tokens,
    )
    if diagnostics is not None and projections:
        diagnostics.record("projection_replay", before_replay, measured.input_tokens)
    request, tokens = measured.request, measured.input_tokens
    if tokens < trigger_tokens:
        return ContextProjectionResult(measured, snapshot)

    # 动态快照在尾部，先解除这部分压力，尽量保留已经发送的历史与工具目录。
    if select_optional and snapshot is not None:
        optional = sorted(
            (
                (index, item)
                for index, item in enumerate(snapshot.contributions)
                if not item.required
            ),
            key=lambda entry: (entry[1].priority, -entry[0]),
        )
        for _, contribution in optional:
            before = tokens
            snapshot = ContextSnapshot(
                tuple(part for part in snapshot.contributions if part.key != contribution.key)
            )
            request = request.model_copy(
                update={"messages": [*request.messages[:-1], render_context_snapshot(snapshot)]}
            )
            measured = measure_request(request, estimate_input_tokens)
            tokens = measured.input_tokens
            if diagnostics is not None:
                diagnostics.record(
                    "optional_context",
                    before,
                    tokens,
                    decisions=(
                        ContextDecision(
                            "contribution", contribution.key, "removed", "optional_priority"
                        ),
                    ),
                )
            if tokens < trigger_tokens:
                break
    if tokens < trigger_tokens:
        return ContextProjectionResult(measured, snapshot)

    baseline = measured
    adopted = {(item.message_index, item.block_index) for item in projections}
    readable = config.enabled and _can_read_context(request)
    groups = _closed_observations(request, positions, adopted) if readable else []
    recent = config.preserve_recent_tool_groups
    older = [item for group in (groups[:-recent] if recent else groups) for item in group]
    latest = {item.key: item for group in groups for item in group if item.key is not None}
    representatives: set[tuple[int, int]] = set()
    additions: dict[tuple[int, int], SessionToolResultProjection] = {}
    if diagnostics is not None:
        diagnostics.record(
            "prune_candidates",
            tokens,
            tokens,
            outcome="candidate" if older else "skipped",
            decisions=tuple(
                ContextDecision("observation", item.ref, "retained", "recent_group_protected")
                for group in (groups[-recent:] if recent else [])
                for item in group
            ),
        )

    def replace_observation(item: _Observation, text: str, stage: str, reason: str) -> bool:
        nonlocal measured, request, tokens
        candidate = measure_request(
            _replace_contents(request, {item.position: text}), estimate_input_tokens
        )
        smaller = candidate.input_tokens < tokens
        if diagnostics is not None:
            diagnostics.record(
                stage,
                tokens,
                candidate.input_tokens,
                outcome="candidate" if smaller else "rejected",
                decisions=(
                    ContextDecision(
                        "observation",
                        item.ref,
                        "replaced" if smaller else "unchanged",
                        reason if smaller else "candidate_not_smaller",
                    ),
                ),
            )
        if smaller:
            measured = candidate
            request, tokens = measured.request, measured.input_tokens
            additions[item.position] = SessionToolResultProjection.model_construct(
                message_index=positions[item.position[0]],
                block_index=item.position[1],
                text=text,
            )
        return smaller

    for item in older:
        if tokens <= target_tokens:
            break
        if item.key is None:
            continue
        representative = latest[item.key]
        if representative.position == item.position:
            continue
        text = f"本次工具调用成功；重复正文已折叠。原文：{item.ref}（context_read 可分页读取）。"
        if len(text) < len(item.block.text) and replace_observation(
            item, text, "deduplicate", "duplicate_observation"
        ):
            representatives.add(representative.position)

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
        if len(text) < len(content):
            replace_observation(item, text, "preview", "old_observation_preview")

    # 工具定义可能位于请求前缀，正文仍不能解除压力时才撤下可选定义。
    if select_optional and tokens >= trigger_tokens:
        for name in reversed(optional_tool_names):
            before = tokens
            request = request.model_copy(
                update={"tools": [tool for tool in request.tools if tool.name != name]}
            )
            measured = measure_request(request, estimate_input_tokens)
            tokens = measured.input_tokens
            if diagnostics is not None:
                diagnostics.record(
                    "optional_tools",
                    before,
                    tokens,
                    decisions=(ContextDecision("tool", name, "removed", "optional_priority"),),
                )
            if tokens < trigger_tokens:
                break

    if additions and tokens >= trigger_tokens:
        # 摘要接收原始材料；未采用的新正文不能残留在最终请求或污染摘要候选。
        measured = (
            baseline
            if request.tools == baseline.request.tools
            else measure_request(
                baseline.request.model_copy(update={"tools": request.tools}), estimate_input_tokens
            )
        )
        if diagnostics is not None:
            diagnostics.record(
                "prune",
                baseline.input_tokens,
                measured.input_tokens,
                outcome="rejected",
                decisions=(
                    ContextDecision("request", "observations", "unchanged", "pressure_remaining"),
                ),
            )
        return ContextProjectionResult(measured, snapshot)
    return ContextProjectionResult(
        measured,
        snapshot,
        tuple(sorted(additions.values(), key=lambda item: (item.message_index, item.block_index))),
    )


def _can_read_context(request: LLMRequest) -> bool:
    choice = request.tool_choice
    if choice == "none":
        return False
    if isinstance(choice, dict) and choice["name"] != "context_read":
        return False
    return any(tool.name == "context_read" for tool in request.tools)


def _closed_observations(
    request: LLMRequest, positions: Mapping[int, int], adopted: set[tuple[int, int]]
) -> list[list[_Observation]]:
    groups: list[list[_Observation]] = []
    start = 0
    for end in _history_group_ends(request.messages):
        messages = request.messages[start:end]
        calls = {call.id: call for message in messages for call in message.tool_calls}
        if calls:
            observations: list[_Observation] = []
            for message_index in range(start, end):
                message = request.messages[message_index]
                for block_index, block in enumerate(message.blocks):
                    if not isinstance(block, ToolResultBlock) or block.is_error:
                        continue
                    if (positions[message_index], block_index) in adopted:
                        continue
                    metadata = block.metadata.get("extra", {})
                    if metadata.get("context_retention") != "observation":
                        continue
                    call = calls[block.tool_use_id]
                    key = (
                        None
                        if "artifact" in block.metadata
                        or any(isinstance(part, ImageBlock) for part in block.content)
                        else (
                            metadata["context_tool_name"],
                            json.dumps(
                                call.input,
                                ensure_ascii=False,
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                            block.text,
                        )
                    )
                    observations.append(
                        _Observation(
                            (message_index, block_index),
                            f"result:{positions[message_index]}:{block_index}",
                            block,
                            key,
                        )
                    )
            groups.append(observations)
        start = end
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
