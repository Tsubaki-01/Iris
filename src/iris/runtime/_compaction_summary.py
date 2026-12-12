"""摘要历史的完整序列化、动态分批与纯文本响应消费。"""

import json
from collections.abc import Callable
from dataclasses import dataclass

from .. import message as blocks
from ..agents.config.compaction import CompactionConfig
from ..exceptions import IrisContextCompactionError
from ..message import LLMRequest, LLMResponse, Msg
from ..prompts import PromptSnapshot
from .compaction import compaction_input_variables, render_prompt


@dataclass(frozen=True, slots=True)
class SummaryRecord:
    """一个有稳定身份的历史内容块；正文允许跨批次按字符分片。"""
    header: str
    text: str

@dataclass(frozen=True, slots=True)
class SummaryBatch:
    """一个满足输入预算的请求及下一段未消费位置。"""
    request: LLMRequest
    next_position: tuple[int, int]

def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

def _text(part: blocks.TextBlock | blocks.ImageBlock, ref: str) -> str:
    if isinstance(part, blocks.TextBlock):
        return part.text
    return f"{blocks.image_reference_text(part)} [原文：{ref}]"

def serialize_history(messages: list[Msg], start_index: int) -> tuple[SummaryRecord, ...]:
    """按消息、内容块顺序输出原文，图片仅在摘要输入中改为引用。"""
    records: list[SummaryRecord] = []
    for i, message in enumerate(messages, start_index):
        identity = (f"message={i} | ref=message:{i} | role={message.role.value} | "
                    f"sender={_json(message.sender)}")
        for j, block in enumerate(message.blocks or [blocks.TextBlock(text="")]):
            header = f"{identity} | block={j}"
            if isinstance(block, blocks.ToolUseBlock):
                header += (f" | kind=tool_call | call_id={_json(block.id)} | "
                           f"name={_json(block.name)} | execution_status=issued")
                text = "arguments: " + _json(block.input)
            elif isinstance(block, blocks.ToolResultBlock):
                ref = f"result:{i}:{j}"
                status = "failed" if block.is_error else "completed"
                header += (f" | ref={ref} | kind=tool_result | call_id={_json(block.tool_use_id)}"
                           f" | name={_json(block.name)} | execution_status={status}"
                           f" | is_error={str(block.is_error).lower()}")
                text = "\n".join(_text(part, ref) for part in block.content)
                if "error" in block.metadata:
                    text += "\nerror: " + _json(block.metadata["error"])
                if "artifact" in block.metadata:
                    artifact = dict(block.metadata["artifact"])
                    artifact.pop("preview", None)
                    text += "\nartifact: " + _json(artifact)
            else:
                header += " | kind=text"
                text = _text(block, f"message:{i}")
            records.append(SummaryRecord(header, text))
    return tuple(records)

def next_summary_batch(
    main_request: LLMRequest, previous_summary: str | None, records: tuple[SummaryRecord, ...],
    position: tuple[int, int], config: CompactionConfig,
    estimate_input_tokens: Callable[[LLMRequest], int], *, system_prompt: str,
    prompt_snapshot: PromptSnapshot,
) -> SummaryBatch:
    """指数探测完整记录前缀，再按需二分细化和切分长正文。"""
    fragments: list[str] = []
    index, offset = position
    remaining = len(records) - index

    def build(parts: list[str]) -> LLMRequest:
        variables = compaction_input_variables(previous_summary, "\n\n".join(parts))
        prompt = render_prompt(prompt_snapshot, "compaction_input", variables)
        return main_request.model_copy(update={
            "messages": [Msg.system(system_prompt), Msg.user(prompt)], "stream": False,
            "tools": [], "tool_choice": None, "response_format": None,
            "max_tokens": config.summary_tokens,
            "provider_options": {**main_request.provider_options, "num_retries": 0},
        })

    def prefix(count: int) -> LLMRequest:
        # 只渲染已经探测到的记录，避免每批先物化全部未消费历史。
        while len(fragments) < count:
            record = records[index + len(fragments)]
            start = offset if not fragments else 0
            fragments.append(_render_fragment(record, start, len(record.text)))
        return build(fragments[:count])

    request: LLMRequest | None = None
    def fit(low: int, high: int, candidate: Callable[[int], LLMRequest]) -> int:
        nonlocal request
        while low < high:
            mid = (low + high + 1) // 2
            attempt = candidate(mid)
            if estimate_input_tokens(attempt) <= config.input_budget_tokens:
                low, request = mid, attempt
            else:
                high = mid - 1
        return low

    selected, upper = 0, 1
    while estimate_input_tokens(candidate := prefix(upper)) <= config.input_budget_tokens:
        selected, request = upper, candidate
        if selected == remaining:
            return SummaryBatch(request, (len(records), 0))
        upper = min(remaining, upper * 2)
    selected = fit(selected, upper - 1, prefix)
    index += selected
    offset = 0 if selected else offset
    record = records[index]
    next_offset = fit(offset, len(record.text) - 1, lambda end: build([
        *fragments[:selected], _render_fragment(record, offset, end)
    ]))
    if request is not None:
        return SummaryBatch(request, (index, next_offset))
    raise IrisContextCompactionError(
        "摘要指令、工作摘要与最小历史片段无法装入输入预算", code="CONTEXT_COMPACTION_UNAVAILABLE",
    )

def consume_summary_response(response: LLMResponse) -> str:
    """在 usage 已保存后，只接收完整、非空且无工具块的文本摘要。"""
    if response.finish_reason != "stop" or any(
        not isinstance(block, blocks.TextBlock) for block in response.content
    ):
        raise IrisContextCompactionError(
            "摘要响应必须完整结束且只包含文本", code="CONTEXT_COMPACTION_FAILED"
        )
    summary = "\n".join(block.text for block in response.content).strip()
    if not summary:
        raise IrisContextCompactionError("摘要响应为空", code="CONTEXT_COMPACTION_FAILED")
    return summary

def _render_fragment(record: SummaryRecord, start: int, end: int) -> str:
    coverage = "complete" if start == 0 and end == len(record.text) else "partial"
    return (
        f"[record {record.header} | "
        f"text_coverage={coverage} [{start},{end})/{len(record.text)}]\n"
        f"{record.text[start:end]}"
    )
