"""维护提示快照、结构化输出契约与概览请求。"""

from __future__ import annotations

import json
from itertools import groupby
from typing import Any

from pydantic import BaseModel, ValidationError

from ..exceptions import IrisMemoryError, IrisTemplateError
from ..message import LLMRequest, LLMResponse, Msg
from ..prompts import PromptSnapshot, PromptSource
from ..utils.generation_worker import check_generation_cancelled
from ..utils.structured_output import structured_output
from .models import MemoryNamespaceSnapshot, MemoryOverviewConfig, MemoryOverviewContent


def snapshot_memory_prompts(source: PromptSource | None) -> PromptSnapshot:
    """在完整操作入口固定显式来源，不推断工作目录。"""
    if source is None:
        raise IrisMemoryError("memory prompt 来源未配置")
    try:
        return source.snapshot()
    except IrisTemplateError as exc:
        raise IrisMemoryError("memory prompt 来源读取失败", **exc.context) from exc

def render_memory_prompt(snapshot: PromptSnapshot, prompt_id: str, context: dict[str, Any]) -> str:
    """渲染记忆阶段指令，并让已有生成失败记录接收记忆领域错误。"""
    try:
        return snapshot.render(prompt_id, context)
    except IrisTemplateError as exc:
        raise IrisMemoryError("memory 生成模板渲染失败", **exc.context) from exc

def structured_memory_prompt(
    snapshot: PromptSnapshot, prompt_id: str, instructions: str, response_model: type[BaseModel]
) -> str:
    """在可编辑策略后追加由领域拥有的固定说明与真实响应 schema。"""
    strategy = render_memory_prompt(snapshot, prompt_id, {})
    return f"{strategy}\n\n固定输出契约：\n{memory_output_contract(instructions, response_model)}"

def memory_output_contract(instructions: str, response_model: type[BaseModel]) -> str:
    """实际请求和领域说明共用同一份输出协议。"""
    schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
    return f"{instructions}\n只返回符合以下 JSON Schema 的 JSON，不附加文字或代码围栏。\n{schema}"

_OVERVIEW_INSTRUCTIONS = """响应必须且只能包含 core_facts 和 knowledge_scope 两个字符串字段。
core_facts 保存核心事实，允许空字符串但不能省略；
knowledge_scope 覆盖输入实际包含的全部知识主题，不能为空。
两个字段均使用 Markdown 正文，不添加程序节标题。"""

def overview_prompt_description() -> tuple[str, dict[str, Any]]:
    """返回与实际概览请求同源的固定契约及空模板变量。"""
    return memory_output_contract(_OVERVIEW_INSTRUCTIONS, MemoryOverviewContent), {}

def build_overview_request(
    snapshot: MemoryNamespaceSnapshot, model: str, config: MemoryOverviewConfig,
    prompt_snapshot: PromptSnapshot,
) -> LLMRequest:
    """将完整 active 正式知识按分类和类型组织成一次无工具生成请求。"""
    groups = []
    fields = {"id", "text", "updated_at", "created_at", "metadata",
              "source_type", "source_id", "artifacts"}
    for (category, kind), items in groupby(snapshot.items, key=lambda i: (i.category, i.kind)):
        check_generation_cancelled()
        entries = [i.model_dump(mode="json", include=fields) for i in items]
        groups.append(dict(category=category, kind=kind, items=entries))
    data = json.dumps(dict(namespace=snapshot.state.namespace, groups=groups), ensure_ascii=False)
    prompt = structured_memory_prompt(prompt_snapshot, "memory_overview",
                                      _OVERVIEW_INSTRUCTIONS, MemoryOverviewContent)
    return LLMRequest(model=model, messages=[Msg.system(prompt), Msg.user(data)],
                      max_tokens=config.max_tokens,
                      response_format=structured_output(MemoryOverviewContent))

def complete_overview_content(response: LLMResponse) -> MemoryOverviewContent:
    """仅接受正常完成的双字段 JSON，在响应边界完整解析一次。"""
    if response.finish_reason != "stop":
        raise IrisMemoryError(
            "memory 概览没有完整响应，保留最后完整产物", finish_reason=response.finish_reason,
        )
    try:
        return MemoryOverviewContent.model_validate_json(response.to_msg().text)
    except ValidationError as exc:
        raise IrisMemoryError("memory 概览必须返回完整的双字段 JSON，保留最后完整产物") from exc
