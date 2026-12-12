"""延迟工具发现与本地、Decision 共用的搜索工具。"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from typing import TYPE_CHECKING, Annotated, Any, cast

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ..decision import ChoiceAnswer, ChoiceQuestion, DecisionEvaluator, DecisionRequest
from ..exceptions import (
    IrisDecisionError,
    IrisTemplateError,
    IrisToolExecutionError,
    IrisToolValidationError,
)
from ..message import TextBlock
from ..prompts import PromptSnapshot
from .base import BaseTool, ToolCapability, ToolDefinition, ToolExecutionContext, ToolResult

if TYPE_CHECKING:
    from .registry import ToolRegistryView

_BM25_K1 = 1.5
_BM25_B = 0.75
_CJK_SINGLE_WEIGHT = 0.2
_SUBSTRING_MATCH_WEIGHT = 0.03
_QUERY_COVERAGE_WEIGHT = 0.35

def _token_weights(text: str) -> dict[str, float]:
    """英文按词，中文保留整词、双字组合和低权重单字。"""
    weights: dict[str, float] = defaultdict(float)
    for word in re.findall(r"[0-9a-z]+|[\u4e00-\u9fff]+", text.lower()):
        if word.isascii() or len(word) > 1:
            weights[word] += 1.0
        if not word.isascii():
            if len(word) > 2:
                for i in range(len(word) - 1):
                    weights[word[i : i + 2]] += 1.0
            for char in word:
                weights[char] += _CJK_SINGLE_WEIGHT
    return weights

class ToolSearchInput(BaseModel):
    """本地与 Decision 工具发现共用的模型可见输入。"""

    model_config = ConfigDict(extra="forbid")

    queries: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]] = Field(
        min_length=1, description="独立搜索意图，每项至多选择一个工具。"
    )
    include_groups: list[str] | None = Field(default=None, description="可选工具组过滤。")

    def normalized_groups(self) -> set[str] | None:
        """返回去重后的组集合；空集合表示不允许任何组。"""
        return None if self.include_groups is None else set(self.include_groups)

class DeferredToolIndex:
    """为 deferred 工具提供 BM25-like 本地搜索索引。"""

    def __init__(self) -> None:
        """初始化空索引。"""
        self._documents: list[tuple[ToolDefinition, dict[str, float], float, str]] = []

    def build(self, tools: Iterable[BaseTool]) -> None:
        """按字段加权，同时保留用于子串匹配的原文。"""
        self._documents.clear()
        for tool in tools:
            spec = tool.definition
            if not spec.deferred:
                continue
            tags = " ".join(map(str, spec.metadata.get("tags", [])))
            fields = ((spec.name, 3.0), (spec.description, 1.0), (spec.group, 1.5), (tags, 2.0))
            terms: dict[str, float] = defaultdict(float)
            for text, weight in fields:
                for token, count in _token_weights(text).items():
                    terms[token] += weight * count
            if terms:
                text = " ".join(value for value, _ in fields).lower()
                self._documents.append((spec, terms, sum(terms.values()), text))

    def search(
        self, query: str, *, include_groups: set[str] | None = None,
        limit: int = 10, allowed_names: set[str] | None = None,
    ) -> list[ToolDefinition]:
        """用 BM25-like 相关性搜索 deferred 工具。"""
        query = query.strip().lower()
        if not query:
            raise IrisToolValidationError("tool_search query 不能为空")
        terms = _token_weights(query)
        docs = [
            doc for doc in self._documents
            if (include_groups is None or doc[0].group in include_groups)
            and (allowed_names is None or doc[0].name in allowed_names)
        ]
        if not terms or not docs:
            return []

        # IDF 和主要查询词只依赖本次候选集，所有工具共用。
        average = sum(doc[2] for doc in docs) / len(docs)
        idf = {}
        for term in terms:
            count = sum(term in doc[1] for doc in docs)
            idf[term] = math.log(1 + (len(docs) - count + 0.5) / (count + 0.5))
        primary = [term for term, weight in terms.items() if weight >= 1.0]
        scored: list[tuple[float, ToolDefinition]] = []
        for spec, tokens, length, text in docs:
            norm = _BM25_K1 * (1 - _BM25_B + _BM25_B * (length / average))
            score = 0.0
            for term, weight in terms.items():
                if frequency := tokens.get(term):
                    saturation = frequency * (_BM25_K1 + 1) / (frequency + norm)
                    score += idf[term] * saturation * weight
            if query in text:
                score += 0.25
            score += sum(_SUBSTRING_MATCH_WEIGHT * w for t, w in terms.items() if t in text)
            if primary:
                hits = sum(t in tokens or t in text for t in primary)
                score += _QUERY_COVERAGE_WEIGHT * (hits / len(primary))
            if score > 0:
                scored.append((score, spec))
        scored.sort(key=lambda item: (-item[0], item[1].name))
        return [definition for _, definition in scored[:limit]]

class ToolSearchTool(BaseTool):
    """按独立意图选择延迟工具。"""

    def __init__(
        self, tool_view: ToolRegistryView, *, decision_client: DecisionEvaluator | None = None,
        prompt_snapshot: PromptSnapshot | None = None,
    ) -> None:
        """保存静态范围视图，并借用可选的 Decision evaluator。"""
        self.tool_view = tool_view
        self.decision_client, self.prompt_snapshot = decision_client, prompt_snapshot
        capabilities = {ToolCapability.READ}
        if decision_client is not None:
            capabilities.add(ToolCapability.NETWORK)
        self.definition = ToolDefinition(
            name="tool_search",
            description=(
                "按独立搜索意图选择延迟工具，每项至多一个，无匹配返回 null；"
                "下一请求只有实际加载了完整 schema 的工具才可调用。"
            ),
            input_schema=ToolSearchInput.model_json_schema(), capabilities=capabilities,
            metadata={
                "examples": [{"input": {"queries": ["file search"]}}],
                "tags": ["discovery"], "version": "1.0",
                "deprecated": False, "deprecation_message": None,
            },
        )

    @property
    def input_model(self) -> type[BaseModel] | None:
        """两种搜索后端共享同一输入模型。"""
        return ToolSearchInput

    def validate_input(self, params: dict[str, Any]) -> BaseModel | dict[str, Any]:
        """在模型工具参数入口校验并规范化各项查询。"""
        try:
            return ToolSearchInput.model_validate(params)
        except ValueError as exc:
            raise IrisToolValidationError("tool_search 参数校验失败", error=str(exc)) from exc

    async def arun(
        self, params: BaseModel | dict[str, Any], context: ToolExecutionContext
    ) -> ToolResult:
        """从本次允许目录选择工具，并投影统一的选择结果。"""
        search = cast(ToolSearchInput, params)
        groups = search.normalized_groups()
        available = self.tool_view.available_tools
        if self.decision_client is not None:
            candidates = [
                t.definition for t in available
                if t.definition.deferred and (groups is None or t.definition.group in groups)
            ]
            selected, metadata = await _select_with_decision(
                self.decision_client, search.queries, candidates, self.prompt_snapshot
            )
        else:
            names = {tool.name for tool in available}
            selected, metadata = [], {}
            for query in search.queries:
                hits = self.tool_view.registry.search_deferred(
                    query, include_groups=groups, allowed_names=names, limit=1
                )
                selected.append(hits[0] if hits else None)
        return _selection_result(self.name, search.queries, selected, metadata)

async def _select_with_decision(
    evaluator: DecisionEvaluator, queries: list[str], candidates: list[ToolDefinition],
    prompt_snapshot: PromptSnapshot | None,
) -> tuple[list[ToolDefinition | None], dict[str, Any]]:
    """按意图一次提问，按题号映射回答。"""
    if not candidates:
        return [None] * len(queries), {}
    if prompt_snapshot is None:
        raise IrisToolExecutionError("Decision 工具发现需要项目 prompt 快照")
    try:
        instructions = [
            prompt_snapshot.render("tool_discovery_instruction", {"query_index": i}).strip()
            for i in range(len(queries))
        ]
    except IrisTemplateError as exc:
        raise IrisToolExecutionError("工具发现指令模板渲染失败", **exc.context) from exc
    candidate_map = {f"c{i}": definition for i, definition in enumerate(candidates)}
    options: dict[str, str | None] = dict.fromkeys(candidate_map)
    options["none"] = "No available tool matches this query."
    request = DecisionRequest.model_construct(
        state={
            "queries": queries,
            "tools": {
                key: {"name": definition.name, "description": definition.description}
                for key, definition in candidate_map.items()
            },
        },
        questions={
            f"q{i}": ChoiceQuestion.model_construct(instructions=text, options=options)
            for i, text in enumerate(instructions)
        },
    )
    try:
        response = await evaluator.evaluate(request)
    except IrisDecisionError as exc:
        raise IrisToolExecutionError("工具发现 Decision 调用失败", error=str(exc)) from exc
    choices = (cast(ChoiceAnswer, response.answers[f"q{i}"]).choice for i in range(len(queries)))
    selected = [None if key == "none" else candidate_map[key] for key in choices]
    return selected, {
        "feature": "tools.discovery", "provider": response.provider, "model": response.model,
        "question_count": len(queries),
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }


def _selection_result(
    tool_name: str, queries: list[str], selected: list[ToolDefinition | None],
    decision_metadata: dict[str, Any],
) -> ToolResult:
    """保留逐意图结果，摘要和披露按首次命中顺序去重。"""
    unique = {definition.name: definition for definition in selected if definition is not None}
    data = {
        "selections": [
            {"query": query, "tool": definition.name if definition is not None else None}
            for query, definition in zip(queries, selected, strict=True)
        ],
        "tools": [
            {"name": spec.name, "description": spec.description[:240], "group": spec.group}
            for spec in unique.values()
        ],
    }
    metadata: dict[str, Any] = {"context_revealed_tools": list(unique)}
    if decision_metadata:
        metadata["decision"] = decision_metadata
    return ToolResult(
        tool_use_id="", tool_name=tool_name, data=data, metadata=metadata,
        content=[TextBlock(text=json.dumps(data, ensure_ascii=False, separators=(",", ":")))],
    )
