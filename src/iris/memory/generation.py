"""将不可变经历提炼为观察，再把观察整理为正式知识的无工具生成流程。"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..exceptions import IrisMemoryError, IrisProviderError
from ..message import LLMRequest, LLMResponse, Msg
from ..message.llm import JsonSchemaFormat
from ..prompts import PromptSnapshot
from ..providers.protocols import CompletionProvider
from ..utils.generation_worker import check_generation_cancelled
from ..utils.structured_output import structured_output
from ._learning import has_learning_text
from ._prompts import memory_output_contract, structured_memory_prompt
from .generation_models import (
    DreamOperation,
    DreamPlan,
    DreamSnapshot,
    EpisodeProgress,
    EpisodeSlice,
    FlushCommit,
    GenerationResult,
    MemoryConsumedRange,
    MemoryGenerationConfig,
    MemoryMaintenanceScope,
    MemorySource,
    ObservationResolution,
)
from .models import (
    MemoryCategory,
    MemoryEvidenceRef,
    MemoryItemKind,
    MemoryObservation,
    MemoryRecord,
    _new_id,
)

if TYPE_CHECKING:
    from .service import MemoryService


class _ExtractedObservation(BaseModel):
    """模型只能引用本批提供的证据标签，持久身份由程序绑定。"""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(pattern=r"\S")
    applicability: str = ""
    category: MemoryCategory = MemoryCategory.USER
    kind: MemoryItemKind = MemoryItemKind.NOTE
    reason: str = Field(pattern=r"\S")
    evidence: tuple[str, ...] = Field(min_length=1)
    target_item_ids: tuple[str, ...] = ()


class _FlushResponse(BaseModel):
    """一次 flush 的完整模型输出，空观察列表也表示已读完本批。"""

    model_config = ConfigDict(extra="forbid")
    observations: tuple[_ExtractedObservation, ...]


class _ProposedOperation(BaseModel):
    """模型修改计划的外部边界；new_key 仅是本响应内的引用标签。"""

    model_config = ConfigDict(extra="forbid")
    action: Literal["add", "update", "merge", "delete", "support"]
    target_id: str | None = None
    new_key: str | None = None
    text: str | None = Field(default=None, pattern=r"\S")
    category: MemoryCategory | None = None
    kind: MemoryItemKind | None = None
    evidence: tuple[str, ...] = ()
    merge_ids: tuple[str, ...] = ()
    reason: str = Field(pattern=r"\S")


class _Resolution(BaseModel):
    """观察归入已有 ID、本响应新增标签，或以原因解释忽略。"""

    model_config = ConfigDict(extra="forbid")
    observation_id: str
    target_id: str | None = None
    reason: str = Field(pattern=r"\S")


class _DreamResponse(BaseModel):
    """一次完整 dreaming 响应。"""

    model_config = ConfigDict(extra="forbid")
    operations: tuple[_ProposedOperation, ...]
    resolutions: tuple[_Resolution, ...]


_FLUSH_INSTRUCTIONS = """observations 是本批提炼的观察；没有值得保留的内容时返回空列表。
text 是正文，applicability 是适用范围，reason 只说明保存用途；category/kind 使用 schema 枚举。
episodes 描述来源，records.episode_ref 对应 episodes.ref；只有 records.ref 可作本批证据。
context 仅供理解，每条观察至少引用一个支持正文的证据 ref；target_item_ids 只能引用输入中已有条目。
不调用工具，不使用模型外部知识。"""

_DREAM_INSTRUCTIONS = """operations 是正式记忆的最终操作，resolutions 为本批每个观察提供唯一去向。
所有证据引用使用 evidence 中的 ref；evidence.record 是原文分组，真实区间由程序保存。
explicit_changes 列出本批必须检查的事件 ref，events.changes 给出修改前后字段值。
add 使用唯一 new_key，数据库 ID 由程序生成；其它操作 target_id 必须来自本批 items。
update 保持 ID；merge 的 target_id 是已有 keeper，merge_ids 是其它被合并条目。
同一已有条目只能有一种最终操作；新增或改写必须给出完整正文及当前支持证据集合。
support 只补证据不改正文，delete 删除已无保留价值的知识。
每个观察必须且只能有一个 resolution：target_id 为已有 ID 或本响应新增标签，
也可为 null 并用 reason 解释忽略原因；不得指向本次退役条目。
无需修改时 operations 可为空，但仍须完成全部观察的 resolution 与 explicit_changes 检查。"""


def _request(
    model: str,
    prompt: str,
    source: dict[str, object],
    max_tokens: int,
    *,
    response_format: JsonSchemaFormat,
    reasoning_effort: str | None = None,
) -> LLMRequest:
    """构造一次独立预算的无工具请求。"""
    return LLMRequest(
        model=model,
        messages=[Msg.system(prompt), Msg.user(json.dumps(source, ensure_ascii=False))],
        max_tokens=max_tokens,
        temperature=0,
        response_format=response_format,
        provider_options={} if reasoning_effort is None else {"reasoning_effort": reasoning_effort},
    )


def generation_prompt_descriptions() -> dict[str, tuple[str, dict[str, Any]]]:
    """给出 flush/dream 的实际固定契约与代表模板变量，不暴露响应模型。"""
    return {
        "memory_flush": (memory_output_contract(_FLUSH_INSTRUCTIONS, _FlushResponse), {}),
        "memory_dream": (memory_output_contract(_DREAM_INSTRUCTIONS, _DreamResponse), {}),
    }


def _dependencies(service: MemoryService) -> tuple[CompletionProvider, str]:
    """在显式 SDK 阶段入口检查实际所需的生成依赖。"""
    if service.generation_provider is None or service.generation_model is None:
        raise IrisMemoryError("memory 生成 provider/model 未配置")
    return service.generation_provider, service.generation_model


def _parse[T: BaseModel](response: LLMResponse, schema: type[T]) -> T:
    """在外部响应边界接受完整 JSON，一次解析为可信模型。"""
    if response.finish_reason != "stop":
        raise IrisMemoryError("memory 生成响应未完整结束", finish_reason=response.finish_reason)
    try:
        return schema.model_validate_json(response.to_msg().text)
    except ValidationError as exc:
        raise IrisMemoryError("memory 生成响应不符合阶段 JSON 契约") from exc


def _usage(response: LLMResponse) -> dict[str, int]:
    """记录真实维护成本，与主运行 usage 分开。"""
    return {
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "total_tokens": response.total_tokens,
    }


async def before_generation_commit() -> None:
    """给前台入场机会，并拒绝吞掉取消后返回的迟到模型结果。"""
    await asyncio.sleep(0)
    raise_if_generation_cancelled()


def raise_if_generation_cancelled() -> None:
    """短提交收口后继续传播已请求的取消，不再启动下一阶段或派生工作。"""
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError


async def _check_sources(
    scope: MemoryMaintenanceScope | None, sources: tuple[MemorySource, ...]
) -> None:
    """在模型和输入消费边界由宿主重读本批资格；失效保留材料。"""
    raise_if_generation_cancelled()
    if scope is not None and not await scope.check(sources):
        raise asyncio.CancelledError


def _record_metadata(record: MemoryRecord) -> dict[str, Any]:
    """生成材料不重复发送工具预览；原始证据与 artifact 定位仍留在存储。"""
    metadata = dict(record.metadata)
    artifact = metadata.get("artifact")
    if metadata.get("record_kind") == "tool_result" and isinstance(artifact, dict):
        metadata["artifact"] = {key: value for key, value in artifact.items() if key != "preview"}
    return metadata


def _flush_input(
    namespace: str, slices: list[EpisodeSlice], progresses: tuple[EpisodeProgress, ...]
) -> dict[str, object]:
    """序列化固定原文片段并附带不参与消费的有限前情。"""
    progresses_by_episode = {progress.episode.id: progress for progress in progresses}
    episode_refs: dict[str, str] = {}
    episode_inputs: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    context: list[str] = []
    for index, piece in enumerate(slices):
        check_generation_cancelled()
        progress = progresses_by_episode[piece.episode_id]
        episode = progress.episode
        captured = "lifecycle_source_id" in episode.metadata
        if episode.id not in episode_refs:
            episode_ref = f"p{len(episode_refs)}"
            episode_refs[episode.id] = episode_ref
            episode_input: dict[str, object] = {
                "ref": episode_ref,
                "source_type": episode.source_type.value,
            }
            if episode.source_id:
                episode_input["source_id"] = episode.source_id
            metadata = {
                key: value
                for key, value in episode.metadata.items()
                if not captured
                or key
                not in {
                    "lifecycle_source_id",
                    "run_id",
                    "start_message_count",
                    "end_message_count",
                    "outcome",
                }
            }
            if metadata:
                episode_input["metadata"] = metadata
            outcome = progress.source_outcome
            if outcome is None and captured:
                outcome = episode.metadata.get("outcome")
            if outcome is not None:
                episode_input["run_outcome"] = outcome
            episode_inputs.append(episode_input)
        record_index, record = next(
            (i, record) for i, record in enumerate(episode.records) if record.id == piece.record_id
        )
        projected: dict[str, object] = {
            "ref": f"e{index}" if has_learning_text(record, piece.start) else None,
            "episode_ref": episode_refs[episode.id],
            "role": record.role,
            "start": piece.start,
            "end": piece.end,
            "text": piece.text,
            "occurred_at": record.occurred_at,
            "source_type": record.source_type.value,
        }
        metadata = {
            key: value
            for key, value in _record_metadata(record).items()
            if key != "evidence_allowed"
            and (not captured or key not in {"message_ordinal", "block_index"})
        }
        if metadata:
            projected["metadata"] = metadata
        if record.artifacts:
            projected["artifacts"] = [
                artifact.model_dump(mode="json") for artifact in record.artifacts
            ]
        records.append(projected)
        if index == 0:
            if piece.start:
                context.append(record.text[max(0, piece.start - 256) : piece.start])
            elif record_index:
                context.append(episode.records[record_index - 1].text[-256:])
    return {
        "namespace": namespace,
        "episodes": episode_inputs,
        "records": records,
        "context": context,
    }


def _select_flush(
    namespace: str,
    progresses: tuple[EpisodeProgress, ...],
    provider: CompletionProvider,
    model: str,
    config: MemoryGenerationConfig,
    prompt: str,
) -> tuple[tuple[EpisodeSlice, ...], LLMRequest]:
    """先按记录选片，单条超长才二分截取固定字符区间。"""
    slices: list[EpisodeSlice] = []
    has_evidence = False

    def build(pieces: list[EpisodeSlice]) -> LLMRequest:
        return _request(
            model,
            prompt,
            _flush_input(namespace, pieces, progresses),
            config.flush_output_budget_tokens,
            response_format=structured_output(_FlushResponse),
            reasoning_effort=config.flush_reasoning_effort,
        )

    for progress in progresses:
        for index in range(progress.cursor.record_index, len(progress.episode.records)):
            check_generation_cancelled()
            record = progress.episode.records[index]
            start = progress.cursor.text_offset if index == progress.cursor.record_index else 0
            end = len(record.text)
            piece = EpisodeSlice(progress.episode.id, record.id, start, end, record.text[start:end])
            if not has_evidence and not has_learning_text(record, start):
                # 无证据前缀只推进原文游标，不受无需调用模型的请求预算限制。
                slices.append(piece)
                continue
            if (
                provider.estimate_input_tokens(build([*slices, piece]))
                <= config.flush_input_budget_tokens
            ):
                slices.append(piece)
                has_evidence = has_evidence or has_learning_text(record, start)
                continue
            if slices:
                return tuple(slices), build(slices)
            low, high = start, end
            while low < high:
                check_generation_cancelled()
                middle = (low + high + 1) // 2
                candidate = EpisodeSlice(
                    piece.episode_id, piece.record_id, start, middle, record.text[start:middle]
                )
                if (
                    provider.estimate_input_tokens(build([candidate]))
                    <= config.flush_input_budget_tokens
                ):
                    low = middle
                else:
                    high = middle - 1
            if low == start:
                raise IrisMemoryError("memory flush 输入预算不足以容纳一个证据片段")
            paragraph_end = record.text.rfind("\n", start, low)
            if paragraph_end > start:
                low = paragraph_end + 1
            slices.append(
                EpisodeSlice(piece.episode_id, piece.record_id, start, low, record.text[start:low])
            )
            return tuple(slices), build(slices)
    return tuple(slices), build(slices)


async def flush(
    service: MemoryService,
    namespace: str,
    *,
    prompt_snapshot: PromptSnapshot,
    scope: MemoryMaintenanceScope | None = None,
) -> GenerationResult:
    """消费一批固定原文片段，原子保存观察和处理位置。"""
    provider, model = _dependencies(service)
    started = perf_counter()
    usage: dict[str, int] = {}
    input_ids: tuple[str, ...] = ()
    result_recorded = False
    try:
        progresses = tuple(
            await service.run_async_io(
                lambda: service.store.list_pending_episodes(
                    namespace, allowed_sources=None if scope is None else scope.episode_sources
                )
            )
        )
        if not progresses:
            return service._observe_generation_result(
                GenerationResult(namespace=namespace, stage="flush", status="empty")
            )
        prompt = await service.run_async_io(
            lambda: structured_memory_prompt(
                prompt_snapshot, "memory_flush", _FLUSH_INSTRUCTIONS, _FlushResponse
            )
        )
        slices, request = await service.run_async_io(
            partial(
                _select_flush,
                namespace,
                progresses,
                provider,
                model,
                service.generation_config,
                prompt,
            )
        )
        records = {
            (progress.episode.id, record.id): record
            for progress in progresses
            for record in progress.episode.records
        }
        model_attempts = 0
        for attempt in range(2):
            input_ids = tuple(dict.fromkeys(piece.episode_id for piece in slices))
            sources = tuple(
                dict.fromkeys(
                    progress.source
                    for progress in progresses
                    if progress.episode.id in input_ids and progress.source is not None
                )
            )
            refs = {
                f"e{i}": MemoryEvidenceRef(
                    kind="episode",
                    source_id=piece.episode_id,
                    record_id=piece.record_id,
                    start=piece.start,
                    end=piece.end,
                )
                for i, piece in enumerate(slices)
                if has_learning_text(records[piece.episode_id, piece.record_id], piece.start)
            }
            await _check_sources(scope, sources)
            if not refs:
                extracted = _FlushResponse(observations=())
                break
            try:
                model_attempts += 1
                with service.observability.bind({"iris.model.purpose": "memory_flush"}):
                    response = await provider.complete(request)
                usage = dict(Counter(usage) + Counter(_usage(response)))
                extracted = await service.run_async_io(partial(_parse, response, _FlushResponse))
                break
            except (IrisProviderError, IrisMemoryError) as exc:
                usage = dict(Counter(usage) + Counter(exc.context.get("usage", {})))
                truncated = (
                    exc.context.get("status") == "length"
                    or exc.context.get("finish_reason") == "length"
                    or (
                        exc.context.get("status") == "incomplete"
                        and exc.context.get("reason") == {"reason": "max_output_tokens"}
                    )
                )
                if not truncated or attempt == 1:
                    raise
                # 多条记录保留前半批；单条记录保留前半段，成功后只提交这个前缀。
                if len(slices) > 1:
                    slices = slices[: len(slices) // 2]
                else:
                    piece = slices[0]
                    length = len(piece.text) // 2
                    if length == 0:
                        raise
                    slices = (
                        EpisodeSlice(
                            piece.episode_id,
                            piece.record_id,
                            piece.start,
                            piece.start + length,
                            piece.text[:length],
                        ),
                    )

                def retry_request(pieces: tuple[EpisodeSlice, ...] = slices) -> LLMRequest:
                    return _request(
                        model,
                        prompt,
                        _flush_input(namespace, list(pieces), progresses),
                        service.generation_config.flush_output_budget_tokens,
                        response_format=structured_output(_FlushResponse),
                        reasoning_effort=service.generation_config.flush_reasoning_effort,
                    )

                request = await service.run_async_io(retry_request)
        known_items = {
            item_id
            for piece in slices
            for item_id in records[piece.episode_id, piece.record_id].metadata.get(
                "memory_item_ids", []
            )
        }
        observations: list[MemoryObservation] = []
        for observation in extracted.observations:
            if not set(observation.evidence) <= refs.keys():
                raise IrisMemoryError("flush 引用了本批之外的证据")
            if not set(observation.target_item_ids) <= known_items:
                raise IrisMemoryError("flush 引用了材料之外的记忆条目")
            observations.append(
                MemoryObservation.model_construct(
                    namespace=namespace,
                    text=observation.text,
                    applicability=observation.applicability,
                    category=observation.category,
                    kind=observation.kind,
                    reason=observation.reason,
                    evidence=tuple(refs[key] for key in observation.evidence),
                    target_item_ids=observation.target_item_ids,
                    generation_model=model,
                )
            )
        await before_generation_commit()
        await _check_sources(scope, sources)
        result = GenerationResult(
            namespace=namespace,
            stage="flush",
            status="completed",
            usage=usage,
            elapsed_seconds=perf_counter() - started,
            input_ids=input_ids,
            counts={
                "observations": len(observations),
                "slices": len(slices),
                "model_attempts": model_attempts,
            },
            consumed_ranges=tuple(
                MemoryConsumedRange(
                    episode_id=piece.episode_id,
                    record_id=piece.record_id,
                    start=piece.start,
                    end=piece.end,
                )
                for piece in slices
            ),
        )
        committed = await service.run_async_io(
            lambda: service.store.commit_flush(
                FlushCommit(namespace, slices, tuple(observations), result)
            ),
            complete_on_cancel=True,
        )
        if not committed:
            result = result.model_copy(update={"status": "conflict", "consumed_ranges": ()})
            await service.run_async_io(
                lambda: service.store.record_generation_result(result), complete_on_cancel=True
            )
        result_recorded = True
        service._observe_generation_result(result)
        raise_if_generation_cancelled()
        state = await service.ageneration_state(namespace, scope=scope)
        return result.model_copy(update={"has_more": bool(state.pending_episodes)})
    except (Exception, asyncio.CancelledError) as exc:
        if not result_recorded:
            await _failed(service, namespace, "flush", exc, started, usage, input_ids)
        raise


def _dream_input(snapshot: DreamSnapshot) -> tuple[dict[str, object], dict[str, MemoryEvidenceRef]]:
    """只投影整理所需内容，完整证据定位留在程序内。"""
    refs: dict[str, MemoryEvidenceRef] = {}
    by_value: dict[MemoryEvidenceRef, str] = {}

    def evidence(values: tuple[MemoryEvidenceRef, ...]) -> list[str]:
        keys: list[str] = []
        for value in values:
            if value not in by_value:
                key = f"e{len(refs)}"
                refs[key] = value
                by_value[value] = key
            keys.append(by_value[value])
        return keys

    observations = [
        {
            "id": observation.id,
            "text": observation.text,
            "applicability": observation.applicability,
            "category": observation.category.value,
            "kind": observation.kind.value,
            "evidence": evidence(observation.evidence),
            "target_item_ids": observation.target_item_ids,
        }
        for observation in snapshot.observations
    ]
    items: list[dict[str, object]] = []
    for item in snapshot.items:
        projected: dict[str, object] = {
            "id": item.id,
            "text": item.text,
            "category": item.category.value,
            "kind": item.kind.value,
            "status": item.status.value,
            "evidence": evidence(item.evidence),
        }
        if item.superseded_by is not None:
            projected["superseded_by"] = item.superseded_by
        if item.artifacts:
            projected["artifacts"] = [
                artifact.model_dump(mode="json") for artifact in item.artifacts
            ]
        if item.metadata:
            projected["metadata"] = item.metadata
        items.append(projected)
    events: list[dict[str, object]] = []
    event_refs: dict[str, str] = {}
    for event in snapshot.events:
        ref = evidence((MemoryEvidenceRef(kind="event", source_id=event.id),))[0]
        event_refs[event.id] = ref
        before, after = event.before or {}, event.after or {}
        changes = {
            field: {"before": before.get(field), "after": after.get(field)}
            for field in (
                "text",
                "category",
                "kind",
                "status",
                "superseded_by",
                "artifacts",
                "metadata",
            )
            if before.get(field) != after.get(field)
        }
        events.append(
            {
                "ref": ref,
                "event_type": event.event_type.value,
                "actor": event.actor.value,
                "source_type": event.source_type.value,
                "item_id": event.item_id,
                "reason": event.reason,
                "created_at": event.created_at,
                "changes": changes,
            }
        )
    record_refs: dict[tuple[str, str | None], str] = {}
    locators: list[dict[str, object]] = []
    for ref, value in refs.items():
        if value.kind == "event":
            locators.append({"ref": ref, "kind": "event"})
            continue
        record = (value.source_id, value.record_id)
        if record not in record_refs:
            record_refs[record] = f"r{len(record_refs)}"
        locators.append(
            {
                "ref": ref,
                "kind": "episode",
                "record": record_refs[record],
                "start": value.start,
                "end": value.end,
            }
        )
    return {
        "namespace": snapshot.namespace,
        "observations": observations,
        "items": items,
        "explicit_changes": [event_refs[change.event_id] for change in snapshot.changes],
        "events": events,
        "evidence": locators,
    }, refs


def _prepare_dream_request(
    service: MemoryService,
    snapshot: DreamSnapshot,
    provider: CompletionProvider,
    model: str,
    prompt: str,
) -> tuple[LLMRequest, dict[str, MemoryEvidenceRef], int]:
    """在同一同步作业中补充原文、构造请求并估算 token；知识使用固定快照。"""
    source, refs = _dream_input(snapshot)
    episodes = {
        ref.source_id: service.store.get_episode(ref.source_id, snapshot.namespace)
        for ref in refs.values()
        if ref.kind == "episode"
    }
    excerpts: dict[str, dict[str, object]] = {}
    for key, ref in refs.items():
        check_generation_cancelled()
        if ref.kind == "episode":
            episode = episodes[ref.source_id]
            record = next(record for record in episode.records if record.id == ref.record_id)
            excerpts[key] = {
                "role": record.role,
                "text": record.text[ref.start : ref.end],
                "occurred_at": record.occurred_at,
                "metadata": _record_metadata(record),
            }
    source["original_evidence"] = excerpts
    response_format = structured_output(_DreamResponse)
    schema = response_format["schema"]
    observation_ids = [observation.id for observation in snapshot.observations]
    schema["properties"]["resolutions"].update(
        minItems=len(observation_ids), maxItems=len(observation_ids)
    )
    if observation_ids:
        schema["$defs"]["_Resolution"]["properties"]["observation_id"]["enum"] = observation_ids
    item_ids = [item.id for item in snapshot.items]
    new_keys = [
        f"new-{index}" for index in range(len(snapshot.observations) + len(snapshot.changes))
    ]
    operation_fields = schema["$defs"]["_ProposedOperation"]["properties"]
    resolution_fields = schema["$defs"]["_Resolution"]["properties"]
    for properties, field, choices in (
        (operation_fields, "target_id", item_ids),
        (operation_fields, "new_key", new_keys),
        (resolution_fields, "target_id", item_ids + new_keys),
    ):
        properties[field] = (
            {"anyOf": [{"type": "string", "enum": choices}, {"type": "null"}]}
            if choices
            else {"type": "null"}
        )
    for field, choices in (("merge_ids", item_ids), ("evidence", list(refs))):
        if choices:
            operation_fields[field]["items"]["enum"] = choices
        else:
            operation_fields[field]["maxItems"] = 0
    request = _request(
        model,
        prompt,
        source,
        service.generation_config.dream_output_budget_tokens,
        response_format=response_format,
    )
    return request, refs, provider.estimate_input_tokens(request)


def _bind_plan(
    response: _DreamResponse,
    snapshot: DreamSnapshot,
    refs: dict[str, MemoryEvidenceRef],
) -> DreamPlan:
    """一次校验外部引用与整批去向，然后生成唯一内部计划。"""
    items = {item.id: item for item in snapshot.items}
    new_ids: dict[str, str] = {}
    touched: set[str] = set()
    operations: list[DreamOperation] = []
    for operation in response.operations:
        if not set(operation.evidence) <= refs.keys():
            raise IrisMemoryError("dream 引用了快照之外的证据")
        if operation.action == "add":
            key = operation.new_key
            if not key or key in new_ids or key in items or operation.target_id is not None:
                raise IrisMemoryError("dream 新增标签必须唯一且不冒充已有条目")
            new_ids[key] = _new_id()
        elif operation.target_id not in items or operation.new_key is not None:
            raise IrisMemoryError("dream 修改目标必须来自本次快照")
        targets = ({operation.target_id} if operation.target_id else set()) | set(
            operation.merge_ids
        )
        if not targets <= items.keys() or targets & touched:
            raise IrisMemoryError("dream 对同一条目给出了重复或范围外操作")
        if operation.action == "merge" and (
            not operation.merge_ids or operation.target_id in operation.merge_ids
        ):
            raise IrisMemoryError("dream 合并必须指定 keeper 之外的条目")
        if operation.action != "merge" and operation.merge_ids:
            raise IrisMemoryError("仅合并操作可以指定 merge_ids")
        if operation.action in {"add", "update", "merge"} and (
            operation.text is None or not operation.evidence
        ):
            raise IrisMemoryError("dream 新增或改写必须提供完整正文及当前支持证据")
        touched.update(targets)
        current = items.get(operation.target_id)
        operations.append(
            DreamOperation.model_construct(
                action=operation.action,
                target_id=operation.target_id,
                new_id=new_ids.get(operation.new_key),
                text=operation.text,
                category=operation.category
                or (current.category if current else MemoryCategory.USER),
                kind=operation.kind or (current.kind if current else MemoryItemKind.NOTE),
                evidence=tuple(refs[key] for key in operation.evidence),
                merge_ids=operation.merge_ids,
                reason=operation.reason,
            )
        )
    ids = [resolution.observation_id for resolution in response.resolutions]
    if len(set(ids)) != len(ids) or set(ids) != {item.id for item in snapshot.observations}:
        raise IrisMemoryError("dream 必须为本批每个观察提供唯一去向")
    retired = {target for operation in operations for target in operation.merge_ids}
    retired.update(
        cast(str, operation.target_id) for operation in operations if operation.action == "delete"
    )
    resolutions: list[ObservationResolution] = []
    for resolution in response.resolutions:
        target = resolution.target_id
        if target is not None and (
            target not in items and target not in new_ids or target in retired
        ):
            raise IrisMemoryError("dream 观察不能归入未知或本次退役条目")
        resolutions.append(
            ObservationResolution.model_construct(
                observation_id=resolution.observation_id,
                item_id=new_ids.get(target, target),
                reason=resolution.reason,
            )
        )
    return DreamPlan.model_construct(operations=tuple(operations), resolutions=tuple(resolutions))


async def dream(
    service: MemoryService,
    namespace: str,
    *,
    prompt_snapshot: PromptSnapshot,
    retry_blocked: bool = False,
    scope: MemoryMaintenanceScope | None = None,
) -> GenerationResult:
    """按完整比较包预算选材，原子整理一批观察及显式变更。"""
    provider, model = _dependencies(service)
    config = service.generation_config
    started = perf_counter()
    usage: dict[str, int] = {}
    input_ids: tuple[str, ...] = ()
    blocked = 0
    result_recorded = False
    try:
        await service.run_async_io(
            lambda: service.store.retry_blocked(
                namespace,
                budget=None if retry_blocked else config.dream_input_budget_tokens,
                allowed_sources=None if scope is None else scope.allowed_sources,
            )
        )
        snapshot = await service.run_async_io(
            lambda: service.store.read_dream_snapshot(
                namespace, allowed_sources=None if scope is None else scope.allowed_sources
            )
        )
        if not snapshot.observations and not snapshot.changes:
            return service._observe_generation_result(
                GenerationResult(
                    namespace=namespace, stage="dream", status="empty", counts={"blocked": 0}
                )
            )
        prompt = await service.run_async_io(
            lambda: structured_memory_prompt(
                prompt_snapshot, "memory_dream", _DREAM_INSTRUCTIONS, _DreamResponse
            )
        )
        while True:
            while True:
                if not snapshot.observations and not snapshot.changes:
                    result = GenerationResult(
                        namespace=namespace,
                        stage="dream",
                        status="blocked" if blocked else "empty",
                        counts={"blocked": blocked},
                    )
                    if blocked:
                        await service.run_async_io(
                            partial(service.store.record_generation_result, result)
                        )
                    return service._observe_generation_result(result)
                request, refs, estimated_tokens = await service.run_async_io(
                    partial(_prepare_dream_request, service, snapshot, provider, model, prompt)
                )
                if estimated_tokens <= config.dream_input_budget_tokens:
                    break
                inputs = [
                    *(("observation", item.id) for item in snapshot.observations),
                    *(("change", item.event_id) for item in snapshot.changes),
                ]
                if len(inputs) == 1:
                    await before_generation_commit()
                    await _check_sources(scope, snapshot.sources)
                    marked = await service.run_async_io(
                        partial(
                            service.store.block_dream,
                            snapshot,
                            reason="完整比较材料超过 dreaming 输入预算",
                            budget=config.dream_input_budget_tokens,
                            dependency_item_ids=tuple(item.id for item in snapshot.items),
                        ),
                        complete_on_cancel=True,
                    )
                    if not marked:
                        return service._observe_generation_result(
                            GenerationResult(namespace=namespace, stage="dream", status="conflict")
                        )
                    blocked += 1
                    raise_if_generation_cancelled()
                    if blocked == 16:
                        state = await service.ageneration_state(namespace, scope=scope)
                        result = GenerationResult(
                            namespace=namespace,
                            stage="dream",
                            status="blocked",
                            counts={"blocked": blocked},
                            has_more=bool(state.pending_observations or state.pending_changes),
                        )
                        await service.run_async_io(
                            partial(service.store.record_generation_result, result)
                        )
                        return service._observe_generation_result(result)
                    break
                selected = inputs[: max(1, len(inputs) // 2)]
                snapshot = await service.run_async_io(
                    partial(
                        service.store.read_dream_snapshot,
                        namespace,
                        observation_ids=tuple(
                            key for kind, key in selected if kind == "observation"
                        ),
                        change_ids=tuple(key for kind, key in selected if kind == "change"),
                        allowed_sources=None if scope is None else scope.allowed_sources,
                    )
                )
            if estimated_tokens <= config.dream_input_budget_tokens:
                break
            snapshot = await service.run_async_io(
                lambda: service.store.read_dream_snapshot(
                    namespace, allowed_sources=None if scope is None else scope.allowed_sources
                )
            )
        input_ids = tuple(
            [item.id for item in snapshot.observations]
            + [item.event_id for item in snapshot.changes]
        )
        await _check_sources(scope, snapshot.sources)
        with service.observability.bind({"iris.model.purpose": "memory_dream"}):
            response = await provider.complete(request)
        usage = _usage(response)
        plan = await service.run_async_io(
            lambda: _bind_plan(_parse(response, _DreamResponse), snapshot, refs)
        )
        await before_generation_commit()
        await _check_sources(scope, snapshot.sources)
        counts: dict[str, int] = dict(Counter(operation.action for operation in plan.operations))
        counts.update(
            blocked=blocked, ignored=sum(item.item_id is None for item in plan.resolutions)
        )
        changed_targets = {
            target
            for operation in plan.operations
            if operation.action != "support"
            for target in (operation.target_id, operation.new_id, *operation.merge_ids)
            if target is not None
        }
        counts.update(
            processed_observations=len(snapshot.observations),
            processed_changes=len(snapshot.changes),
            unchanged=sum(
                resolution.item_id is not None and resolution.item_id not in changed_targets
                for resolution in plan.resolutions
            )
            + sum(change.item_id not in changed_targets for change in snapshot.changes),
        )
        result = GenerationResult(
            namespace=namespace,
            stage="dream",
            status="completed",
            usage=usage,
            elapsed_seconds=perf_counter() - started,
            input_ids=input_ids,
            counts=counts,
            item_revision=snapshot.item_revision,
        )
        committed = await service.run_async_io(
            lambda: service.store.commit_dream(snapshot, plan, result=result),
            complete_on_cancel=True,
        )
        if not committed:
            result = result.model_copy(update={"status": "conflict"})
            await service.run_async_io(
                lambda: service.store.record_generation_result(result), complete_on_cancel=True
            )
        result_recorded = True
        service._observe_generation_result(result)
        raise_if_generation_cancelled()
        if committed:
            state = await service.ageneration_state(namespace, scope=scope)
            if state.item_revision != snapshot.item_revision:
                await service.run_async_io(
                    lambda: service._rebuild_committed(namespace, generation_result_id=result.id)
                )
        state = await service.ageneration_state(namespace, scope=scope)
        return result.model_copy(
            update={
                "item_revision": state.item_revision,
                "has_more": bool(state.pending_observations or state.pending_changes),
            }
        )
    except (Exception, asyncio.CancelledError) as exc:
        if not result_recorded:
            await _failed(service, namespace, "dream", exc, started, usage, input_ids)
        raise


async def _failed(
    service: MemoryService,
    namespace: str,
    stage: Literal["flush", "dream"],
    exc: BaseException,
    started: float,
    usage: dict[str, int],
    input_ids: tuple[str, ...],
) -> None:
    """失败与取消保留已知成本和输入定位，不消费材料或伪装为空结果。"""
    result = GenerationResult(
        namespace=namespace,
        stage=stage,
        status="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
        error=str(exc) or type(exc).__name__,
        usage=usage,
        elapsed_seconds=perf_counter() - started,
        input_ids=input_ids,
    )
    await service.run_async_io(
        lambda: service.store.record_generation_result(result), complete_on_cancel=True
    )
    service._observe_generation_result(result)
