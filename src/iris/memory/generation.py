"""将不可变经历提炼为观察，再把观察整理为正式知识的无工具生成流程。"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, ValidationError

from ..exceptions import IrisMemoryError, IrisProviderError
from ..message import LLMRequest, LLMResponse, Msg
from ..message.llm import JsonSchemaFormat
from ..prompts import PromptSnapshot
from ..providers.protocols import CompletionProvider
from ..utils.generation_worker import check_generation_cancelled
from ..utils.structured_output import structured_output
from . import generation_models as gen
from . import models as m
from .prompts import memory_output_contract, structured_memory_prompt

if TYPE_CHECKING:
    from .service import MemoryService

class _ExtractedObservation(m._Strict):
    """模型只能引用本批提供的证据标签，持久身份由程序绑定。"""
    text: str = Field(pattern=r"\S")
    applicability: str = ""
    category: m.MemoryCategory = m.MemoryCategory.USER
    kind: m.MemoryItemKind = m.MemoryItemKind.NOTE
    reason: str = Field(pattern=r"\S")
    evidence: tuple[str, ...] = Field(min_length=1)
    target_item_ids: tuple[str, ...] = ()

class _FlushResponse(m._Strict):
    """一次 flush 的完整模型输出，空观察列表也表示已读完本批。"""
    observations: tuple[_ExtractedObservation, ...]

class _ProposedOperation(m._Strict):
    """模型修改计划的外部边界；new_key 仅是本响应内的引用标签。"""
    action: Literal["add", "update", "merge", "delete", "support"]
    target_id: str | None = None
    new_key: str | None = None
    text: str | None = Field(default=None, pattern=r"\S")
    category: m.MemoryCategory | None = None
    kind: m.MemoryItemKind | None = None
    evidence: tuple[str, ...] = ()
    merge_ids: tuple[str, ...] = ()
    reason: str = Field(pattern=r"\S")

class _Resolution(m._Strict):
    """观察归入已有 ID、本响应新增标签，或以原因解释忽略。"""
    observation_id: str
    target_id: str | None = None
    reason: str = Field(pattern=r"\S")

class _DreamResponse(m._Strict):
    """一次完整 dreaming 响应。"""
    operations: tuple[_ProposedOperation, ...]
    resolutions: tuple[_Resolution, ...]

_FLUSH_INSTRUCTIONS = """observations 是本批提炼的观察；没有值得保留的内容时返回空列表。
text 是正文，applicability 是适用范围，reason 只说明保存用途；category/kind 使用 schema 枚举。
episodes 描述来源，records.episode_ref 对应 episodes.ref；只有 records.ref 可作本批证据。
context 仅供理解，每条观察至少引用一个支持正文的证据 ref；target_item_ids 只能引用输入中已有条目。
不调用工具，不使用模型外部知识。"""

_DREAM_INSTRUCTIONS = """operations 是正式记忆的最终操作，resolutions 为本批每个观察提供唯一去向。
所有证据引用使用 evidence 中的 ref；evidence.record 是原文分组，真实区间由程序保存。
add 使用唯一 new_key，数据库 ID 由程序生成；其它操作 target_id 必须来自本批 items。
update 保持 ID；merge 的 target_id 是已有 keeper，merge_ids 是其它被合并条目。
同一已有条目只能有一种最终操作；新增或改写必须给出完整正文及当前支持证据集合。
support 只补证据不改正文，delete 删除已无保留价值的知识。
每个观察必须且只能有一个 resolution：target_id 为已有 ID 或本响应新增标签，
也可为 null 并用 reason 解释忽略原因；不得指向本次退役条目。
无需修改时 operations 可为空，但仍须完成全部观察的 resolution。"""

def _request(
    model: str, prompt: str, source: dict[str, object], max_tokens: int, *,
    response_format: JsonSchemaFormat, reasoning_effort: str | None = None,
) -> LLMRequest:
    return LLMRequest(
        model=model,
        messages=[Msg.system(prompt), Msg.user(json.dumps(source, ensure_ascii=False))],
        max_tokens=max_tokens, temperature=0, response_format=response_format,
        provider_options={} if reasoning_effort is None else {"reasoning_effort": reasoning_effort},
    )

def generation_prompt_descriptions() -> dict[str, tuple[str, dict[str, Any]]]:
    """给出 flush/dream 的实际固定契约与代表模板变量，不暴露响应模型。"""
    return {
        "memory_flush": (memory_output_contract(_FLUSH_INSTRUCTIONS, _FlushResponse), {}),
        "memory_dream": (memory_output_contract(_DREAM_INSTRUCTIONS, _DreamResponse), {}),
    }

def _dependencies(service: MemoryService) -> tuple[CompletionProvider, str]:
    if service.generation_provider is None or service.generation_model is None:
        raise IrisMemoryError("memory 生成 provider/model 未配置")
    return service.generation_provider, service.generation_model

def _parse[T: BaseModel](response: LLMResponse, schema: type[T]) -> T:
    if response.finish_reason != "stop":
        raise IrisMemoryError("memory 生成响应未完整结束", finish_reason=response.finish_reason)
    try:
        return schema.model_validate_json(response.to_msg().text)
    except ValidationError as exc:
        raise IrisMemoryError("memory 生成响应不符合阶段 JSON 契约") from exc

def _usage(response: LLMResponse) -> dict[str, int]:
    return {
        "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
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
    scope: gen.MemoryMaintenanceScope | None, sources: tuple[gen.MemorySource, ...]
) -> None:
    """在模型和输入消费边界由宿主重读本批资格；失效保留材料。"""
    raise_if_generation_cancelled()
    if scope is not None and not await scope.check(sources):
        raise asyncio.CancelledError

def _record_metadata(record: m.MemoryRecord) -> dict[str, Any]:
    """生成材料不重复发送工具预览；原始证据与 artifact 定位仍留在存储。"""
    metadata = dict(record.metadata)
    artifact = metadata.get("artifact")
    if metadata.get("record_kind") == "tool_result" and isinstance(artifact, dict):
        metadata["artifact"] = {key: value for key, value in artifact.items() if key != "preview"}
    return metadata

def _flush_input(
    namespace: str, slices: Sequence[gen.EpisodeSlice], progresses: tuple[gen.EpisodeProgress, ...]
) -> dict[str, object]:
    """序列化固定原文片段并附带不参与消费的有限前情。"""
    progress_by_id = {p.episode.id: p for p in progresses}
    episodes: dict[str, dict[str, Any]] = {}
    records = []
    context = []
    for index, piece in enumerate(slices):
        check_generation_cancelled()
        progress = progress_by_id[piece.episode_id]
        episode = progress.episode
        captured = "lifecycle_source_id" in episode.metadata
        if episode.id not in episodes:
            meta = dict(episode.metadata)
            outcome = progress.source_outcome
            if captured:
                outcome = outcome or meta.get("outcome")
                for key in ("lifecycle_source_id", "run_id", "outcome",
                            "start_message_count", "end_message_count"):
                    meta.pop(key, None)
            info = dict(ref=f"p{len(episodes)}", source_type=episode.source_type,
                        source_id=episode.source_id, metadata=meta, run_outcome=outcome)
            episodes[episode.id] = {k: v for k, v in info.items() if v}
        pos = next(i for i, r in enumerate(episode.records) if r.id == piece.record_id)
        record = episode.records[pos]
        data = record.model_dump(mode="json", include={"source_type", "role", "occurred_at"})
        data.update(ref=f"e{index}" if m.has_learning_text(record, piece.start) else None,
                    episode_ref=episodes[episode.id]["ref"], start=piece.start,
                    end=piece.end, text=piece.text)
        meta = _record_metadata(record)
        meta.pop("evidence_allowed", None)
        if captured:
            meta.pop("message_ordinal", None)
            meta.pop("block_index", None)
        if meta:
            data["metadata"] = meta
        if record.artifacts:
            data["artifacts"] = [a.model_dump(mode="json") for a in record.artifacts]
        records.append(data)
        if not index and (piece.start or pos):
            previous = record.text[:piece.start] if piece.start else episode.records[pos - 1].text
            context.append(previous[-256:])
    return dict(namespace=namespace, episodes=list(episodes.values()), records=records,
                context=context)

def _select_flush(
    progresses: tuple[gen.EpisodeProgress, ...], provider: CompletionProvider,
    budget: int, build: Callable[[Sequence[gen.EpisodeSlice]], LLMRequest],
) -> tuple[tuple[gen.EpisodeSlice, ...], LLMRequest]:
    """先按记录选片，单条超长才二分截取固定字符区间。"""
    slices: list[gen.EpisodeSlice] = []
    has_evidence = False

    for progress in progresses:
        episode, cursor = progress.episode, progress.cursor
        for index, record in enumerate(episode.records[cursor.record_index:]):
            check_generation_cancelled()
            start = 0 if index else cursor.text_offset
            end = len(record.text)
            piece = gen.EpisodeSlice(episode.id, record.id, start, end, record.text[start:])
            if not has_evidence and not m.has_learning_text(record, start):
                # 无证据前缀只推进原文游标，不受无需调用模型的请求预算限制。
                slices.append(piece)
                continue
            if provider.estimate_input_tokens(build([*slices, piece])) <= budget:
                slices.append(piece)
                has_evidence = has_evidence or m.has_learning_text(record, start)
                continue
            if slices:
                return tuple(slices), build(slices)
            low, high = start, end
            while low < high:
                check_generation_cancelled()
                middle = (low + high + 1) // 2
                candidate = replace(piece, end=middle, text=record.text[start:middle])
                if provider.estimate_input_tokens(build([candidate])) <= budget:
                    low = middle
                else:
                    high = middle - 1
            if low == start:
                raise IrisMemoryError("memory flush 输入预算不足以容纳一个证据片段")
            paragraph_end = record.text.rfind("\n", start, low)
            if paragraph_end > start:
                low = paragraph_end + 1
            slices.append(replace(piece, end=low, text=record.text[start:low]))
            return tuple(slices), build(slices)
    return tuple(slices), build(slices)

async def flush(
    service: MemoryService, namespace: str, *, prompt_snapshot: PromptSnapshot,
    scope: gen.MemoryMaintenanceScope | None = None,
) -> gen.GenerationResult:
    """消费一批固定原文片段，原子保存观察和处理位置。"""
    provider, model = _dependencies(service)
    io = service.run_async_io
    started = perf_counter()
    usage: Counter[str] = Counter()
    input_ids: tuple[str, ...] = ()
    try:
        allowed = scope.episode_sources if scope else None
        progresses = tuple(await io(
            partial(service.store.list_pending_episodes, namespace, allowed_sources=allowed)
        ))
        if not progresses:
            return service._observe_generation_result(
                gen.GenerationResult(namespace=namespace, stage="flush", status="empty")
            )
        prompt, response_format = await io(lambda: (
            structured_memory_prompt(prompt_snapshot, "memory_flush", _FLUSH_INSTRUCTIONS,
                                     _FlushResponse), structured_output(_FlushResponse)
        ))
        config = service.generation_config

        def build(pieces: Sequence[gen.EpisodeSlice]) -> LLMRequest:
            return _request(
                model, prompt, _flush_input(namespace, pieces, progresses),
                config.flush_output_budget_tokens, response_format=response_format,
                reasoning_effort=config.flush_reasoning_effort,
            )

        budget = config.flush_input_budget_tokens
        slices, request = await io(partial(_select_flush, progresses, provider, budget, build))
        records = {(p.episode.id, r.id): r for p in progresses for r in p.episode.records}
        model_attempts = 0
        for attempt in range(2):
            input_ids = tuple(dict.fromkeys(p.episode_id for p in slices))
            sources = tuple(dict.fromkeys(
                p.source for p in progresses if p.source and p.episode.id in input_ids
            ))
            refs = {
                f"e{i}": m.MemoryEvidenceRef(kind="episode", source_id=p.episode_id,
                    record_id=p.record_id, start=p.start, end=p.end)
                for i, p in enumerate(slices)
                if m.has_learning_text(records[p.episode_id, p.record_id], p.start)
            }
            await _check_sources(scope, sources)
            if not refs:
                extracted = _FlushResponse(observations=())
                break
            try:
                model_attempts += 1
                with service.observability.bind({"iris.model.purpose": "memory_flush"}):
                    response = await provider.complete(request)
                usage.update(_usage(response))
                extracted = await io(partial(_parse, response, _FlushResponse))
                break
            except (IrisProviderError, IrisMemoryError) as exc:
                usage.update(exc.context.get("usage", {}))
                detail = exc.context
                truncated = "length" in (detail.get("status"), detail.get("finish_reason")) or (
                    detail.get("status") == "incomplete"
                    and detail.get("reason") == {"reason": "max_output_tokens"})
                if attempt or not truncated:
                    raise
                # 多条记录保留前半批；单条记录保留前半段，成功后只提交这个前缀。
                if len(slices) > 1:
                    slices = slices[: len(slices) // 2]
                else:
                    piece = slices[0]
                    length = len(piece.text) // 2
                    if length == 0:
                        raise
                    slices = (replace(piece, end=piece.start + length, text=piece.text[:length]),)
                request = await io(partial(build, slices))
        known_items = {key for p in slices
                       for key in records[p.episode_id, p.record_id].metadata.get(
                           "memory_item_ids", ())}
        observations: list[m.MemoryObservation] = []
        for observation in extracted.observations:
            if not set(observation.evidence) <= refs.keys():
                raise IrisMemoryError("flush 引用了本批之外的证据")
            if not set(observation.target_item_ids) <= known_items:
                raise IrisMemoryError("flush 引用了材料之外的记忆条目")
            evidence = tuple(refs[key] for key in observation.evidence)
            observations.append(m.MemoryObservation.model_construct(
                namespace=namespace, generation_model=model,
                **(vars(observation) | {"evidence": evidence}),
            ))
        await before_generation_commit()
        await _check_sources(scope, sources)
        result = gen.GenerationResult(
            namespace=namespace, stage="flush", status="completed", usage=usage,
            elapsed_seconds=perf_counter() - started, input_ids=input_ids,
            counts=dict(observations=len(observations), slices=len(slices),
                        model_attempts=model_attempts),
            consumed_ranges=tuple(gen.MemoryConsumedRange(
                episode_id=p.episode_id, record_id=p.record_id, start=p.start, end=p.end
            ) for p in slices),
        )
        batch = gen.FlushCommit(namespace, slices, tuple(observations), result)
        result = await _commit(service, result, partial(service.store.commit_flush, batch))
    except (Exception, asyncio.CancelledError) as exc:
        await _failed(service, namespace, "flush", exc, started, usage, input_ids)
        raise
    raise_if_generation_cancelled()
    state = await service.ageneration_state(namespace, scope=scope)
    return result.model_copy(update={"has_more": bool(state.pending_episodes)})

async def _commit(
    service: MemoryService, result: gen.GenerationResult, commit: Callable[[], bool]
) -> gen.GenerationResult:
    if not await service.run_async_io(commit, complete_on_cancel=True):
        result = result.model_copy(update={"status": "conflict", "consumed_ranges": ()})
        await service.run_async_io(
            partial(service.store.record_generation_result, result), complete_on_cancel=True
        )
    return service._observe_generation_result(result)

def _dream_input(
    snapshot: gen.DreamSnapshot,
) -> tuple[dict[str, object], dict[str, m.MemoryEvidenceRef]]:
    """只投影整理所需内容，完整证据定位留在程序内。"""
    labels: dict[m.MemoryEvidenceRef, str] = {}

    def project(entry: m.MemoryItem | m.MemoryObservation) -> dict[str, Any]:
        data = entry.model_dump(mode="json", exclude_none=True, include={
            "id", "text", "category", "kind", "status", "superseded_by", "artifacts",
            "metadata", "applicability", "target_item_ids",
        })
        data["evidence"] = [labels.setdefault(e, f"e{len(labels)}") for e in entry.evidence]
        return data

    observations = [project(o) for o in snapshot.observations]
    items = [project(i) for i in snapshot.items]
    refs = {key: value for value, key in labels.items()}
    records: dict[tuple[str, str], str] = {}
    locators = [
        dict(ref=key, kind=e.kind, start=e.start, end=e.end,
             record=records.setdefault((e.source_id, e.record_id), f"r{len(records)}"))
        for key, e in refs.items()
    ]
    return dict(namespace=snapshot.namespace, observations=observations, items=items,
                evidence=locators), refs

def _prepare_dream_request(
    service: MemoryService, snapshot: gen.DreamSnapshot, provider: CompletionProvider,
    model: str, prompt: str,
) -> tuple[LLMRequest, dict[str, m.MemoryEvidenceRef], int]:
    """按经历批量定位原文，约束本批可用的模型输出。"""
    source, refs = _dream_input(snapshot)
    records = {}
    for episode_id in {e.source_id for e in refs.values()}:
        check_generation_cancelled()
        episode = service.store.get_episode(episode_id, snapshot.namespace)
        records.update({(episode_id, r.id): r for r in episode.records})
    excerpts = {}
    for key, ref in refs.items():
        record = records[ref.source_id, ref.record_id]
        excerpts[key] = dict(role=record.role, text=record.text[ref.start:ref.end],
                             occurred_at=record.occurred_at, metadata=_record_metadata(record))
    source["original_evidence"] = excerpts
    response_format = structured_output(_DreamResponse)
    schema = response_format["schema"]
    observation_ids = [observation.id for observation in snapshot.observations]
    schema["properties"]["resolutions"].update(
        minItems=len(observation_ids), maxItems=len(observation_ids)
    )
    item_ids = [i.id for i in snapshot.items if i.status == m.MemoryItemStatus.ACTIVE]
    new_keys = [f"new-{index}" for index in range(len(snapshot.observations))]
    operation_fields = schema["$defs"]["_ProposedOperation"]["properties"]
    resolution_fields = schema["$defs"]["_Resolution"]["properties"]
    resolution_fields["observation_id"]["enum"] = observation_ids
    for properties, field, choices in (
        (operation_fields, "target_id", item_ids), (operation_fields, "new_key", new_keys),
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
        model, prompt, source, service.generation_config.dream_output_budget_tokens,
        response_format=response_format,
    )
    return request, refs, provider.estimate_input_tokens(request)

def _bind_plan(
    response: _DreamResponse, snapshot: gen.DreamSnapshot, refs: dict[str, m.MemoryEvidenceRef],
) -> gen.DreamPlan:
    """一次校验外部引用与整批去向，然后生成唯一内部计划。"""
    items = {i.id: i for i in snapshot.items if i.status == m.MemoryItemStatus.ACTIVE}
    new_ids: dict[str, str] = {}
    touched: set[str] = set()
    retired: set[str] = set()
    operations: list[gen.DreamOperation] = []
    for op in response.operations:
        if not set(op.evidence) <= refs.keys():
            raise IrisMemoryError("dream 引用了快照之外的证据")
        if op.action == "add":
            key = op.new_key
            if not key or key in new_ids or key in items or op.target_id is not None:
                raise IrisMemoryError("dream 新增标签必须唯一且不冒充已有条目")
            new_ids[key] = m._new_id()
        elif op.target_id not in items or op.new_key is not None:
            raise IrisMemoryError("dream 修改目标必须来自本次快照")
        targets = set(op.merge_ids)
        if ((op.action == "merge") != bool(targets) or op.target_id in targets
                or len(targets) != len(op.merge_ids)):
            raise IrisMemoryError("dream 仅合并操作需要指定 keeper 之外的条目")
        if op.target_id is not None:
            targets.add(op.target_id)
        if not targets <= items.keys() or targets & touched:
            raise IrisMemoryError("dream 对同一条目给出了重复或范围外操作")
        if op.action != "delete" and not op.evidence:
            raise IrisMemoryError("dream 必须提供当前支持证据")
        if op.action in {"add", "update", "merge"} and op.text is None:
            raise IrisMemoryError("dream 新增或改写必须提供完整正文")
        retired.update(targets if op.action == "delete" else op.merge_ids)
        touched.update(targets)
        current = items.get(op.target_id)
        operations.append(gen.DreamOperation(
            action=op.action, target_id=op.target_id, text=op.text,
            new_id=new_ids.get(op.new_key), reason=op.reason,
            category=op.category or (current.category if current else m.MemoryCategory.USER),
            kind=op.kind or (current.kind if current else m.MemoryItemKind.NOTE),
            evidence=tuple(refs[key] for key in op.evidence), merge_ids=op.merge_ids,
        ))
    if Counter(r.observation_id for r in response.resolutions) != Counter(
        o.id for o in snapshot.observations
    ):
        raise IrisMemoryError("dream 必须为本批每个观察提供唯一去向")
    active = (items.keys() | new_ids.keys()) - retired
    resolutions = []
    for r in response.resolutions:
        target = r.target_id
        if target is not None and target not in active:
            raise IrisMemoryError("dream 观察不能归入未知或本次退役条目")
        resolutions.append(gen.ObservationResolution(observation_id=r.observation_id,
                            item_id=new_ids.get(target, target), reason=r.reason))
    return gen.DreamPlan(operations=tuple(operations), resolutions=tuple(resolutions))

async def dream(
    service: MemoryService, namespace: str, *, prompt_snapshot: PromptSnapshot,
    scope: gen.MemoryMaintenanceScope | None = None,
) -> gen.GenerationResult:
    """在输入预算内整理待处理观察。"""
    provider, model = _dependencies(service)
    io = service.run_async_io
    started = perf_counter()
    usage: dict[str, int] = {}
    input_ids: tuple[str, ...] = ()
    try:
        read = partial(service.store.read_dream_snapshot, namespace,
                       allowed_sources=scope.allowed_sources if scope else None)
        snapshot = await io(read)
        if not snapshot.observations:
            return service._observe_generation_result(
                gen.GenerationResult(namespace=namespace, stage="dream", status="empty")
            )
        prompt = await io(lambda: structured_memory_prompt(
            prompt_snapshot, "memory_dream", _DREAM_INSTRUCTIONS, _DreamResponse
        ))
        while snapshot.observations:
            input_ids = tuple(o.id for o in snapshot.observations)
            request, refs, tokens = await io(
                partial(_prepare_dream_request, service, snapshot, provider, model, prompt)
            )
            if tokens <= service.generation_config.dream_input_budget_tokens:
                break
            if len(input_ids) == 1:
                raise IrisMemoryError("单条观察及比较材料超过 dream 输入预算")
            snapshot = await io(
                partial(read, observation_ids=input_ids[:len(input_ids) // 2])
            )
        else:
            return service._observe_generation_result(
                gen.GenerationResult(namespace=namespace, stage="dream", status="conflict")
            )
        await _check_sources(scope, snapshot.sources)
        with service.observability.bind({"iris.model.purpose": "memory_dream"}):
            response = await provider.complete(request)
        usage = _usage(response)
        plan = await io(
            lambda: _bind_plan(_parse(response, _DreamResponse), snapshot, refs)
        )
        await before_generation_commit()
        await _check_sources(scope, snapshot.sources)
        counts: dict[str, int] = dict(Counter(operation.action for operation in plan.operations))
        changed = {op.target_id or op.new_id for op in plan.operations if op.action != "support"}
        counts.update(
            unchanged=sum(bool(r.item_id) and r.item_id not in changed for r in plan.resolutions),
            processed_observations=len(snapshot.observations),
            ignored=sum(r.item_id is None for r in plan.resolutions),
        )
        result = gen.GenerationResult(
            namespace=namespace, stage="dream", status="completed", usage=usage,
            elapsed_seconds=perf_counter() - started, input_ids=input_ids, counts=counts,
            item_revision=snapshot.item_revision,
        )
        commit = partial(service.store.commit_dream, snapshot, plan, result=result)
        result = await _commit(service, result, commit)
    except (Exception, asyncio.CancelledError) as exc:
        await _failed(service, namespace, "dream", exc, started, usage, input_ids)
        raise
    raise_if_generation_cancelled()
    state = await service.ageneration_state(namespace, scope=scope)
    if result.status == "completed" and state.item_revision != snapshot.item_revision:
        await io(lambda: service._rebuild_committed(namespace))
    return result.model_copy(update={
        "item_revision": state.item_revision, "has_more": bool(state.pending_observations)
    })

async def _failed(
    service: MemoryService, namespace: str, stage: Literal["flush", "dream", "overview"],
    exc: BaseException, started: float, usage: dict[str, int],
    input_ids: tuple[str, ...], item_revision: int | None = None,
) -> None:
    """失败与取消保留已知成本和输入定位，不消费材料或伪装为空结果。"""
    result = gen.GenerationResult(
        namespace=namespace, stage=stage, item_revision=item_revision,
        status="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
        error=str(exc) or type(exc).__name__, usage=usage,
        elapsed_seconds=perf_counter() - started, input_ids=input_ids,
    )
    await service.run_async_io(
        lambda: service.store.record_generation_result(result), complete_on_cancel=True
    )
    service._observe_generation_result(result)
