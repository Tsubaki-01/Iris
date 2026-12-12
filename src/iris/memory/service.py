"""记忆 SDK、异步 IO 与维护周期。"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine, Sequence
from contextvars import ContextVar
from dataclasses import KW_ONLY, dataclass, field, replace
from functools import partial, wraps
from time import perf_counter
from typing import Any, Concatenate

from ..exceptions import IrisMemoryError
from ..observability.facts import record_source_adoption
from ..observability.provider import observe_provider
from ..observability.service import Observability
from ..prompts import PromptSnapshot, PromptSource
from ..providers.protocols import CompletionProvider
from ..utils.background_io import BackgroundIO
from . import generation_models as gen
from . import models as m
from .generation import (
    _failed,
    _usage,
    before_generation_commit,
    dream,
    flush,
    raise_if_generation_cancelled,
)
from .mirror import FileMemoryMirror, MemoryFileAccess, freshness_warning
from .prompts import build_overview_request, complete_overview_content, snapshot_memory_prompts
from .sqlite import SQLiteMemoryStore

logger = logging.getLogger(__name__)
_cycle_failures: ContextVar[list[gen.GenerationResult] | None] = ContextVar(
    "iris_memory_cycle_failures", default=None
)

def _offload[**P, T](
    method: Callable[Concatenate[MemoryService, P], T],
) -> Callable[Concatenate[MemoryService, P], Coroutine[Any, Any, T]]:
    """同步和异步 SDK 共用一个操作，保留参数类型及完整的事务边界。"""
    @wraps(method)
    async def invoke(self: MemoryService, /, *args: P.args, **kwargs: P.kwargs) -> T:
        return await self.run_async_io(partial(method, self, *args, **kwargs))
    return invoke

@dataclass(eq=False)
class MemoryService:
    """长期记忆服务，SQLite 持有权威知识，镜像按版本刷新。"""
    store: SQLiteMemoryStore
    _: KW_ONLY
    mirror: FileMemoryMirror | None = None
    overview_provider: CompletionProvider | None = None
    overview_model: str | None = None
    overview_config: m.MemoryOverviewConfig = field(default_factory=m.MemoryOverviewConfig)
    generation_provider: CompletionProvider | None = None
    generation_model: str | None = None
    generation_config: gen.MemoryGenerationConfig = field(
        default_factory=gen.MemoryGenerationConfig
    )
    prompt_source: PromptSource | None = None
    observability: Observability | None = None

    def __post_init__(self) -> None:
        observer = self.observability = self.observability or Observability()
        if self.overview_provider is not None:
            self.overview_provider = observe_provider(self.overview_provider, observer)
        if self.generation_provider is not None:
            self.generation_provider = observe_provider(self.generation_provider, observer)
        io = BackgroundIO()
        self.run_async_io = io.run
        self.wait_pending_io = io.wait_pending
        self._change_listeners: list[Callable[[str], None]] = []

    def add_change_listener(self, callback: Callable[[str], None]) -> None:
        """订阅新材料和正式写入；回调在实际写入所在线程执行。"""
        self._change_listeners.append(callback)

    def remove_change_listener(self, callback: Callable[[str], None]) -> None:
        """释放当前宿主注册的变更回调。"""
        self._change_listeners.remove(callback)

    def _notify_change(self, namespace: str) -> None:
        """持久写入后唤醒维护；通知失败不改变已提交写入的结果。"""
        for callback in tuple(self._change_listeners):
            try:
                callback(namespace)
            except Exception:
                logger.warning("memory 维护通知失败 namespace=%s", namespace, exc_info=True)

    def list_pending_sources(self, namespace: str) -> tuple[gen.MemorySource, ...]:
        """向宿主提供待消费材料的来源，生命周期资格由宿主判断。"""
        return self.store.list_pending_sources(namespace)
    alist_pending_sources = _offload(list_pending_sources)

    async def aread_learning_readiness(self, namespace: str) -> gen.MemoryLearningReadiness:
        """异步读取短原文就绪事实，不执行生命周期资格判断或学习。"""
        return await self.run_async_io(partial(self.store.read_learning_readiness, namespace))

    async def aadmit_learning_sources(
        self, namespace: str, *, allowed_sources: frozenset[tuple[str, str]], threshold: int,
    ) -> gen.MemoryLearningReadiness:
        """由宿主持资源锁后调用领域原子准入，不复制计数或校验。"""
        return await self.run_async_io(partial(
            self.store.admit_learning_sources, namespace,
            allowed_sources=allowed_sources, threshold=threshold,
        ))

    def generation_state(
        self, namespace: str, *, scope: gen.MemoryMaintenanceScope | None = None
    ) -> gen.GenerationState:
        """读取生成积压、最近阶段结果。"""
        state = self.store.generation_state(
            namespace, allowed_sources=scope.allowed_sources if scope else None,
            episode_sources=scope.episode_sources if scope else None,
        )
        if self.mirror is None:
            return state
        overview = self.mirror.read_overview(namespace)
        return replace(state, overview_revision=overview[0] if overview is not None else None)
    ageneration_state = _offload(generation_state)

    async def _adopt_prompts(self, boundary: str) -> PromptSnapshot:
        """在实际采用时固定一次提示快照并记录其来源。"""
        prompts = await self.run_async_io(lambda: snapshot_memory_prompts(self.prompt_source))
        record_source_adoption(
            owner_kind="memory", source_kind="prompt_snapshot", boundary=boundary,
            documents=prompts.source_documents(),
        )
        return prompts

    async def flush(
        self, namespace: str, *, scope: gen.MemoryMaintenanceScope | None = None
    ) -> gen.GenerationResult:
        """从已捕获经历提炼一批观察；正式知识在 dreaming 后才可读取。"""
        prompts = await self._adopt_prompts("memory_flush")
        return await flush(self, namespace, prompt_snapshot=prompts, scope=scope)

    async def dream(
        self, namespace: str, *, scope: gen.MemoryMaintenanceScope | None = None,
    ) -> gen.GenerationResult:
        """将一批观察原子整理到正式知识，不隐式执行 flush。"""
        prompts = await self._adopt_prompts("memory_dream")
        return await dream(self, namespace, prompt_snapshot=prompts, scope=scope)

    def _observe_generation_result(self, result: gen.GenerationResult) -> gen.GenerationResult:
        self.observability.maintenance_result("memory", result.stage, result.status)
        results = _cycle_failures.get()
        if results is not None and result.status in {"failed", "cancelled"}:
            results.append(result)
        return result

    async def maintain_cycle(
        self, namespace: str, *, scope: gen.MemoryMaintenanceScope, cycle_id: str
    ) -> gen.MemoryCycleResult:
        """执行一轮有界维护，返回真实阶段与当前范围的剩余积压。"""
        results: list[gen.GenerationResult] = []
        state = await self.ageneration_state(namespace, scope=scope)
        prompts = await self._adopt_prompts("memory_cycle")
        token = _cycle_failures.set(results)
        try:
            if state.pending_episodes and not state.pending_observations:
                results.append(await flush(self, namespace, prompt_snapshot=prompts, scope=scope))
                state = await self.ageneration_state(namespace, scope=scope)
            if state.pending_observations and (not results or results[-1].status != "conflict"):
                results.append(await dream(self, namespace, prompt_snapshot=prompts, scope=scope))
                state = await self.ageneration_state(namespace, scope=scope)
            if self.mirror and (not results or results[-1].status != "conflict"):
                if state.projection_revision != state.item_revision:
                    await self.run_async_io(partial(
                        self.mirror.rebuild_from_store, self.store, namespace
                    ))
                if state.item_revision and state.overview_revision != state.item_revision:
                    _, result = await self._refresh_overview(namespace, prompts)
                    results.append(result)
        except Exception:
            # 已有领域失败结果时将它返回给周期调用方；无阶段结果的 IO 错误继续抛出。
            if not results or results[-1].status != "failed":
                raise
        finally:
            _cycle_failures.reset(token)
        state = await self.ageneration_state(namespace, scope=scope)
        stale = self.mirror is not None and (
            state.projection_revision != state.item_revision
            or (state.item_revision > 0 and state.overview_revision != state.item_revision)
        )
        more = bool(state.pending_episodes or state.pending_observations or stale)
        return gen.MemoryCycleResult(cycle_id, tuple(results), more)

    def observe(self, input: m.MemoryObserveInput) -> m.MemoryEpisode:
        """保存待提炼的原始经历。"""
        records = input.records or (m.MemoryRecord(
            text=input.text, source_type=input.source_type, source_id=input.source_id,
            artifacts=tuple(input.artifacts),
        ),)
        episode = m.MemoryEpisode(namespace=input.namespace, source_type=input.source_type,
                                source_id=input.source_id, records=records, metadata=input.metadata)
        stored = self.store.add_episode(episode)
        self._notify_change(stored.namespace)
        return stored

    def remember(self, input: m.MemoryWriteInput) -> m.MemoryItem:
        """直接写入正式知识并刷新镜像。"""
        item = self.store.add_item(m.MemoryItem.model_construct(**vars(input)))
        self._rebuild_committed(item.namespace)
        return item
    aremember = _offload(remember)

    def update(
        self, item_id: str, namespace: str, patch: m.MemoryItemPatch, *, reason: str,
        source_type: m.MemorySourceType = m.MemorySourceType.SDK, source_id: str = "",
    ) -> m.MemoryItem:
        """修改显式指定的字段并绑定本次来源。"""
        change = m._ItemUpdate.model_construct(
            **{k: getattr(patch, k) for k in patch.model_fields_set},
            reason=reason, source_type=source_type, source_id=source_id,
        )
        stored = self.store.update_item(item_id, namespace, change)
        self._rebuild_committed(namespace)
        return stored
    aupdate = _offload(update)

    def search(
        self, query: m.MemorySearchQuery, namespaces: Sequence[str]
    ) -> m.MemorySearchResponse:
        """在调用方绑定的读取范围内搜索当前活跃记忆。"""
        return self.store.search(query, namespaces)
    asearch = _offload(search)

    def forget(self, item_id: str, namespace: str, *, reason: str) -> bool:
        """按命名空间软删除，返回是否实际删除。"""
        if not reason.strip():
            raise IrisMemoryError("删除记忆必须提供原因", item_id=item_id)

        deleted = self.store.delete_item(item_id, namespace)
        if deleted:
            self._rebuild_committed(namespace)
        return deleted
    aforget = _offload(forget)

    def get_item(self, item_id: str, namespaces: Sequence[str]) -> m.MemoryItem | None:
        """在授权范围中按 ID 读取条目。"""
        return self.store.get_item(item_id, namespaces)
    aget_item = _offload(get_item)

    def list_items(
        self, namespaces: Sequence[str], *, limit: int | None = 50,
        categories: list[m.MemoryCategory] | None = None,
        kinds: list[m.MemoryItemKind] | None = None,
    ) -> list[m.MemoryItem]:
        """联合列出允许 namespace 中的近期活跃长期记忆条目。"""
        return self.store.list_items(namespaces, limit=limit, categories=categories, kinds=kinds)
    alist_items = _offload(list_items)

    def file_access(self, read_namespaces: Sequence[str]) -> MemoryFileAccess | None:
        """提供通用文件工具所需的当前只读路径和版本接口。"""
        if self.mirror is None:
            return None
        return MemoryFileAccess(self.mirror.root, tuple(read_namespaces), self.store)

    def projection_warning(self, namespace: str) -> str | None:
        """返回已保存数据库条目尚未完整投影时的可见说明。"""
        access = self.file_access((namespace,))
        return access.projection_warning(namespace) if access else None

    def load_overviews(self, namespaces: Sequence[str]) -> tuple[m.MemoryOverviewDocument, ...]:
        """一次读取已发布概览；缺文件只返回确定的缺产物说明。"""
        if self.mirror is None:
            return ()
        documents: list[m.MemoryOverviewDocument] = []
        for namespace in namespaces:
            published = self.mirror.read_overview(namespace)
            if published is None:
                revision = None
                text = navigation = "尚未生成概览，知识范围未知。"
                warning = None
            else:
                revision, text, navigation = published
                state = self.store.read_namespace_state(namespace)
                warning = freshness_warning(state, revision, overview=True)
            documents.append(m.MemoryOverviewDocument(
                namespace, self.mirror.document_path(namespace), revision, text, navigation, warning
            ))
        return tuple(documents)
    aload_overviews = _offload(load_overviews)

    async def refresh_overview(self, namespace: str) -> m.MemoryOverviewGenerationResult:
        """显式生成和发布概览，保留旧完整产物及实际模型用量。"""
        prompts = await self._adopt_prompts("memory_overview")
        overview, _ = await self._refresh_overview(namespace, prompts)
        return overview

    async def _refresh_overview(
        self, namespace: str, prompt_snapshot: PromptSnapshot
    ) -> tuple[m.MemoryOverviewGenerationResult, gen.GenerationResult]:
        provider, model = self.overview_provider, self.overview_model
        if self.mirror is None or provider is None or model is None:
            raise IrisMemoryError("memory 概览生成依赖未配置", namespace=namespace)
        started = perf_counter()
        snapshot = await self.run_async_io(lambda: self.store.read_namespace_snapshot(namespace))
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        try:
            if snapshot.items:
                config = self.overview_config
                request = await self.run_async_io(partial(
                    build_overview_request, snapshot, model, config, prompt_snapshot
                ))
                tokens = await self.run_async_io(partial(provider.estimate_input_tokens, request))
                if tokens > config.input_budget_tokens:
                    raise IrisMemoryError("memory 概览生成输入容量不足，保留最后完整产物",
                        estimated_tokens=tokens, input_budget_tokens=config.input_budget_tokens)
                with self.observability.bind({"iris.model.purpose": "memory_overview"}):
                    response = await provider.complete(request)
                usage = _usage(response)
                content = await self.run_async_io(partial(complete_overview_content, response))
            else:
                content = m.MemoryOverviewContent(core_facts="", knowledge_scope="当前无记忆。")
            await before_generation_commit()
            published, state = await self.run_async_io(
                partial(self.mirror.publish_overview, self.store, snapshot, content),
                complete_on_cancel=True,
            )
        except (Exception, asyncio.CancelledError) as exc:
            if isinstance(exc, IrisMemoryError):
                exc.context.update(
                    namespace=namespace, source_revision=snapshot.state.item_revision, usage=usage,
                    elapsed_seconds=perf_counter() - started,
                )
            await _failed(self, namespace, "overview", exc, started, usage, (),
                          snapshot.state.item_revision)
            raise
        result = gen.GenerationResult(
            namespace=namespace, stage="overview", status="completed", usage=usage,
            elapsed_seconds=perf_counter() - started, item_revision=snapshot.state.item_revision,
            counts={"items": len(snapshot.items), "published": int(published)},
        )
        await self.run_async_io(
            lambda: self.store.record_generation_result(result), complete_on_cancel=True
        )
        self._observe_generation_result(result)
        raise_if_generation_cancelled()
        overview = m.MemoryOverviewGenerationResult(
            namespace, self.mirror.namespace_directory(namespace) / "Memory.md",
            snapshot.state.item_revision, state.item_revision, state.projection_revision,
            len(snapshot.items), published, None if published else "已生成但未发布，已有更新版本",
            usage, result.elapsed_seconds,
        )
        return overview, result

    def _rebuild_committed(self, namespace: str) -> None:
        """数据库成功后同步完整正文，失败由版本状态对读取方明示。"""
        if self.mirror is not None:
            try:
                self.mirror.rebuild_from_store(self.store, namespace)
            except Exception:
                logger.warning("memory mirror 重建失败 namespace=%s", namespace, exc_info=True)
        self._notify_change(namespace)
