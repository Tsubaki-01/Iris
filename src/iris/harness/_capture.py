"""两类学习服务共享按水位分页的原文捕获，独立提交和恢复。"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from typing import Any

from ..evolution import models as ev
from ..evolution.service import EvolutionService
from ..exceptions import IrisRunPersistenceError
from ..lifecycle import LifecycleStore, RunRecord
from ..lifecycle.history import RunMessageSlice
from ..memory import MemoryService
from ..memory.generation_models import GenerationResult, MemoryCaptureSource
from ..memory.models import MemoryEpisode, MemoryRecord, MemorySourceType
from ..message import Role, TextBlock, ToolResultBlock, ToolUseBlock
from ._command_lifecycle import wait_for_cleanup

logger = logging.getLogger(__name__)
_PAGE = 128
_READBACK = {"memory_search", "memory_fetch", "load_skill"}
type _Service = MemoryService | EvolutionService

def capture_records(messages: RunMessageSlice, *, end: int) -> tuple[ev.EvolutionRecord, ...]:
    """保留绝对消息/块引用，Memory 与 Skill 读回只保留引用和后续反馈。"""
    records: list[ev.EvolutionRecord] = []
    for ordinal, message in enumerate(messages.messages, messages.start_message_count):
        if ordinal >= end:
            break
        kind = message.metadata.get("context_kind")
        if message.role is Role.SYSTEM or kind in {"before_current_input", "memory"}:
            continue
        occurred_at = datetime.fromtimestamp(message.timestamp, UTC).isoformat()
        for block_index, block in enumerate(message.blocks):
            record_id = f"{messages.source_id}:{messages.run_id}:{ordinal}:{block_index}"
            metadata: dict[str, Any] = {"message_ordinal": ordinal, "block_index": block_index}
            if isinstance(block, TextBlock):
                text, role = block.text, message.role.value
            elif isinstance(block, ToolUseBlock):
                role, text = "assistant", json.dumps(block.input, ensure_ascii=False)
                metadata.update(tool_name=block.name, call_id=block.id, record_kind="tool_call")
                if block.name in _READBACK:
                    metadata.update(evidence_allowed=False, query=block.input)
                    text = ""
                if block.name in {"memory_update", "memory_forget", "memory_fetch"}:
                    item_id = block.input.get("item_id")
                    if isinstance(item_id, str):
                        metadata["memory_item_ids"] = [item_id]
            elif isinstance(block, ToolResultBlock):
                role, text = "tool", block.text
                metadata.update(tool_name=block.name, call_id=block.tool_use_id,
                                is_error=block.is_error, record_kind="tool_result")
                if block.name in _READBACK:
                    metadata["evidence_allowed"] = False
                    text = ""
                if block.name in {
                    "memory_fetch", "memory_search", "memory_remember", "memory_update"
                }:
                    metadata["memory_item_ids"] = _memory_item_ids(block.text)
                artifact = block.metadata.get("artifact")
                if artifact is not None:
                    metadata["artifact"] = artifact
            else:
                continue
            records.append(ev.EvolutionRecord.model_construct(
                ref=record_id, role=role, text=text, occurred_at=occurred_at,
                message_ordinal=ordinal, block_index=block_index, metadata=metadata,
            ))
    return tuple(records)

def _memory_item_ids(content: str) -> list[str]:
    """在工具原始 JSON 边界只提取 ID，读回正文不进入新事实。"""
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, dict):
        return []
    items = payload.get("items", [payload.get("item")])
    if not isinstance(items, list):
        return []
    return [key for item in items if isinstance(item, dict)
            if isinstance(key := item.get("item_id", item.get("id")), str)]

def capture_source(run: RunRecord, *, source_id: str, namespace: str) -> MemoryCaptureSource:
    """捕获从本次 Run 的第一条新消息开始。"""
    start = run.initial_session_message_count
    return MemoryCaptureSource.model_construct(
        lifecycle_source_id=source_id, run_id=run.run_id, session_id=run.session_id,
        namespace=namespace, initial_message_count=start, captured_until=start,
    )

def _bounds(page: RunMessageSlice, through: int | None) -> tuple[int, int | None, str | None]:
    end = page.end_message_count
    if through is not None:
        end = max(page.start_message_count, min(end, through))
    terminal = end if end == page.terminal_message_count else None
    outcome = page.outcome.value if terminal is not None and page.outcome else None
    return end, terminal, outcome

def capture_episode(
    source: MemoryCaptureSource, messages: RunMessageSlice, *, through_count: int | None = None
) -> tuple[MemoryCaptureSource, MemoryEpisode | None]:
    """保留绝对引用，只有捕获到终态水位时才封口。"""
    end, terminal, outcome = _bounds(messages, through_count)
    updated = source.model_copy(update=dict(
        captured_until=end, terminal_message_count=terminal, outcome=outcome,
    ))
    records = tuple(MemoryRecord.model_construct(
        id=r.ref, role=r.role, text=r.text, occurred_at=r.occurred_at,
        source_id=r.ref, metadata=r.metadata,
        source_type=MemorySourceType.TOOL_EVENT if r.metadata.get("record_kind") == "tool_result"
        else MemorySourceType.MESSAGE,
    ) for r in capture_records(messages, end=end))
    if not records:
        return updated, None
    return updated, MemoryEpisode.model_construct(
        namespace=source.namespace, source_type=MemorySourceType.TASK,
        source_id=source.run_id, records=records, metadata=dict(
            lifecycle_source_id=source.lifecycle_source_id, session_id=source.session_id,
            start_message_count=messages.start_message_count,
            end_message_count=end, outcome=outcome,
        ),
    )

class RunCapture:
    """两类服务各从自己的持久水位读取同一份原文。"""

    def __init__(
        self, *, lifecycle_store: LifecycleStore, namespace: str = "project",
        memory_service: MemoryService | None = None,
        evolution_service: EvolutionService | None = None,
        on_memory_capture: Callable[[], None] = lambda: None,
        on_evolution_capture: Callable[[], None] = lambda: None,
    ) -> None:
        """只借用服务和 reader。"""
        self.store, self.namespace = lifecycle_store, namespace
        targets = (memory_service, on_memory_capture), (evolution_service, on_evolution_capture)
        self._targets = [(service, notify) for service, notify in targets if service is not None]
        self._prepared = self._closed = False
        self._requests: dict[str, int] = {}
        self._capture_task: asyncio.Task[None] | None = None
        self._retry: dict[str, RunRecord] = {}
        self._snapshot_errors: list[Exception] | None = None

    async def drain_for_snapshot(self) -> None:
        """排空捕获及底层 IO，失败时保留上一个快照。"""
        errors: list[Exception] = []
        self._snapshot_errors = errors
        try:
            if self._capture_task and (cancelled := await wait_for_cleanup(self._capture_task)):
                raise cancelled
            await self._drain()
            await self.capture_pending()
        finally:
            self._snapshot_errors = None
            for service, _ in self._targets:
                await service.wait_pending_io()
        if errors:
            raise IrisRunPersistenceError("环境保存前的原文捕获失败") from errors[0]

    async def prepare(self) -> None:
        """首次使用时补采之前登记的来源。"""
        if not self._prepared:
            self._prepared = True
            await self.capture_pending()

    async def aclose(self) -> None:
        """排空原文捕获。"""
        if not self._closed:
            self._closed = True
            if self._capture_task:
                await self._capture_task
            await self.capture_pending()

    def _register(
        self, service: _Service, run: RunRecord,
    ) -> MemoryCaptureSource | ev.EvolutionSourceState:
        if isinstance(service, MemoryService):
            return service.store.register_source(capture_source(
                run, source_id=self.store.source_id, namespace=self.namespace,
            ))
        source = ev.EvolutionSource.model_construct(
            lifecycle_source_id=self.store.source_id, run_id=run.run_id, session_id=run.session_id,
        )
        return service.store.register_source(source, run.initial_session_message_count)

    async def register_run(self, run: RunRecord) -> None:
        """第一条提交前登记，对失败或被中断的登记保留重试。"""
        self._retry[run.run_id] = run
        if await self._capture(run):
            self._retry.pop(run.run_id, None)

    def request_capture(self, run_id: str, through_count: int) -> None:
        """合并同一 Run 的原文提示。"""
        self._requests[run_id] = max(self._requests.get(run_id, 0), through_count)
        if self._prepared and not self._closed and not self._capture_task:
            self._capture_task = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        try:
            while self._requests:
                await self._capture(*self._requests.popitem())
        finally:
            self._capture_task = None

    async def capture_pending(self) -> None:
        """补登记并恢复同一 lifecycle 中尚未封口的来源。"""
        for run in tuple(self._retry.values()):
            await self.register_run(run)
        await self._capture()

    def _pending(self, service: _Service) -> list[str]:
        source = self.store.source_id
        if isinstance(service, MemoryService):
            return [s.run_id for s in service.store.list_capture_sources(source, self.namespace)]
        return [s.source.run_id for s in service.store.list_capture_sources(source)]

    async def _capture(
        self, run: RunRecord | str | None = None, through: int | None = None,
    ) -> bool:
        """首次登记、增量通知和重启补采均逐个服务隔离错误。"""
        success = True
        for service, notify in self._targets:
            try:
                io = service.run_async_io
                if isinstance(run, RunRecord):
                    await io(partial(self._register, service, run))
                    continue
                runs = [run] if run else await io(partial(self._pending, service))
                for key in runs:
                    page = partial(self._page, service, key, through)
                    more = True
                    while more:
                        more, committed = await io(page)
                        if committed:
                            notify()
            except Exception as exc:
                success = False
                await self._failed(service, exc, run.run_id if isinstance(run, RunRecord) else run)
        return success

    def _page(self, service: _Service, key: str, through: int | None) -> tuple[bool, bool]:
        run = self.store.load_run(key)
        if run is None:
            return False, False
        state = self._register(service, run)
        if state.terminal_message_count is not None:
            return False, False
        page = self.store.load_run_message_slice(key, state.captured_until, limit=_PAGE)
        if isinstance(service, MemoryService):
            updated, episode = capture_episode(state, page, through_count=through)
            if updated == state:
                return False, False
            if not service.store.commit_capture(
                updated, expected_captured_until=state.captured_until, episode=episode,
            ):
                return True, False
        else:
            end, terminal, outcome = _bounds(page, through)
            if end == state.captured_until and terminal is None:
                return False, False
            updated = service.store.commit_capture(ev.EvolutionCaptureBlock.model_construct(
                source=state.source, initial_message_count=state.initial_message_count,
                start_message_count=page.start_message_count, end_message_count=end,
                terminal_message_count=terminal, outcome=outcome,
                records=capture_records(page, end=end),
            ))
        more = (updated.terminal_message_count is None and len(page.messages) == _PAGE
                and (through is None or updated.captured_until < through))
        return more, True

    async def _failed(self, service: _Service, error: Exception, run_id: str | None) -> None:
        if self._snapshot_errors is not None:
            self._snapshot_errors.append(error)
        logger.warning("原文捕获失败 run=%s", run_id, exc_info=error)
        if isinstance(service, MemoryService):
            result = GenerationResult(
                namespace=self.namespace, stage="capture", status="failed",
                error=str(error), input_ids=(run_id,) if run_id else (),
            )
            try:
                await service.run_async_io(partial(service.store.record_generation_result, result))
            except Exception:
                logger.exception("无法记录记忆捕获失败状态")
