"""进程内有界回放与分订阅者的实时投递。"""

from __future__ import annotations

import asyncio
import threading
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import NamedTuple

from ..exceptions import IrisRunStateError
from ..harness.streaming import LiveFact, LivePublisher
from . import models as m
from .projection import _PartialKey, project_live_fact

type _ScopeKey = tuple[m.LiveScope, str]

class _StoredEnvelope(NamedTuple):
    """回放保留原始事件，实时投递才使用合并键。"""
    envelope: m.LiveEnvelope
    key: _PartialKey | None

class LiveSubscription(AsyncIterator[m.LiveStreamItem]):
    """先消费订阅时捕获的回放，再消费有界实时队列。"""

    def __init__(
        self, *, broker: LiveStreamBroker, scope: m.LiveScope, scope_id: str,
        capacity: int, last_delivered_sequence: int,
    ) -> None:
        self._broker, self._scope = broker, (scope, scope_id)
        self._capacity, self._last = capacity, last_delivered_sequence
        self._replay: deque[m.LiveStreamItem] = deque()
        self._pending: OrderedDict[int | _PartialKey, m.LiveEnvelope] = OrderedDict()
        self._ready, self._closed = asyncio.Event(), False

    @property
    def _data_count(self) -> int:
        return len(self._pending)

    async def __anext__(self) -> m.LiveStreamItem:
        """按回放、实时、终态的顺序交付。"""
        self._broker._ensure_loop()
        while not (self._replay or self._pending or self._closed):
            self._ready.clear()
            await self._ready.wait()
        if self._replay:
            return self._replay.popleft()
        if self._closed:
            raise StopAsyncIteration
        _, item = self._pending.popitem(last=False)
        self._last = item.live_sequence
        return item

    async def aclose(self) -> None:
        """撤销订阅并丢弃尚未交付的事件。"""
        self._broker._ensure_loop()
        self._pending.clear()
        self._replay.clear()
        self._closed = True
        self._ready.set()
        self._broker._detach(self)

    def _finish(self, reason: m.SubscriptionTerminalReason, message: str) -> None:
        self._closed = True
        self._replay.extend(self._pending.values())
        self._pending.clear()
        self._replay.append(m.SubscriptionTerminal(reason=reason, message=message))
        self._ready.set()

    def _gap(self, reason: m.ReplayGapReason, cursor: m.LiveCursor) -> None:
        self._replay.append(m.ReplayGap(
            reason=reason, requested_cursor=cursor, current_epoch=self._broker._epoch
        ))

    def _offer(self, stored: _StoredEnvelope) -> None:
        item, key = stored
        # 同键更新移至队尾，使剩余事件仍按序号递增。
        if key is not None:
            self._pending.pop(key, None)
            if self._data_count >= self._capacity:
                return
        elif self._data_count >= self._capacity:
            partial = next((k for k in self._pending if isinstance(k, tuple)), None)
            if partial is None:
                self._pending.clear()
                self._gap("slow_consumer", m.LiveCursor.model_construct(
                    stream_epoch=self._broker._epoch, scope=self._scope[0],
                    scope_id=self._scope[1], after_live_sequence=self._last,
                ))
                self._finish("slow_consumer",
                             "Live subscription 因消费过慢已关闭，请执行 durable sync")
                self._broker._detach(self)
                return
            del self._pending[partial]
        self._pending[item.live_sequence if key is None else key] = item
        self._ready.set()

class LiveStreamBroker(LivePublisher):
    """在绑定的事件循环中分配序号、保留回放并同步发布。"""

    def __init__(
        self, *, replay_capacity_per_scope: int, subscription_capacity: int,
        max_replay_scopes: int = 256,
    ) -> None:
        for name, value in (("replay_capacity_per_scope", replay_capacity_per_scope),
                            ("subscription_capacity", subscription_capacity),
                            ("max_replay_scopes", max_replay_scopes)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须是正整数")
        self._replay_capacity = replay_capacity_per_scope
        self._capacity, self._max_scopes = subscription_capacity, max_replay_scopes
        self._epoch = uuid.uuid4().hex
        self._sequences: dict[_ScopeKey, int] = {}
        self._rings: OrderedDict[_ScopeKey, deque[_StoredEnvelope]] = OrderedDict()
        self._sequence_floor = 0
        self._subscriptions: dict[_ScopeKey, set[LiveSubscription]] = {}
        self._closed = False
        self._owner: tuple[asyncio.AbstractEventLoop, int] | None = None
        with suppress(RuntimeError):
            self._owner = (asyncio.get_running_loop(), threading.get_ident())

    def publish(self, fact: LiveFact) -> None:
        """同步发布到事件关联的各个范围。"""
        self._ensure_loop(require_open=True)
        for event in project_live_fact(fact):
            key = (event.scope, event.scope_id)
            sequence = self._sequences.get(key, self._sequence_floor) + 1
            self._sequences[key] = sequence
            envelope = m.LiveEnvelope.model_construct(
                stream_epoch=self._epoch, scope=event.scope, scope_id=event.scope_id,
                live_sequence=sequence, kind=event.kind, run_id=event.run_id,
                session_id=event.session_id, activation_id=event.activation_id,
                durable_sequence=event.durable_sequence, lineage=event.lineage,
                payload=event.payload,
            )
            stored = _StoredEnvelope(envelope, event.coalescing_key)
            if key not in self._rings:
                self._rings[key] = deque(maxlen=self._replay_capacity)
            self._rings[key].append(stored)
            self._rings.move_to_end(key)
            if len(self._rings) > self._max_scopes:
                evicted, _ = self._rings.popitem(last=False)
                self._release_sequence(evicted)
            for subscription in tuple(self._subscriptions.get(key, ())):
                subscription._offer(stored)

    def subscribe(self, request: m.LiveSubscriptionRequest) -> LiveSubscription:
        """同一轮事件循环内捕获回放与后续投递的分界。"""
        self._ensure_loop(require_open=True)
        key = request.scope, request.scope_id
        if ring := self._rings.get(key):
            self._rings.move_to_end(key)
        high = self._sequences.get(key, 0)
        sub = LiveSubscription(broker=self, scope=request.scope, scope_id=request.scope_id,
                               capacity=self._capacity, last_delivered_sequence=high)
        if (cursor := request.cursor) is not None:
            after = cursor.after_live_sequence
            if cursor.stream_epoch != self._epoch:
                sub._gap("epoch_changed", cursor)
            elif after > high or key not in self._sequences:
                sub._gap("unknown_cursor", cursor)
            elif not ring or after < ring[0].envelope.live_sequence - 1:
                sub._last = after
                sub._gap("cursor_expired" if ring else "unknown_cursor", cursor)
            else:
                # 慢订阅终止前也会完整交付回放，缺口只从 high 之后开始。
                sub._replay.extend(e for e, _ in ring if e.live_sequence > after)
        self._subscriptions.setdefault(key, set()).add(sub)
        return sub

    def current_epoch(self) -> str:
        """返回当前进程内的回放代号。"""
        self._ensure_loop()
        return self._epoch

    def close(self) -> None:
        """停止发布，每个活跃订阅在排空后收到一次终态。"""
        self._ensure_loop()
        self._closed = True
        for group in self._subscriptions.values():
            for sub in group:
                sub._finish("broker_closed", "Live stream broker 已关闭")
        self._subscriptions.clear()
        self._rings.clear()
        self._sequences.clear()

    def _detach(self, sub: LiveSubscription) -> None:
        if group := self._subscriptions.get(sub._scope):
            group.discard(sub)
            if not group:
                del self._subscriptions[sub._scope]
                self._release_sequence(sub._scope)

    def _release_sequence(self, key: _ScopeKey) -> None:
        if key not in self._rings and key not in self._subscriptions:
            # 重建已淘汰的范围时留下缺口，旧游标可以检测回放过期。
            if (sequence := self._sequences.pop(key, None)) is not None:
                self._sequence_floor = max(self._sequence_floor, sequence + 1)

    def _ensure_loop(self, *, require_open: bool = False) -> None:
        try:
            owner = asyncio.get_running_loop(), threading.get_ident()
        except RuntimeError as exc:
            raise IrisRunStateError("LiveStreamBroker 操作必须发生在绑定 event loop 内") from exc
        if self._owner is None:
            self._owner = owner
        elif self._owner != owner:
            raise IrisRunStateError("LiveStreamBroker 不支持跨 event loop/thread 调用")
        if require_open and self._closed:
            raise IrisRunStateError("LiveStreamBroker 已关闭")

__all__ = ["LiveStreamBroker", "LiveSubscription"]
