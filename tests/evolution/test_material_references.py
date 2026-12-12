"""唯一消息正文、消费后的局部回收。"""

import json
import sqlite3
from pathlib import Path

import pytest

from iris.evolution.materials import EvolutionMaterialStore
from iris.exceptions import IrisEvolutionError

from .test_materials import _block, _result, _source, body_count
from .test_project_skill import prepare


@pytest.mark.asyncio
async def test_failed_attempts_share_one_original_message(tmp_path: Path) -> None:
    """重复调用失败后只保留一份未消费原文。"""
    service, provider, scope = prepare(tmp_path)
    provider.output = {"body": "", "reason": "无效候选"}
    selected = service.store.read_pending(allowed_sources=scope.allowed_sources).items
    for _ in range(10):
        with pytest.raises(IrisEvolutionError):
            await service.maintain_cycle(scope=scope)
    assert len(provider.requests) == 10
    restarted = EvolutionMaterialStore(tmp_path)
    assert body_count(restarted) == 1
    assert restarted.read_pending(allowed_sources=scope.allowed_sources).items == selected


def test_out_of_order_overlap_keeps_one_row_for_each_message_including_empty(
    tmp_path: Path,
) -> None:
    """空消息也参与连续水位，重叠块不会复制或覆盖已捕获消息。"""
    store = EvolutionMaterialStore(tmp_path)
    source = _source()
    store.register_source(source, 2)
    partial = store.commit_capture(_block(source, 4, 6, terminal=6, empty=(5,)))
    assert partial.captured_until == 2 and partial.terminal_message_count is None
    complete = store.commit_capture(_block(source, 2, 5, empty=(3,)))
    assert complete.captured_until == complete.terminal_message_count == 6
    store.commit_capture(_block(source, 2, 6, terminal=6, empty=(3, 5)))
    with sqlite3.connect(store.path) as database:
        rows = database.execute(
            "SELECT message_ordinal,records_json FROM messages ORDER BY message_ordinal"
        ).fetchall()
    assert [row[0] for row in rows] == [2, 3, 4, 5]
    assert [bool(json.loads(row[1])) for row in rows] == [True, False, True, False]
    pending = store.read_pending(allowed_sources=frozenset({("lifecycle", "run")}))
    assert [item.start_message_count for item in pending.items] == [2, 3, 4, 5]
    assert [bool(item.records) for item in pending.items] == [True, False, True, False]


def test_repeated_consumed_prefix_does_not_resurrect_deleted_messages(tmp_path: Path) -> None:
    """重复捕获不复活已回收前缀，未消费后缀仍完整保留。"""
    store = EvolutionMaterialStore(tmp_path)
    source = _source()
    store.register_source(source, 2)
    store.commit_capture(_block(source, 2, 6, terminal=6))
    allowed = frozenset({("lifecycle", "run")})
    selected = store.read_pending(allowed_sources=allowed, limit=2).items
    store.consume(selected, _result(selected))
    restarted = EvolutionMaterialStore(tmp_path)
    restarted.commit_capture(_block(source, 3, 6, terminal=6))
    with sqlite3.connect(store.path) as database:
        assert database.execute(
            "SELECT message_ordinal FROM messages ORDER BY message_ordinal"
        ).fetchall() == [(4,), (5,)]
    remaining = restarted.read_pending(allowed_sources=allowed)
    assert [item.start_message_count for item in remaining.items] == [4, 5]
    restarted.consume(remaining.items, _result(remaining.items))
    restarted.commit_capture(_block(source, 2, 6, terminal=6))
    with sqlite3.connect(store.path) as database:
        assert database.execute("SELECT count(*) FROM messages").fetchone()[0] == 0
    assert restarted.register_source(source, 2).consumed_until == 6
