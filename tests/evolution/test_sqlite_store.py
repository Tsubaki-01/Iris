"""Evolution 的版本与修订结果持久化。"""

import sqlite3
from pathlib import Path

import pytest

from iris.evolution.materials import EvolutionMaterialStore
from iris.evolution.models import EvolutionResult, HostOrigin, RevisionItem, RevisionTarget
from iris.exceptions import IrisEvolutionError


def test_request_result_survives_settlement(tmp_path: Path) -> None:
    store = EvolutionMaterialStore(tmp_path)
    item = RevisionItem(
        description="原始修订请求",
        targets=(RevisionTarget(kind="config", name="system"),),
        origin=HostOrigin(),
    )
    store.enqueue_revision(item)
    result = EvolutionResult(stage="revision", status="no_change", revision_id=item.id)
    store.settle_revision(item.id, result)
    restarted = EvolutionMaterialStore(tmp_path)
    assert restarted.revision_result(item.id) == result
    with sqlite3.connect(store.path) as database:
        queued = database.execute("SELECT payload,routing_json FROM requests").fetchone()
        assert queued == (None, None)
        latest = database.execute("SELECT latest_step FROM progress").fetchone()[0]
        assert EvolutionResult.model_validate_json(latest) == result


def test_current_schema_is_created_and_reopened(tmp_path: Path) -> None:
    """当前结构版本与重新打开的同一份状态一致。"""
    store = EvolutionMaterialStore(tmp_path)
    with sqlite3.connect(store.path) as database:
        assert database.execute("PRAGMA user_version").fetchone()[0] == 7
        tables = database.execute("SELECT name FROM sqlite_master WHERE type='table'")
        assert {row[0] for row in tables} == {"sources", "messages", "requests", "progress"}
    assert EvolutionMaterialStore(tmp_path).list_pending_sources() == ()


@pytest.mark.parametrize("version", [0, 1, 2, 3, 4, 5, 6, 8])
def test_old_schema_is_rejected_without_rewriting_it(tmp_path: Path, version: int) -> None:
    """旧持久契约明确拒绝，原表和版本都不被自动迁移。"""
    path = tmp_path / ".iris" / "evolution" / "evolution.db"
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as database:
        database.execute("CREATE TABLE old_schema (value TEXT)")
        database.execute("INSERT INTO old_schema VALUES ('preserved')")
        database.execute(f"PRAGMA user_version={version}")
    with pytest.raises(IrisEvolutionError, match="schema 7"):
        EvolutionMaterialStore(tmp_path)
    with sqlite3.connect(path) as database:
        assert database.execute("PRAGMA user_version").fetchone()[0] == version
        assert database.execute("SELECT value FROM old_schema").fetchone()[0] == "preserved"
        assert database.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [
            ("old_schema",)
        ]
