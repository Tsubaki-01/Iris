"""项目经历捕获、学习准入和策略修订队列。"""

import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC
from itertools import islice
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from ..exceptions import IrisEvolutionError
from ..utils.generation_worker import check_generation_cancelled
from ..utils.sqlite import SQLiteFile
from . import models
from .models import EvolutionResult, EvolutionSource, EvolutionSourceState, RevisionItem

_SCHEMA = (
    "CREATE TABLE sources (source_key TEXT PRIMARY KEY, source TEXT NOT NULL, "
    "initial_message_count INTEGER NOT NULL, consumed_until INTEGER NOT NULL, "
    "lifecycle_source_id TEXT NOT NULL, captured_until INTEGER NOT NULL, "
    "observed_terminal INTEGER, observed_outcome TEXT, admitted INTEGER NOT NULL DEFAULT 0)",
    "CREATE INDEX sources_capture ON sources(lifecycle_source_id) WHERE "
    "observed_terminal IS NULL OR captured_until < observed_terminal",
    "CREATE INDEX sources_pending ON sources(source_key) WHERE "
    "captured_until=observed_terminal AND consumed_until < observed_terminal",
    "CREATE TABLE messages (source_key TEXT NOT NULL REFERENCES sources(source_key), "
    "message_ordinal INTEGER NOT NULL, records_json TEXT NOT NULL, has_content INTEGER NOT NULL, "
    "PRIMARY KEY(source_key,message_ordinal))",
    "CREATE INDEX messages_content ON messages(source_key,message_ordinal) WHERE has_content=1",
    "CREATE TABLE requests (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, "
    "payload TEXT, result_json TEXT, routing_json TEXT)",
    "CREATE INDEX requests_pending ON requests(created_at,id) WHERE result_json IS NULL",
    "CREATE TABLE progress (id INTEGER PRIMARY KEY CHECK(id=1), latest_step TEXT NOT NULL)",
    "PRAGMA user_version=7",
)

type _Keys = frozenset[tuple[str, str]]
_RECORDS = TypeAdapter(tuple[models.EvolutionRecord, ...])
_PENDING = ("captured_until=observed_terminal AND consumed_until < observed_terminal "
            "AND source_key IN (SELECT value FROM json_each(?))")

def _key(source: EvolutionSource) -> str:
    return json.dumps((source.lifecycle_source_id, source.run_id), separators=(",", ":"))

def _keys(sources: _Keys) -> str:
    return json.dumps([json.dumps(pair, separators=(",", ":")) for pair in sources])

def _state(row: sqlite3.Row) -> EvolutionSourceState:
    captured = row["captured_until"]
    sealed = row["observed_terminal"] == captured
    return EvolutionSourceState(source=EvolutionSource.model_validate_json(row["source"]),
        initial_message_count=row["initial_message_count"], consumed_until=row["consumed_until"],
        captured_until=captured, terminal_message_count=captured if sealed else None,
        outcome=row["observed_outcome"] if sealed else None)

def _source(db: sqlite3.Connection, key: str) -> EvolutionSourceState:
    return _state(db.execute("SELECT * FROM sources WHERE source_key=?", (key,)).fetchone())

def _readiness(db: sqlite3.Connection) -> models.EvolutionLearningReadiness:
    rows = db.execute(
        "SELECT source, captured_until=observed_terminal, admitted, "
        "EXISTS(SELECT 1 FROM messages m WHERE m.source_key=s.source_key AND has_content=1) "
        "FROM sources s WHERE EXISTS(SELECT 1 FROM messages m WHERE m.source_key=s.source_key) "
        "ORDER BY source_key")
    return models.EvolutionLearningReadiness(tuple(
        models.EvolutionLearningSource(
            EvolutionSource.model_validate_json(source), bool(complete), bool(admitted), bool(has))
        for source, complete, admitted, has in rows))

class _Routing(BaseModel):
    """调度时仅读取来源与目标。"""
    origin: models.ExperienceOrigin | models.HostOrigin
    targets: tuple[models.RevisionTarget, ...]

def _pending(db: sqlite3.Connection, first: str | None = None) -> Iterator[tuple[str, _Routing]]:
    rows = db.execute("SELECT id,routing_json FROM requests WHERE result_json IS NULL "
                      "ORDER BY id IS ? DESC, created_at,id", (first,))
    for identity, routing in rows:
        yield identity, _Routing.model_validate_json(routing)

def _eligible(db: sqlite3.Connection, sources: _Keys, sessions: _Keys,
              targets: _Keys, preferred: str | None = None) -> Iterator[str]:
    for identity, item in _pending(db, preferred):
        if any((target.kind, target.name) not in targets for target in item.targets):
            continue
        if isinstance(item.origin, models.ExperienceOrigin):
            if all((s.lifecycle_source_id, s.run_id) in sources for s in item.origin.sources):
                yield identity
        else:
            session = item.origin.session
            if session is None or (session.lifecycle_source_id, session.session_id) in sessions:
                yield identity

def _enqueue(db: sqlite3.Connection, item: RevisionItem) -> None:
    db.execute("INSERT INTO requests (id,created_at,payload,routing_json) VALUES (?,?,?,?)",
               (item.id, item.created_at.astimezone(UTC).isoformat(timespec="microseconds"),
                item.model_dump_json(), item.model_dump_json(include={"origin", "targets"})))

def _record(db: sqlite3.Connection, step: EvolutionResult) -> None:
    db.execute("INSERT OR REPLACE INTO progress VALUES (1,?)", (step.model_dump_json(),))

class EvolutionMaterialStore(SQLiteFile):
    """管理项目 SQLite；运行资格和项目锁由宿主拥有。"""

    def __init__(self, workspace_root: Path) -> None:
        """绑定项目的经历数据库。"""
        self.root = workspace_root.resolve() / ".iris" / "evolution"
        super().__init__(self.root / "evolution.db", IrisEvolutionError)
        with self._connection(write=True) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if not version and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
                for statement in _SCHEMA:
                    db.execute(statement)
            elif version != 7:
                raise IrisEvolutionError("Evolution 数据库要求 schema 7", version=version)

    def register_source(self, source: EvolutionSource,
                        initial_message_count: int) -> EvolutionSourceState:
        """重复登记不重置进度。"""
        key, start = _key(source), initial_message_count
        with self._connection(write=True) as db:
            db.execute("INSERT OR IGNORE INTO sources (source_key,source,initial_message_count,"
                       "consumed_until,lifecycle_source_id,captured_until) VALUES (?,?,?,?,?,?)",
                       (key, source.model_dump_json(), start, start, source.lifecycle_source_id,
                        start))
            return _source(db, key)

    def list_capture_sources(self, lifecycle_source_id: str) -> tuple[EvolutionSourceState, ...]:
        """列出同一 reader 尚未连续封源的来源。"""
        with self._connection() as db:
            rows = db.execute("SELECT * FROM sources WHERE lifecycle_source_id=? AND "
                              "(observed_terminal IS NULL OR captured_until < observed_terminal) "
                              "ORDER BY source_key", (lifecycle_source_id,))
            return tuple(_state(row) for row in rows)

    def commit_capture(self, block: models.EvolutionCaptureBlock) -> EvolutionSourceState:
        """按消息去重，允许乱序到达，仅推进连续水位。"""
        key = _key(block.source)
        grouped: dict[int, list[models.EvolutionRecord]] = {}
        for record in block.records:
            grouped.setdefault(record.message_ordinal, []).append(record)
        with self._connection(write=True) as db:
            current = _source(db, key)
            start = max(block.start_message_count, current.consumed_until)
            for ordinal in range(start, block.end_message_count):
                records = grouped.get(ordinal, [])
                body = json.dumps([r.model_dump(mode="json") for r in records], allow_nan=False)
                db.execute("INSERT OR IGNORE INTO messages VALUES (?,?,?,?)",
                           (key, ordinal, body, any(r.text.strip() for r in records)))
            position = current.captured_until
            for (ordinal,) in db.execute(
                "SELECT message_ordinal FROM messages WHERE source_key=? AND message_ordinal>=? "
                "ORDER BY message_ordinal", (key, position)):
                if ordinal != position:
                    break
                position += 1
            db.execute("UPDATE sources SET captured_until=?, "
                       "observed_outcome=CASE WHEN ? IS NULL THEN observed_outcome ELSE ? END, "
                       "observed_terminal=coalesce(?, observed_terminal) WHERE source_key=?",
                       (position, block.terminal_message_count, block.outcome,
                        block.terminal_message_count, key))
            return _source(db, key)

    def read_learning_readiness(self) -> models.EvolutionLearningReadiness:
        """读取就绪来源，不加载正文。"""
        with self._connection() as db:
            return _readiness(db)

    def admit_learning_sources(self, *, allowed_sources: _Keys,
                               threshold: int) -> models.EvolutionLearningReadiness:
        """达到阈值后同事务准入全部合格新来源。"""
        with self._connection(write=True) as db:
            ready = _readiness(db)
            keys = [(_key(item.source),) for item in ready.sources
                    if item.complete and item.has_content and not item.admitted
                    and (item.source.lifecycle_source_id, item.source.run_id) in allowed_sources]
            if len(keys) < threshold:
                return ready
            db.executemany("UPDATE sources SET admitted=1 WHERE source_key=?", keys)
            return _readiness(db)

    def list_pending_sources(self) -> tuple[EvolutionSource, ...]:
        """合并已封源未消费材料与待处理经历问题的来源。"""
        with self._connection() as db:
            rows = db.execute("SELECT source FROM sources WHERE captured_until=observed_terminal "
                              "AND consumed_until < observed_terminal ORDER BY source_key")
            sources = dict.fromkeys(EvolutionSource.model_validate_json(row[0]) for row in rows)
            for _, item in _pending(db):
                if isinstance(item.origin, models.ExperienceOrigin):
                    sources.update(dict.fromkeys(item.origin.sources))
            return tuple(sources)

    def list_pending_sessions(self) -> tuple[models.EvolutionSession, ...]:
        """列出未结算宿主请求的会话。"""
        with self._connection() as db:
            return tuple(dict.fromkeys(item.origin.session for _, item in _pending(db)
                if isinstance(item.origin, models.HostOrigin) and item.origin.session is not None))

    def enqueue_revision(self, item: RevisionItem) -> None:
        """登记待处理修订。"""
        with self._connection(write=True) as db:
            _enqueue(db, item)

    def read_pending_revisions(
        self, *, allowed_sources: _Keys, allowed_sessions: _Keys, allowed_targets: _Keys,
        limit: int = 1, requested_revision_id: str | None = None,
    ) -> tuple[RevisionItem, ...]:
        """优先处理显式请求，在资格过滤后限制数量。"""
        with self._connection() as db:
            ids = _eligible(db, allowed_sources, allowed_sessions, allowed_targets,
                            requested_revision_id)
            return tuple(RevisionItem.model_validate_json(
                db.execute("SELECT payload FROM requests WHERE id=?", (key,)).fetchone()[0])
                for key in islice(ids, limit))

    def has_pending_revisions(self, *, allowed_sources: _Keys, allowed_sessions: _Keys,
                              allowed_targets: _Keys) -> bool:
        """仅查询调度信息。"""
        with self._connection() as db:
            ids = _eligible(db, allowed_sources, allowed_sessions, allowed_targets)
            return next(ids, None) is not None

    def settle_revision(self, item_id: str, step: EvolutionResult) -> None:
        """以结果替换已完成的请求正文，同时记录进度。"""
        with self._connection(write=True) as db:
            db.execute("UPDATE requests SET payload=NULL,routing_json=NULL,result_json=? "
                       "WHERE id=?", (step.model_dump_json(), item_id))
            _record(db, step)

    def revision_result(self, item_id: str) -> EvolutionResult | None:
        """按请求查询跨进程可见的结算结果。"""
        with self._connection() as db:
            row = db.execute("SELECT result_json FROM requests WHERE id=?", (item_id,)).fetchone()
            return EvolutionResult.model_validate_json(row[0]) if row and row[0] else None

    def has_pending_materials(self, *, allowed_sources: _Keys) -> bool:
        """查询是否有完整待消费来源。"""
        with self._connection() as db:
            rows = db.execute(f"SELECT 1 FROM sources WHERE {_PENDING}", (_keys(allowed_sources),))
            return rows.fetchone() is not None

    def read_pending(self, *, allowed_sources: _Keys, limit: int = 128) -> models.PendingMaterials:
        """按合格来源读取有界完整消息批次。"""
        with self._connection() as db:
            rows = db.execute(
                "SELECT source,message_ordinal,records_json FROM sources JOIN messages "
                f"USING(source_key) WHERE {_PENDING} ORDER BY source_key,message_ordinal LIMIT ?",
                (_keys(allowed_sources), limit + 1))
            items: list[models.EvolutionMaterial] = []
            for source, ordinal, payload in rows:
                check_generation_cancelled()
                if len(items) == limit:
                    return models.PendingMaterials(tuple(items), True)
                items.append(models.EvolutionMaterial.model_construct(
                    source=EvolutionSource.model_validate_json(source),
                    start_message_count=ordinal, end_message_count=ordinal + 1,
                    records=_RECORDS.validate_json(payload)))
            return models.PendingMaterials(tuple(items), False)

    def consume(self, selected: tuple[models.EvolutionMaterial, ...], step: EvolutionResult,
                *, issue: RevisionItem | None = None) -> None:
        """原子推进水位、移出已消费消息、入队问题并记录最近进度。"""
        with self._connection(write=True) as db:
            for item in selected:
                key = _key(item.source)
                updated = db.execute("UPDATE sources SET consumed_until=? WHERE source_key=? "
                                     "AND consumed_until=? AND captured_until>=?",
                                     (item.end_message_count, key, item.start_message_count,
                                      item.end_message_count))
                if not updated.rowcount:
                    raise IrisEvolutionError("项目材料消费范围不连续", run_id=item.source.run_id)
                db.execute("DELETE FROM messages WHERE source_key=? AND message_ordinal<?",
                           (key, item.end_message_count))
            if issue is not None:
                _enqueue(db, issue)
            _record(db, step)

    def record_step(self, step: EvolutionResult) -> None:
        """失败与冲突只记录最近结果。"""
        with self._connection(write=True) as db:
            _record(db, step)
