"""SQLite 记忆存储，按事务维护正文、索引、版本与生成游标。"""

import json
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..exceptions import IrisMemoryError
from ..utils.sqlite import SQLiteFile
from . import generation_models as gen
from . import models as m
from ._query import make_snippet, prepare_fts_query, tokenize_text

_SCHEMA = """
CREATE TABLE memory_schema (key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT INTO memory_schema VALUES ('schema_version','8');
CREATE TABLE memory_items (
    id TEXT PRIMARY KEY, namespace TEXT NOT NULL, category TEXT NOT NULL, kind TEXT NOT NULL,
    text TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    payload TEXT NOT NULL);
CREATE INDEX memory_items_latest ON memory_items(namespace,status,updated_at DESC,id DESC);
CREATE VIRTUAL TABLE memory_items_fts USING fts5(
    item_id UNINDEXED,text,tokenize='unicode61 remove_diacritics 0');
CREATE TABLE memory_namespace_state (
    namespace TEXT PRIMARY KEY, item_revision INTEGER NOT NULL, projection_revision INTEGER);
CREATE TABLE memory_capture_sources (
    lifecycle_source_id TEXT NOT NULL, run_id TEXT NOT NULL, namespace TEXT NOT NULL,
    captured_until INTEGER NOT NULL, terminal_message_count INTEGER, payload TEXT NOT NULL,
    admitted INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(lifecycle_source_id,run_id,namespace));
CREATE TABLE memory_episodes (
    id TEXT PRIMARY KEY, namespace TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL,
    lifecycle_source_id TEXT, run_id TEXT, session_id TEXT, has_content INTEGER NOT NULL,
    record_index INTEGER NOT NULL DEFAULT 0, text_offset INTEGER NOT NULL DEFAULT 0,
    flushed INTEGER NOT NULL DEFAULT 0);
CREATE INDEX memory_learning ON memory_episodes(namespace,lifecycle_source_id,run_id)
    WHERE flushed=0;
CREATE TABLE memory_observations (
    id TEXT PRIMARY KEY, namespace TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', item_id TEXT, reason TEXT NOT NULL DEFAULT '');
CREATE INDEX memory_pending ON memory_observations(namespace,status,created_at,id);
CREATE TABLE memory_generation_results (
    namespace TEXT NOT NULL, stage TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY(namespace,stage))
"""

# 自动维护先按来源筛选再取批次。显式 SDK 材料没有 Run，可直接处理。
_JOIN = " LEFT JOIN memory_capture_sources s USING(namespace,lifecycle_source_id,run_id) "
_COMPLETE = "s.terminal_message_count IS NOT NULL AND s.captured_until>=s.terminal_message_count"
_ELIGIBLE = f"""e.lifecycle_source_id IS NULL OR ({_COMPLETE}
    AND json_array(e.lifecycle_source_id,e.run_id) IN (SELECT value FROM json_each(:scope)))"""
_EPISODES = f"FROM memory_episodes e {_JOIN} WHERE e.namespace=:ns AND e.flushed=0"
_EVIDENCE = """FROM memory_observations o, json_each(o.payload,'$.evidence') ref
    JOIN memory_episodes e ON e.id=ref.value->>'source_id' AND e.namespace=o.namespace"""
_OBSERVATIONS = "FROM memory_observations o WHERE o.namespace=:ns AND o.status='pending'"
type _Scope = frozenset[tuple[str, str]] | None

def _pending(ns: str, allowed: _Scope, *, episodes: bool = False) -> tuple[str, dict[str, Any]]:
    sql = _EPISODES if episodes else _OBSERVATIONS
    params: dict[str, Any] = {"ns": ns}
    if allowed is not None:
        params["scope"] = json.dumps(tuple(allowed), ensure_ascii=False)
        if episodes:
            sql += f" AND ({_ELIGIBLE})"
        else:
            sql += f""" AND NOT EXISTS (SELECT 1 FROM json_each(o.payload,'$.evidence') ref
                JOIN memory_episodes e ON e.id=ref.value->>'source_id' {_JOIN}
                WHERE NOT ({_ELIGIBLE}))"""
    return sql, params

def _dump(model: BaseModel) -> str:
    try:
        return json.dumps(model.model_dump(), ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise IrisMemoryError("Memory 数据必须可 JSON 序列化") from exc

def _limit(limit: int) -> int:
    if not 1 <= limit <= 100:
        raise IrisMemoryError("limit 必须在 1 到 100 之间", limit=limit)
    return limit

def _filters(namespaces: Sequence[str], categories: Sequence[m.MemoryCategory] | None,
             kinds: Sequence[m.MemoryItemKind] | None, include_deleted: bool = False,
             ) -> tuple[str, list[str]]:
    sql = "i.namespace IN (SELECT value FROM json_each(?))"
    params = [json.dumps(namespaces)]
    if not include_deleted:
        sql += " AND i.status='active'"
    for column, values in (("category", categories), ("kind", kinds)):
        if values:
            sql += f" AND i.{column} IN (SELECT value FROM json_each(?))"
            params.append(json.dumps(values))
    return sql, params

def _state(db: sqlite3.Connection, namespace: str) -> m.MemoryNamespaceState:
    row = db.execute("SELECT * FROM memory_namespace_state WHERE namespace=?", (namespace,))
    return m.MemoryNamespaceState(*next(row, (namespace,)))

def _snapshot(db: sqlite3.Connection, namespace: str) -> m.MemoryNamespaceSnapshot:
    rows = db.execute("""SELECT payload FROM memory_items WHERE namespace=? AND status='active'
                         ORDER BY category,kind,created_at,id""", (namespace,))
    return m.MemoryNamespaceSnapshot(_state(db, namespace),
                                     tuple(m.MemoryItem.model_validate_json(r[0]) for r in rows))

def _record(db: sqlite3.Connection, result: gen.GenerationResult) -> None:
    db.execute("INSERT OR REPLACE INTO memory_generation_results VALUES (?,?,?)",
               (result.namespace, result.stage, result.model_dump_json()))

def _insert_episode(db: sqlite3.Connection, episode: m.MemoryEpisode) -> None:
    db.execute("""INSERT INTO memory_episodes
        (id,namespace,payload,created_at,lifecycle_source_id,run_id,session_id,has_content)
        VALUES (?,?,?,?,?,?,?,?)""",
        (episode.id, episode.namespace, _dump(episode), episode.created_at,
         episode.metadata.get("lifecycle_source_id"), episode.source_id,
         episode.metadata.get("session_id"), m.has_remaining_content(episode)))

def _advance(db: sqlite3.Connection, namespace: str) -> None:
    db.execute("""INSERT INTO memory_namespace_state VALUES (?,1,NULL)
                  ON CONFLICT(namespace) DO UPDATE SET item_revision=item_revision+1""",
               (namespace,))

class SQLiteMemoryStore(SQLiteFile):
    """使用独立短事务的本地记忆库。"""

    def __init__(self, path: str | Path) -> None:
        super().__init__(Path(path), IrisMemoryError)
        self.initialize_schema()

    def initialize_schema(self) -> None:
        """初始化空库并拒绝不符合版本的数据库。"""
        with self._connection(write=True) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not tables:
                for statement in _SCHEMA.split(";"):
                    db.execute(statement)
            elif "memory_schema" not in tables or not db.execute(
                "SELECT 1 FROM memory_schema WHERE key='schema_version' AND value='8'"
            ).fetchone():
                raise IrisMemoryError("SQLite memory 要求版本 8", path=str(self.path))

    def read_namespace_state(self, namespace: str) -> m.MemoryNamespaceState:
        """读取知识和镜像版本。"""
        with self._connection() as db:
            return _state(db, namespace)

    def read_namespace_snapshot(self, namespace: str) -> m.MemoryNamespaceSnapshot:
        """读取同一版本下的全部有效知识。"""
        with self._connection() as db:
            return _snapshot(db, namespace)

    def publish_projection(
        self, namespace: str, publish: Callable[[m.MemoryNamespaceSnapshot], None]
    ) -> m.MemoryNamespaceState:
        """串行发布镜像，所有正文写入成功后推进版本。"""
        with self._connection(write=True) as db:
            snapshot = _snapshot(db, namespace)
            publish(snapshot)
            revision = snapshot.state.item_revision
            db.execute("INSERT OR REPLACE INTO memory_namespace_state VALUES (?,?,?)",
                       (namespace, revision, revision))
            return m.MemoryNamespaceState(namespace, revision, revision)

    def publish_overview[T](
        self, namespace: str, publish: Callable[[m.MemoryNamespaceState], T]
    ) -> T:
        """在短事务内比较版本并发布概览。"""
        with self._connection(write=True) as db:
            return publish(_state(db, namespace))

    def _refresh_fts_row(self, db: sqlite3.Connection, item: m.MemoryItem) -> None:
        db.execute("DELETE FROM memory_items_fts WHERE item_id=?", (item.id,))
        db.execute("INSERT INTO memory_items_fts VALUES (?,?)",
                   (item.id, " ".join(tokenize_text(item.text))))

    def rebuild_index(self) -> None:
        """从知识正文重建词法索引。"""
        with self._connection(write=True) as db:
            db.execute("DELETE FROM memory_items_fts")
            rows = db.execute("SELECT id,text FROM memory_items")
            db.executemany("INSERT INTO memory_items_fts VALUES (?,?)",
                           ((key, " ".join(tokenize_text(text))) for key, text in rows))

    def _save(self, db: sqlite3.Connection, item: m.MemoryItem,
              previous: m.MemoryItem | None = None) -> None:
        for ref in set(item.evidence).difference(previous.evidence if previous else ()):
            if not db.execute("""SELECT 1 FROM memory_episodes e, json_each(e.payload,'$.records') r
                WHERE e.namespace=? AND e.id=? AND r.value->>'id'=? AND length(r.value->>'text')>=?
                """, (item.namespace, ref.source_id, ref.record_id, ref.end)).fetchone():
                raise IrisMemoryError("经历证据不存在或范围无效", source_id=ref.source_id)
        verb = "INSERT" if previous is None else "REPLACE"
        db.execute(f"{verb} INTO memory_items VALUES (?,?,?,?,?,?,?,?,?)",
                   (item.id, item.namespace, item.category, item.kind, item.text, item.status,
                    item.created_at, item.updated_at, _dump(item)))
        self._refresh_fts_row(db, item)

    def add_item(self, item: m.MemoryItem) -> m.MemoryItem:
        """新增正式知识，同步索引和版本。"""
        with self._connection(write=True) as db:
            self._save(db, item)
            _advance(db, item.namespace)
            return item

    def _fetch_item(self, db: sqlite3.Connection, item_id: str,
                    namespaces: Sequence[str]) -> m.MemoryItem | None:
        row = db.execute("""SELECT payload FROM memory_items WHERE id=? AND status='active'
                            AND namespace IN (SELECT value FROM json_each(?))""",
                         (item_id, json.dumps(namespaces))).fetchone()
        return m.MemoryItem.model_validate_json(row[0]) if row else None

    def get_item(self, item_id: str, namespaces: Sequence[str]) -> m.MemoryItem | None:
        """在可读范围中按 ID 查找有效知识。"""
        with self._connection() as db:
            return self._fetch_item(db, item_id, namespaces)

    def update_item(self, item_id: str, namespace: str, patch: m.MemoryItemPatch) -> m.MemoryItem:
        """更新实际变化的字段，正文更正时清除未沿用的证据。"""
        with self._connection(write=True) as db:
            item = self._fetch_item(db, item_id, [namespace])
            if item is None:
                raise IrisMemoryError("记忆条目不存在", item_id=item_id)
            changes = {k: getattr(patch, k) for k in patch.model_fields_set}
            fields = patch.model_fields_set & m.MemoryItemPatch.model_fields.keys()
            if all(getattr(item, k) == changes[k] for k in fields):
                return item
            if patch.text is not None and patch.text != item.text:
                changes.setdefault("evidence", ())
            updated = item.model_copy(update={**changes, "updated_at": m._now_iso()})
            self._save(db, updated, item)
            _advance(db, namespace)
            return updated

    def delete_item(self, item_id: str, namespace: str) -> bool:
        """软删除有效条目，重复删除不推进版本。"""
        with self._connection(write=True) as db:
            item = self._fetch_item(db, item_id, [namespace])
            if not item:
                return False
            now = m._now_iso()
            self._save(db, item.model_copy(update={
                "status": m.MemoryItemStatus.DELETED, "updated_at": now, "deleted_at": now}), item)
            _advance(db, namespace)
            return True

    def list_items(
        self, namespaces: Sequence[str], *, limit: int | None = 50, include_deleted: bool = False,
        categories: Sequence[m.MemoryCategory] | None = None,
        kinds: Sequence[m.MemoryItemKind] | None = None,
    ) -> list[m.MemoryItem]:
        """在排序和分页前限定范围。"""
        where, params = _filters(namespaces, categories, kinds, include_deleted)
        with self._connection() as db:
            rows = db.execute(f"""SELECT payload FROM memory_items i WHERE {where}
                                  ORDER BY updated_at DESC,id DESC LIMIT ?""",
                              (*params, -1 if limit is None else _limit(limit)))
            return [m.MemoryItem.model_validate_json(row[0]) for row in rows]

    def search(
        self, query: m.MemorySearchQuery, namespaces: Sequence[str]
    ) -> m.MemorySearchResponse:
        """按 FTS 相关度返回原文片段，多取一行判断后续候选。"""
        terms = tokenize_text(query.query)
        if not terms or not namespaces:
            return m.MemorySearchResponse((), False)
        where, params = _filters(namespaces, query.categories, query.kinds)
        fts = prepare_fts_query(terms, query.required_terms)
        with self._connection() as db:
            rows = db.execute(f"""SELECT i.payload FROM memory_items_fts f
                JOIN memory_items i ON i.id=f.item_id WHERE memory_items_fts MATCH ? AND {where}
                ORDER BY bm25(memory_items_fts),i.updated_at DESC,i.id DESC LIMIT ?""",
                (fts, *params, query.limit + 1)).fetchall()
        hits = []
        keys = frozenset(terms)
        for row in rows[: query.limit]:
            item = m.MemoryItem.model_validate_json(row[0])
            hits.append(m.MemorySearchHit(item.id, item.namespace, item.category, item.kind,
                                        *make_snippet(item.text, keys)))
        return m.MemorySearchResponse(tuple(hits), len(rows) > query.limit)

    def register_source(self, source: gen.MemoryCaptureSource) -> gen.MemoryCaptureSource:
        """重复登记保留已有水位。"""
        key = source.lifecycle_source_id, source.run_id, source.namespace
        with self._connection(write=True) as db:
            db.execute("INSERT OR IGNORE INTO memory_capture_sources VALUES (?,?,?,?,?,?,0)",
                       (*key, source.captured_until, source.terminal_message_count,
                        source.model_dump_json()))
            row = db.execute("""SELECT payload FROM memory_capture_sources
                WHERE lifecycle_source_id=? AND run_id=? AND namespace=?""", key).fetchone()
            return gen.MemoryCaptureSource.model_validate_json(row[0])

    def list_capture_sources(self, lifecycle_source_id: str,
                             namespace: str) -> list[gen.MemoryCaptureSource]:
        """读取尚未封口的 Run。"""
        with self._connection() as db:
            rows = db.execute(f"""SELECT payload FROM memory_capture_sources s
                WHERE lifecycle_source_id=? AND namespace=? AND NOT ({_COMPLETE})""",
                (lifecycle_source_id, namespace))
            return [gen.MemoryCaptureSource.model_validate_json(r[0]) for r in rows]

    def commit_capture(self, source: gen.MemoryCaptureSource, *, expected_captured_until: int,
                       episode: m.MemoryEpisode | None) -> bool:
        """按水位原子追加原文并更新封口状态。"""
        if source.captured_until < expected_captured_until:
            raise IrisMemoryError("记忆捕获水位不能倒退", run_id=source.run_id)
        with self._connection(write=True) as db:
            changed = db.execute("""UPDATE memory_capture_sources SET
                captured_until=?,terminal_message_count=?,payload=? WHERE lifecycle_source_id=?
                AND run_id=? AND namespace=? AND captured_until=?""",
                (source.captured_until, source.terminal_message_count, source.model_dump_json(),
                 source.lifecycle_source_id, source.run_id, source.namespace,
                 expected_captured_until))
            if not changed.rowcount:
                return False
            if episode is not None:
                if source.namespace != episode.namespace:
                    raise IrisMemoryError("捕获材料 namespace 不匹配")
                _insert_episode(db, episode)
            return True

    def list_pending_sources(self, namespace: str) -> tuple[gen.MemorySource, ...]:
        """列出未消费的原文与观察所关联的全部 Run。"""
        with self._connection() as db:
            fields = "SELECT e.lifecycle_source_id,e.run_id,e.session_id "
            rows = db.execute(f"""{fields} {_EPISODES} AND e.lifecycle_source_id IS NOT NULL
                UNION {fields} {_EVIDENCE} WHERE o.namespace=:ns AND o.status='pending'
                AND e.lifecycle_source_id IS NOT NULL ORDER BY 1,2""", {"ns": namespace})
            return tuple(gen.MemorySource(*r) for r in rows)

    def _readiness(self, db: sqlite3.Connection, namespace: str) -> gen.MemoryLearningReadiness:
        state = _state(db, namespace)
        rows = db.execute(f"""SELECT e.lifecycle_source_id,e.run_id,min(e.session_id),
            {_COMPLETE},s.admitted,max(e.has_content) {_EPISODES}
            GROUP BY e.lifecycle_source_id,e.run_id ORDER BY 1,2""", {"ns": namespace})
        sources = []
        unsourced = False
        for host, run, session, complete, admitted, content in rows:
            if host is None:
                unsourced = True
            else:
                sources.append(gen.MemoryLearningSource(gen.MemorySource(host, run, session),
                    bool(complete), bool(admitted), bool(content)))
        pending = db.execute(f"SELECT 1 {_OBSERVATIONS} LIMIT 1", {"ns": namespace}).fetchone()
        return gen.MemoryLearningReadiness(tuple(sources), unsourced, state.item_revision,
                                           state.projection_revision, bool(pending))

    def read_learning_readiness(self, namespace: str) -> gen.MemoryLearningReadiness:
        """只读短列，按 Run 汇总待学习原文。"""
        with self._connection() as db:
            return self._readiness(db, namespace)

    def admit_learning_sources(self, namespace: str, *,
                               allowed_sources: frozenset[tuple[str, str]],
                               threshold: int) -> gen.MemoryLearningReadiness:
        """在单次写事务内确认门槛并准入全部合格新 Run。"""
        with self._connection(write=True) as db:
            readiness = self._readiness(db, namespace)
            candidates = {(r.source.lifecycle_source_id, r.source.run_id) for r in readiness.sources
                          if r.complete and r.has_content and not r.admitted} & allowed_sources
            if len(candidates) < threshold:
                return readiness
            db.executemany("""UPDATE memory_capture_sources SET admitted=1 WHERE namespace=?
                AND lifecycle_source_id=? AND run_id=?""",
                [(namespace, *key) for key in candidates])
            return self._readiness(db, namespace)

    def add_episode(self, episode: m.MemoryEpisode) -> m.MemoryEpisode:
        """保存不可变的原文材料。"""
        with self._connection(write=True) as db:
            _insert_episode(db, episode)
            return episode

    def get_episode(self, episode_id: str, namespace: str) -> m.MemoryEpisode | None:
        """按证据定位读取原文。"""
        with self._connection() as db:
            row = db.execute("SELECT payload FROM memory_episodes WHERE id=? AND namespace=?",
                             (episode_id, namespace)).fetchone()
            return m.MemoryEpisode.model_validate_json(row[0]) if row else None

    def list_pending_episodes(self, namespace: str, *, limit: int = 100,
                              allowed_sources: _Scope = None) -> list[gen.EpisodeProgress]:
        """读取待消费的原文、游标及来源的最终结果。"""
        sql, params = _pending(namespace, allowed_sources, episodes=True)
        with self._connection() as db:
            rows = db.execute(f"""SELECT e.payload,e.record_index,e.text_offset,
                s.payload->>'outcome',s.lifecycle_source_id,s.run_id,s.payload->>'session_id'
                {sql} ORDER BY e.created_at,e.id LIMIT {_limit(limit)}""", params)
            return [gen.EpisodeProgress(m.MemoryEpisode.model_validate_json(raw),
                    gen.EpisodeCursor(index, offset), outcome,
                    gen.MemorySource(host, run, session) if host is not None else None)
                    for raw, index, offset, outcome, host, run, session in rows]

    def commit_flush(self, commit: gen.FlushCommit) -> bool:
        """按连续原文区间原子推进游标并提交观察。"""
        with self._connection(write=True) as db:
            positions: dict[str, tuple[m.MemoryEpisode, int, int]] = {}
            for part in commit.slices:
                if part.episode_id not in positions:
                    row = db.execute("""SELECT payload,record_index,text_offset FROM memory_episodes
                        WHERE namespace=? AND id=? AND flushed=0""",
                        (commit.namespace, part.episode_id)).fetchone()
                    if not row:
                        return False
                    episode = m.MemoryEpisode.model_validate_json(row[0])
                    positions[part.episode_id] = episode, *row[1:]
                episode, index, offset = positions[part.episode_id]
                if index >= len(episode.records):
                    return False
                record = episode.records[index]
                if record.id != part.record_id or offset != part.start:
                    return False
                if not offset <= part.end <= len(record.text):
                    raise IrisMemoryError("flush 原文区间不匹配", episode_id=episode.id)
                cursor = (index + 1, 0) if part.end == len(record.text) else (index, part.end)
                positions[episode.id] = episode, *cursor
            for obs in commit.observations:
                if obs.namespace != commit.namespace:
                    raise IrisMemoryError("观察 namespace 不匹配")
                db.execute("""INSERT INTO memory_observations (id,namespace,payload,created_at)
                    VALUES (?,?,?,?)""",
                    (obs.id, obs.namespace, obs.model_dump_json(), obs.created_at))
            for episode, index, offset in positions.values():
                db.execute("""UPDATE memory_episodes SET record_index=?,text_offset=?,flushed=?,
                    has_content=? WHERE id=?""", (index, offset, index == len(episode.records),
                    m.has_remaining_content(episode, index, offset), episode.id))
            _record(db, commit.result)
            return True

    def list_observations(self, namespace: str, *, status: str | None = None,
                          limit: int = 100) -> list[gen.ObservationState]:
        """读取观察及其处理结果。"""
        with self._connection() as db:
            rows = db.execute("""SELECT payload,status,item_id,reason FROM memory_observations
                WHERE namespace=? AND (? IS NULL OR status=?) ORDER BY created_at,id LIMIT ?""",
                (namespace, status, status, _limit(limit)))
            return [gen.ObservationState(m.MemoryObservation.model_validate_json(r[0]), *r[1:])
                    for r in rows]

    def read_dream_snapshot(self, namespace: str, *, observation_ids: Sequence[str] | None = None,
                            limit: int = 16, related_limit: int = 8,
                            allowed_sources: _Scope = None) -> gen.DreamSnapshot:
        """在同一快照中选取观察、来源、关联知识及其合并去向。"""
        sql, params = _pending(namespace, allowed_sources)
        if observation_ids is not None:
            sql += " AND o.id IN (SELECT value FROM json_each(:ids))"
            params["ids"] = json.dumps(observation_ids)
        with self._connection() as db:
            revision = _state(db, namespace).item_revision
            sql = f"SELECT o.payload {sql} ORDER BY o.rowid LIMIT {_limit(limit)}"
            rows = db.execute(sql, params)
            observations = tuple(m.MemoryObservation.model_validate_json(row[0]) for row in rows)
            source_rows = db.execute(f"""SELECT DISTINCT e.lifecycle_source_id,e.run_id,e.session_id
                {_EVIDENCE} WHERE o.id IN (SELECT value FROM json_each(?))
                AND e.lifecycle_source_id IS NOT NULL ORDER BY 1,2""",
                (json.dumps([o.id for o in observations]),))
            sources = tuple(gen.MemorySource(*row) for row in source_rows)
            targets = {key for obs in observations for key in obs.target_item_ids}
            for obs in observations:
                terms = tokenize_text(obs.text)
                if terms:
                    targets.update(r[0] for r in db.execute("""SELECT i.id FROM memory_items_fts f
                        JOIN memory_items i ON i.id=f.item_id WHERE memory_items_fts MATCH ?
                        AND i.namespace=? ORDER BY bm25(memory_items_fts),i.updated_at DESC
                        LIMIT ?""",
                        (prepare_fts_query(terms), namespace, related_limit)))
                for ref in obs.evidence:
                    # 即使条目被更正，仍能沿已处理观察找到原归属。
                    for table, key in (("memory_items", "id"), ("memory_observations", "item_id")):
                        rows = db.execute(f"""SELECT i.{key} FROM {table} i,
                            json_each(i.payload,'$.evidence') r WHERE i.namespace=?
                            AND i.{key} IS NOT NULL AND r.value->>'source_id' = ?
                            AND r.value->>'record_id' = ? AND r.value->>'start' < ?
                            AND r.value->>'end' > ?""",
                            (namespace, ref.source_id, ref.record_id, ref.end, ref.start))
                        targets.update(r[0] for r in rows)
            rows = db.execute("""WITH RECURSIVE related(id) AS (
                SELECT value FROM json_each(?)
                UNION SELECT i.payload->>'superseded_by' FROM memory_items i
                JOIN related r ON i.id=r.id WHERE i.namespace=?)
                SELECT payload FROM memory_items WHERE namespace=? AND id IN related
                ORDER BY created_at,id""", (json.dumps(sorted(targets)), namespace, namespace))
            items = tuple(m.MemoryItem.model_validate_json(r[0]) for r in rows)
            return gen.DreamSnapshot(namespace, revision, observations, items, sources)

    def commit_dream(self, snapshot: gen.DreamSnapshot, plan: gen.DreamPlan, *,
                     result: gen.GenerationResult) -> bool:
        """在同一写事务中核对版本与输入，提交知识、观察去向和阶段结果。"""
        ns = snapshot.namespace
        with self._connection(write=True) as db:
            if _state(db, ns).item_revision != snapshot.item_revision:
                return False
            ids = [o.id for o in snapshot.observations]
            count = db.execute("""SELECT count(*) FROM memory_observations WHERE namespace=?
                AND status='pending' AND id IN (SELECT value FROM json_each(?))""",
                (ns, json.dumps(ids))).fetchone()[0]
            if count != len(ids):
                return False
            items = {i.id: i for i in snapshot.items if i.status == m.MemoryItemStatus.ACTIVE}
            changed = False
            for op in plan.operations:
                current = items[op.target_id] if op.target_id is not None else None
                data: dict[str, Any] = {"reason": op.reason}
                if op.action in {"add", "update", "merge"}:
                    data.update(text=op.text, category=op.category, kind=op.kind,
                                evidence=op.evidence,
                                source_type=m.MemorySourceType.GENERATION, source_id=result.id)
                elif op.action == "support":
                    combined = (*current.evidence, *op.evidence)
                    data["evidence"] = tuple(dict.fromkeys(combined))
                else:
                    data.update(status=m.MemoryItemStatus.DELETED, deleted_at=m._now_iso())
                item = (m.MemoryItem(id=op.new_id, namespace=ns, **data)
                        if current is None else current.model_copy(update=data))
                if item != current:
                    self._save(db, item.model_copy(update={"updated_at": m._now_iso()}), current)
                    changed = True
                for key in op.merge_ids:
                    self._save(db, items[key].model_copy(update={
                        "status": m.MemoryItemStatus.SUPERSEDED, "superseded_by": item.id,
                        "reason": op.reason, "source_type": m.MemorySourceType.GENERATION,
                        "source_id": result.id, "updated_at": m._now_iso()}), items[key])
                    changed = True
            db.executemany("""UPDATE memory_observations SET status='processed',item_id=?,reason=?
                              WHERE id=?""",
                           [(r.item_id, r.reason, r.observation_id) for r in plan.resolutions])
            if changed:
                _advance(db, ns)
            revision = snapshot.item_revision + int(changed)
            _record(db, result.model_copy(update={"item_revision": revision}))
            return True

    def record_generation_result(self, result: gen.GenerationResult) -> None:
        """记录各阶段最近一次执行。"""
        with self._connection(write=True) as db:
            _record(db, result)

    def generation_state(self, namespace: str, *, allowed_sources: _Scope = None,
                         episode_sources: _Scope = None) -> gen.GenerationState:
        """分别按原文和观察的范围计算积压。"""
        with self._connection() as db:
            state = _state(db, namespace)
            raw, raw_args = _pending(namespace, episode_sources, episodes=True)
            obs, obs_args = _pending(namespace, allowed_sources)
            episodes = db.execute(f"SELECT count(*) {raw}", raw_args).fetchone()[0]
            observations = db.execute(f"SELECT count(*) {obs}", obs_args).fetchone()[0]
            rows = db.execute("""SELECT payload FROM memory_generation_results WHERE namespace=?
                                 ORDER BY payload->>'created_at' DESC""", (namespace,))
            latest = tuple(gen.GenerationResult.model_validate_json(r[0]) for r in rows)
            return gen.GenerationState(namespace, episodes, observations, state.item_revision,
                                       state.projection_revision, latest)
