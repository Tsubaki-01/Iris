"""Lifecycle SQLite 当前 schema 的精确定义、检查与创建。"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID, uuid4

from ..exceptions import IrisLifecycleSchemaError

_SCHEMA_VERSION = 13
SCHEMA_STATEMENTS = (
    """CREATE TABLE lifecycle_schema (
        component TEXT PRIMARY KEY, version INTEGER NOT NULL, source_id TEXT NOT NULL)""",
    """CREATE TABLE sessions (
        session_id TEXT PRIMARY KEY, revision INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0),
        message_count INTEGER NOT NULL DEFAULT 0 CHECK (message_count >= 0),
        updated_at TEXT NOT NULL,
        forked_from_run_id TEXT REFERENCES agent_runs(run_id),
        compaction_json TEXT, context_window_json TEXT,
        tool_discovery_json TEXT NOT NULL DEFAULT '{}',
        last_ordinary_user_index INTEGER CHECK (last_ordinary_user_index >= 0))""",
    """CREATE TABLE session_messages (
        session_id TEXT NOT NULL REFERENCES sessions(session_id),
        ordinal INTEGER NOT NULL CHECK (ordinal >= 1), message_json TEXT NOT NULL,
        PRIMARY KEY (session_id, ordinal))""",
    """CREATE TABLE agent_runs (
        run_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
        phase TEXT NOT NULL CHECK (phase IN ('active', 'waiting', 'terminal')),
        run_revision INTEGER NOT NULL CHECK (run_revision >= 1),
        created_at TEXT NOT NULL, payload_json TEXT NOT NULL)""",
    """CREATE INDEX terminal_runs_by_session
        ON agent_runs(session_id, created_at, run_id) WHERE phase = 'terminal'""",
    """CREATE TABLE session_run_lanes (
        session_id TEXT PRIMARY KEY, run_id TEXT NOT NULL UNIQUE, revision INTEGER NOT NULL,
        acquired_at TEXT NOT NULL)""",
    """CREATE TABLE run_activations (
        activation_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES agent_runs(run_id),
        ordinal INTEGER NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('active', 'settled', 'abandoned')),
        payload_json TEXT NOT NULL, UNIQUE (run_id, ordinal))""",
    """CREATE TABLE run_checkpoints (
        run_id TEXT PRIMARY KEY REFERENCES agent_runs(run_id), sequence INTEGER NOT NULL,
        payload_json TEXT NOT NULL)""",
    """CREATE TABLE run_tool_calls (
        run_id TEXT NOT NULL REFERENCES agent_runs(run_id), tool_call_id TEXT NOT NULL,
        step_index INTEGER NOT NULL, ordinal INTEGER NOT NULL, version INTEGER NOT NULL,
        payload_json TEXT NOT NULL, PRIMARY KEY (run_id, tool_call_id))""",
    """CREATE TABLE run_interactions (
        interaction_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES agent_runs(run_id),
        status TEXT NOT NULL CHECK (status IN ('pending', 'resolved', 'closed')),
        version INTEGER NOT NULL, payload_json TEXT NOT NULL)""",
    """CREATE UNIQUE INDEX one_open_interaction_per_run
        ON run_interactions(run_id) WHERE status IN ('pending', 'resolved')""",
    """CREATE TABLE run_events (
        run_id TEXT NOT NULL REFERENCES agent_runs(run_id), sequence INTEGER NOT NULL,
        payload_json TEXT NOT NULL, PRIMARY KEY (run_id, sequence))""",
    """CREATE TABLE subagent_run_links (
        parent_run_id TEXT NOT NULL, parent_tool_call_id TEXT NOT NULL,
        child_run_id TEXT NOT NULL UNIQUE REFERENCES agent_runs(run_id),
        agent_selector TEXT NOT NULL, PRIMARY KEY (parent_run_id, parent_tool_call_id),
        FOREIGN KEY (parent_run_id, parent_tool_call_id)
            REFERENCES run_tool_calls(run_id, tool_call_id))""",
    """CREATE TABLE goals (
        goal_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(session_id),
        revision INTEGER NOT NULL CHECK (revision >= 0),
        is_current INTEGER NOT NULL CHECK (is_current IN (0, 1)), payload_json TEXT NOT NULL)""",
    """CREATE UNIQUE INDEX one_current_goal_per_session
        ON goals(session_id) WHERE is_current = 1""",
    """CREATE TABLE goal_runs (
        run_id TEXT PRIMARY KEY REFERENCES agent_runs(run_id),
        goal_id TEXT NOT NULL REFERENCES goals(goal_id),
        round_no INTEGER NOT NULL CHECK (round_no >= 1),
        settled_at TEXT, payload_json TEXT NOT NULL, UNIQUE (goal_id, round_no))""",
)


def _normalize_sql(sql: str) -> str:
    return " ".join(sql.strip().rstrip(";").split())


_EXPECTED_OBJECTS = {_normalize_sql(statement) for statement in SCHEMA_STATEMENTS}


def require_exact_schema(path: str | Path) -> str:
    """先只读核对全部 DDL 和来源身份，再允许打开文件写入。"""
    resolved = Path(path).resolve()
    try:
        with closing(sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT sql FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'")
            if {_normalize_sql(row[0]) for row in rows} != _EXPECTED_OBJECTS:
                raise IrisLifecycleSchemaError("SQLite 表结构不匹配", path=str(resolved),
                                               expected_version=_SCHEMA_VERSION)
            identity = db.execute("SELECT component, version, source_id FROM lifecycle_schema")
            (component, version, source_id), = identity
            if (component, version) != ("agent_lifecycle", _SCHEMA_VERSION):
                raise IrisLifecycleSchemaError("SQLite 版本不匹配", path=str(resolved),
                                               expected_version=_SCHEMA_VERSION)
            return str(UUID(source_id))
    except (sqlite3.Error, ValueError, TypeError, AttributeError) as exc:
        raise IrisLifecycleSchemaError("无法读取 lifecycle schema", path=str(resolved)) from exc


def create_schema(connection: sqlite3.Connection) -> str:
    """在 caller 提供的空 SQLite connection 中创建当前 schema。"""
    source_id = str(uuid4())
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        for statement in SCHEMA_STATEMENTS:
            connection.execute(statement)
        connection.execute(
            "INSERT INTO lifecycle_schema VALUES (?, ?, ?)",
            ("agent_lifecycle", _SCHEMA_VERSION, source_id),
        )
    return source_id


__all__ = ["SCHEMA_STATEMENTS", "create_schema", "require_exact_schema"]
