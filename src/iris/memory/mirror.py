"""SQLite 权威记忆的确定性 Markdown 分类投影与显式概览发布。"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from itertools import groupby
from pathlib import Path

from ..exceptions import IrisMemoryError
from ..utils.files import atomic_write_text
from . import models as m
from .sqlite import SQLiteMemoryStore

KNOWLEDGE_SCOPE_MARKER = "<!-- iris-memory-knowledge-scope -->"

_BODY = {
    "user": "User/user.md", "feedback": "Feedback/feedback.md",
    "reference": "Reference/notes.md", "task": "Tasks/task.md",
    "session": "Sessions/session_items.md",
}
_SPECIAL = {("user", "preference"): "User/preferences.md",
            ("feedback", "correction"): "Feedback/corrections.md"}
BODY_PATHS = (*_BODY.values(), *_SPECIAL.values())
DOCUMENT_PATHS: tuple[str, ...] = ("Memory.md", *BODY_PATHS)
SOURCE_REVISION_PATTERN = re.compile(r"<!-- iris-memory source_revision: (\d+) -->")

def namespace_key(namespace: str) -> str:
    """将不透明 namespace 编码为可逆且独立的目录 key。"""
    return "ns_" + base64.urlsafe_b64encode(namespace.encode("utf-8")).decode("ascii").rstrip("=")

def source_revision(first_line: str) -> int | None:
    """解析实际读取文件的首行版本，不以读前状态推断文件来源。"""
    match = SOURCE_REVISION_PATTERN.fullmatch(first_line.strip())
    return int(match.group(1)) if match else None

def freshness_warning(
    state: m.MemoryNamespaceState, revision: int | None, *, overview: bool = False
) -> str | None:
    """根据实际文件版本与读后 I/P 组合可见的陈旧提示。"""
    warnings = []
    current, projection = state.item_revision, state.projection_revision
    if revision != current:
        label = "概览" if overview else "正文"
        warnings.append(f"{label}陈旧：source_revision={revision}，当前 item_revision={current}。")
    if current and projection != current:
        warnings.append(f"正文文件未同步：projection_revision={projection}，"
                        f"item_revision={current}；数据库已保存，现有文件可能不完整。")
    return " ".join(warnings) or None

@dataclass(frozen=True, slots=True)
class MemoryFileAccess:
    """当前读取范围内的正式文件路径和读后版本查询。"""
    root: Path
    namespaces: tuple[str, ...]
    store: SQLiteMemoryStore

    def namespace_directory(self, namespace: str) -> Path:
        """返回 namespace 的独立绝对目录。"""
        return self.root / "namespaces" / namespace_key(namespace)

    @property
    def document_paths(self) -> tuple[Path, ...]:
        """列出当前 namespace 范围内全部正式 Markdown 路径。"""
        return tuple(self.namespace_directory(ns) / path
                     for ns in self.namespaces for path in DOCUMENT_PATHS)

    source_revision = staticmethod(source_revision)

    def projection_warning(self, namespace: str) -> str | None:
        """没有可读文件时仍报告数据库与完整正文的同步状态。"""
        state = self.store.read_namespace_state(namespace)
        return freshness_warning(state, state.item_revision)

    def warning(
        self, namespace: str, source_revision: int | None, *, overview: bool = False
    ) -> str | None:
        """返回当前文件的陈旧状态，允许正文继续读取。"""
        state = self.store.read_namespace_state(namespace)
        return freshness_warning(state, source_revision, overview=overview)

class FileMemoryMirror:
    """唯一的记忆文件发布 owner；SQLite 为锁与内容版本提供权威边界。"""
    def __init__(self, root: Path, *, workspace_root: Path | None = None) -> None:
        """绑定正文根目录，以及文档相对路径使用的可选 workspace。"""
        self.root = root.resolve(strict=False)
        self.workspace_root = workspace_root.resolve(strict=False) if workspace_root else None

    def initialize_layout(self) -> None:
        """只初始化目录，正文首次发布仍走 store 的完整事务。"""
        try:
            (self.root / "namespaces").mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise IrisMemoryError("memory mirror 初始化失败", root=str(self.root)) from exc

    def namespace_directory(self, namespace: str) -> Path:
        """返回 namespace 的独立目录，并保留 workspace containment。"""
        return self._resolve_relative(f"namespaces/{namespace_key(namespace)}")

    def document_path(self, namespace: str, relative_path: str = "Memory.md") -> Path:
        """返回正式文档的 workspace 相对路径或独立绝对路径。"""
        path = self._resolve_relative(f"namespaces/{namespace_key(namespace)}/{relative_path}")
        if self.workspace_root is not None:
            return path.relative_to(self.workspace_root)
        return path

    def rebuild_from_store(
        self, store: SQLiteMemoryStore, namespace: str
    ) -> m.MemoryNamespaceState:
        """锁内读出并投影完整条目快照。"""
        return store.publish_projection(namespace, self._publish_snapshot)

    def _publish_snapshot(self, snapshot: m.MemoryNamespaceSnapshot) -> None:
        namespace = snapshot.state.namespace
        prefix = f"namespaces/{namespace_key(namespace)}"
        groups: dict[str, list[m.MemoryItem]] = {path: [] for path in BODY_PATHS}
        for item in snapshot.items:
            path = _SPECIAL.get((item.category, item.kind), _BODY[item.category])
            groups[path].append(item)
        for target, items in groups.items():
            content = self._render_body(namespace, snapshot.state.item_revision, target, items)
            self._atomic_replace(f"{prefix}/{target}", content)

    def read_overview(self, namespace: str) -> tuple[int, str, str] | None:
        """读回规定格式的完整概览和知识范围；缺少文件返回 None。"""
        path = self.namespace_directory(namespace) / "Memory.md"
        try:
            content = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError) as exc:
            raise IrisMemoryError("memory 概览读取失败", path=str(path)) from exc
        first_line, _, body = content.partition("\n")
        revision = source_revision(first_line)
        facts, marker, navigation = body.partition(KNOWLEDGE_SCOPE_MARKER)
        scope_header = "\n## 可查询的知识\n\n"
        if (
            revision is None
            or not facts.startswith(f"# Memory：{namespace}\n\n## 核心事实\n\n")
            or not marker
            or not navigation.startswith(scope_header)
            or not navigation[len(scope_header) :].strip()
        ):
            raise IrisMemoryError("memory 概览格式不完整，请显式刷新概览", path=str(path))
        return revision, content, navigation.strip() + "\n"

    def publish_overview(
        self, store: SQLiteMemoryStore, snapshot: m.MemoryNamespaceSnapshot,
        content: m.MemoryOverviewContent,
    ) -> tuple[bool, m.MemoryNamespaceState]:
        """短发布锁内比较来源版本，原子发布完整的双段概览。"""
        namespace = snapshot.state.namespace
        revision = snapshot.state.item_revision
        rendered = (
            f"<!-- iris-memory source_revision: {revision} -->\n"
            f"# Memory：{namespace}\n\n"
            f"## 核心事实\n\n{content.core_facts.strip()}\n\n"
            f"{KNOWLEDGE_SCOPE_MARKER}\n"
            f"## 可查询的知识\n\n{content.knowledge_scope.strip()}\n"
        )

        def publish(state: m.MemoryNamespaceState) -> tuple[bool, m.MemoryNamespaceState]:
            path = self.namespace_directory(namespace) / "Memory.md"
            try:
                with path.open(encoding="utf-8") as previous:
                    previous_revision = source_revision(previous.readline())
            except FileNotFoundError:
                previous_revision = None
            except (OSError, UnicodeError) as exc:
                raise IrisMemoryError("memory 概览来源读取失败", path=str(path)) from exc
            if previous_revision is not None and previous_revision > revision:
                return False, state
            self._atomic_replace(f"namespaces/{namespace_key(namespace)}/Memory.md", rendered)
            return True, state

        return store.publish_overview(namespace, publish)

    def _render_body(
        self, namespace: str, revision: int, target: str, items: Sequence[m.MemoryItem]
    ) -> str:
        """渲染分类正文，按 kind 保留所有条目及其完整文本。"""
        lines = [f"<!-- iris-memory source_revision: {revision} -->",
                 f"# {target}\n\n- namespace: {namespace}\n"]
        if not items:
            lines.append("当前无记忆。")
        for kind, members in groupby(items, key=lambda item: item.kind):
            lines.extend([f"## {kind.value}", ""])
            for item in members:
                metadata = item.model_dump(mode="json", exclude={"text"}, exclude_none=True)
                info = escape("\n".join(
                    f"{key}: {json.dumps(value, ensure_ascii=False, indent=2)}"
                    if isinstance(value, (dict, list)) else f"{key}: {value}"
                    for key, value in metadata.items()
                ), quote=False)
                lines.extend([item.text, "", "<details>", "<summary>记录信息</summary>", "",
                              f"<pre>\n{info}\n</pre>", "</details>", "", "---", ""])
        return "\n".join(lines).rstrip() + "\n"

    def _resolve_relative(self, relative_path: str) -> Path:
        """解析生成路径并保留文件副作用前的 root containment。"""
        candidate = Path(relative_path)
        resolved = (self.root / candidate).resolve(strict=False)
        if candidate.is_absolute() or not resolved.is_relative_to(self.root):
            raise IrisMemoryError("memory mirror 路径必须位于 root 内", path=relative_path)
        return resolved

    def _atomic_replace(self, relative_path: str, content: str) -> None:
        """先写入本次临时文件，再原子替换单份完整文档。"""
        path = self._resolve_relative(relative_path)
        try:
            atomic_write_text(path, content)
        except OSError as exc:
            raise IrisMemoryError("memory mirror 写入失败", path=str(path)) from exc
