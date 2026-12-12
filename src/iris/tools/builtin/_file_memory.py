"""通用文件工具消费的记忆投影视图边界。"""

from pathlib import Path
from typing import Protocol, TextIO

from ...exceptions import IrisToolValidationError


class MemoryFileView(Protocol):
    """由 memory 层提供的路径、来源版本和同步状态。"""
    @property
    def root(self) -> Path:
        """返回派生文件根目录。"""
    @property
    def namespaces(self) -> tuple[str, ...]:
        """返回当前允许的 namespace。"""
    @property
    def document_paths(self) -> tuple[Path, ...]:
        """返回当前范围内全部正式文档路径。"""
    def namespace_directory(self, namespace: str) -> Path:
        """返回 namespace 的派生目录。"""
    def source_revision(self, first_line: str) -> int | None:
        """解析实际打开文件的第一行来源标记。"""
    def projection_warning(self, namespace: str) -> str | None:
        """返回完整正文尚未同步的提示，不需要已经存在文件。"""
    def warning(
        self, namespace: str, source_revision: int | None, *, overview: bool = False
    ) -> str | None:
        """根据读后数据库状态返回陈旧说明。"""

class MemoryFileBoundary:
    """在记忆根内只允许访问当前范围的正式投影文件。"""
    def __init__(self, view: MemoryFileView) -> None:
        """消费构造层提供的路径视图，不读取记忆正文。"""
        self.view = view
        self.root = view.root
        self.documents = frozenset(view.document_paths)
        self.allowed = {self.root, *self.documents}
        for path in self.documents:
            self.allowed.update(p for p in path.parents if p.is_relative_to(self.root))
        self.directories = {ns: view.namespace_directory(ns) for ns in view.namespaces}

    def permits(self, path: Path) -> bool:
        """遍历时剪去未开放的记忆子树。"""
        return path in self.allowed or not path.is_relative_to(self.root)

    def check(self, path: Path, *, write: bool) -> None:
        """在实际文件操作边界应用投影读写约定。"""
        if write and path.is_relative_to(self.root):
            raise IrisToolValidationError("记忆投影文件应通过 memory 工具或 SDK 修改")
        if not self.permits(path):
            raise IrisToolValidationError("文件不在当前允许读取的记忆投影范围", path=str(path))

    def source(self, path: Path, handle: TextIO) -> int | None:
        """从同一投影文件读取版本后回到正文开头。"""
        if path not in self.documents:
            return None
        revision = self.view.source_revision(handle.readline())
        handle.seek(0)
        return revision

    def warning(self, path: Path, source_revision: int | None) -> str | None:
        """读取内容后查询相应 namespace 的同步状态。"""
        for ns, folder in self.directories.items():
            if path.is_relative_to(folder):
                return self.view.warning(ns, source_revision, overview=path.name == "Memory.md")
        return None

    def projection_warnings(self, path: Path) -> list[str]:
        """查询目标覆盖的命名空间，包含正文目录尚未创建的情况。"""
        warnings = (
            self.view.projection_warning(ns) for ns, folder in self.directories.items()
            if path.is_relative_to(folder) or folder.is_relative_to(path)
        )
        return [warning for warning in warnings if warning is not None]
