"""Workspace 文件工具。"""

import asyncio
import os
import re
from _thread import LockType
from abc import abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from difflib import unified_diff
from fnmatch import fnmatch
from functools import partial
from pathlib import Path
from threading import Lock
from typing import Any, ClassVar, Literal, TextIO, cast
from weakref import WeakValueDictionary

from pydantic import BaseModel, Field

from ...exceptions import IrisToolExecutionError, IrisToolValidationError
from ...message import ImageBlock, TextBlock, image_reference_text
from ...utils.files import atomic_write_text
from .._io import run_tool_io
from .._read_state import ReadFileRecord, ReadFileState, file_record
from ..base import ToolCapability, ToolDefinition, ToolExecutionContext, ToolResult, _ModelTool
from ..images import import_tool_image
from ..permissions import WorkspacePolicy
from ..registry import ToolRegistry
from ..schema import schema_from_pydantic_model
from ._file_memory import MemoryFileBoundary, MemoryFileView

_locks: WeakValueDictionary[Path, LockType] = WeakValueDictionary()
_registry_lock = Lock()

def _matches_rglob_pattern(parts: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    """记录每个模式段匹配后的路径位置，** 可匹配零段或多段。"""
    positions = {0}
    for segment in pattern:
        if segment == "**":
            positions = set(range(min(positions), len(parts) + 1))
        else:
            positions = {i + 1 for i in positions if i < len(parts) and fnmatch(parts[i], segment)}
        if not positions:
            return False
    return len(parts) in positions

class ReadFileInput(BaseModel):
    """读取文字或图片文件的输入模型；分页及行号仅用于文本。"""
    file_path: str
    offset: int | None = Field(default=None, ge=0)
    column: int = Field(default=0, ge=0)
    limit: int | None = Field(default=None, ge=0, le=1000)
    with_line_numbers: bool = False

class ListFilesInput(BaseModel):
    """列出文件工具的输入模型。"""
    path: str = "."
    pattern: str | None = None
    max_results: int = Field(default=200, ge=0, le=1000)

class GrepSearchInput(BaseModel):
    """文本搜索工具的输入模型。"""
    pattern: str
    path: str = "."
    max_results: int = Field(default=200, ge=0, le=1000)

class WriteFileInput(BaseModel):
    """写入文件工具的输入模型。"""
    file_path: str
    content: str

class EditFileInput(BaseModel):
    """编辑文件工具的输入模型。"""
    file_path: str
    old_string: str = Field(min_length=1)
    new_string: str

@dataclass(frozen=True, slots=True)
class EditFileObservation:
    """同一次已完成编辑的短结果、文件观测与文本审阅 patch。"""
    content: str
    record: ReadFileRecord
    file_path: str
    patch: str

def _position_reader(handle: TextIO, offset: int, column: int) -> None:
    """分块跳过前置行和字符，不将超长行整体载入内存。"""
    while offset:
        if not (text := handle.readline(8192)):
            return
        if text.endswith("\n"):
            offset -= 1
    while column:
        text = handle.readline(min(column, 8192))
        if not text or text.endswith("\n"):
            raise IrisToolExecutionError("COLUMN_OUT_OF_RANGE: column 超出起始行的字符范围")
        column -= len(text)

def read_text_page(
    handle: TextIO, *, offset: int, column: int, limit: int, with_line_numbers: bool, max_chars: int
) -> str:
    """按最大坐标预留页脚空间，行内游标按 Unicode 字符计数。"""

    def footer(row: int, col: int, more: bool) -> str:
        return (
            f"\n\n[read_file: offset={offset}, column={column}; "
            f"next_offset={row}, next_column={col}; has_more={str(more).lower()}]"
        )

    remaining = max_chars - len(footer(offset + limit, column + max_chars, False))
    max_prefix = len(f"L{offset + limit + 1:04d} | ") if with_line_numbers else 0
    if remaining < (max_prefix + 1 if limit else 0):
        raise IrisToolExecutionError("READ_BUDGET_TOO_SMALL: 结果预算不足以容纳文本和续读提示")

    _position_reader(handle, offset, column)
    next_offset, next_column = offset, column
    parts: list[str] = []
    for _ in range(limit):
        prefix = f"L{next_offset + 1:04d} | " if with_line_numbers else ""
        available = remaining - len(prefix)
        if available <= 0 or not (text := handle.readline(available)):
            break
        parts.append(prefix + text)
        remaining -= len(prefix) + len(text)
        if text.endswith("\n"):
            next_offset, next_column = next_offset + 1, 0
        else:
            next_column += len(text)
            break
    return "".join(parts) + footer(next_offset, next_column, bool(handle.read(1)))

class WorkspaceFileService:
    """封装文件工具共享的 workspace 文件操作。"""
    def __init__(
        self, workspace_policy: WorkspacePolicy | None = None, *,
        memory_view: MemoryFileView | None = None,
    ) -> None:
        """绑定 workspace 策略与可选记忆投影。"""
        self.workspace_policy = workspace_policy or WorkspacePolicy()
        self._memory = MemoryFileBoundary(memory_view) if memory_view is not None else None

    def resolve_path(
        self, path: str, context: ToolExecutionContext, *, write: bool = False
    ) -> Path:
        """解析并校验 workspace 内路径。"""
        resolved = self.workspace_policy.resolve_path(path, workspace_root=context.workspace_root)
        if self._memory:
            self._memory.check(resolved, write=write)
        return resolved

    def _check_exists(self, path: Path, what: str) -> None:
        if not path.exists():
            warnings = self._memory.projection_warnings(path) if self._memory else []
            raise IrisToolExecutionError("\n".join([f"FILE_NOT_FOUND: {what}不存在", *warnings]))

    def ensure_read_state(self, context: ToolExecutionContext) -> ReadFileState:
        """获取或初始化文件读取状态。"""
        if context.read_state is None:
            context.read_state = ReadFileState()
        return context.read_state

    def require_fresh_read(self, path: Path, context: ToolExecutionContext) -> None:
        """要求文件已读且 mtime/size 未变化。"""
        record = self.ensure_read_state(context).get(path)
        if record is None:
            raise IrisToolExecutionError("FILE_NOT_READ: 写入已有文件前必须先读取")
        stat = path.stat()
        if record.mtime_ns != stat.st_mtime_ns or record.size_bytes != stat.st_size:
            raise IrisToolExecutionError("STALE_FILE_STATE: 文件已在读取后发生变化")

    def atomic_write(self, path: Path, content: str) -> None:
        """通过同目录临时文件执行原子替换写入。"""
        atomic_write_text(path, content)

    def iter_files(
        self, root: Path, context: ToolExecutionContext, pattern: str = "*", *,
        limit: int | None = None, ignore_directory: Callable[[Path], bool] | None = None,
    ) -> Iterator[Path]:
        """按文件系统发现顺序遍历，下降或交付前检查真实路径。"""
        workspace = context.workspace_root.resolve()

        def permitted(path: Path) -> bool:
            return self.workspace_policy.is_within_workspace(path, workspace) and (
                self._memory is None or self._memory.permits(path)
            )

        if limit is not None and limit <= 0:
            return
        if root.is_file():
            resolved = root.resolve()
            if permitted(resolved):
                yield resolved
            return
        if pattern.endswith(os.sep) or (os.altsep and pattern.endswith(os.altsep)):
            return
        parts = ("**", *Path(pattern).parts)
        pending = [root]
        count = 0
        while pending:
            children = []
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        if ignore_directory is not None and ignore_directory(path):
                            continue
                        if permitted(path.resolve()):
                            children.append(path)
                    elif (entry.is_file(follow_symlinks=False) or entry.is_symlink()) and (
                        _matches_rglob_pattern(path.relative_to(root).parts, parts)
                    ):
                        resolved = path.resolve()
                        if permitted(resolved) and resolved.is_file():
                            yield resolved
                            count += 1
                            if count == limit:
                                return
            pending.extend(reversed(children))

    def read_file_observed(
        self, params: ReadFileInput, context: ToolExecutionContext, *, max_chars: int
    ) -> tuple[str | ImageBlock, ReadFileRecord | None]:
        """按文件头识别图片，仅对文本记录实际读取文件的版本。"""
        with self._open_text(params.file_path, context) as (path, handle):
            header = handle.buffer.read(12)
            handle.seek(0)
            if header.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")) or (
                header[:4] == b"RIFF" and header[8:12] == b"WEBP"
            ):
                return import_tool_image(path, context, name=path.name), None
            revision = self._memory.source(path, handle) if self._memory else None
            page = partial(
                read_text_page, handle, offset=params.offset or 0, column=params.column,
                limit=1000 if params.limit is None else params.limit,
                with_line_numbers=params.with_line_numbers,
            )
            text = page(max_chars=max_chars)
            prefix = self._warning_prefix(path, revision)
            if prefix and len(prefix) + len(text) > max_chars:
                handle.seek(0)
                text = page(max_chars=max_chars - len(prefix))
            return prefix + text, file_record(path, os.fstat(handle.fileno()))

    def read_text_observed(
        self, file_path: str, context: ToolExecutionContext
    ) -> tuple[str, ReadFileRecord]:
        """供 Skill 读取完整文本与同一打开文件的观测。"""
        with self._open_text(file_path, context) as (path, handle):
            revision = self._memory.source(path, handle) if self._memory else None
            text = handle.read()
            text = self._warning_prefix(path, revision) + text
            return text, file_record(path, os.fstat(handle.fileno()))

    def _warning_prefix(self, path: Path, revision: int | None) -> str:
        warning = self._memory.warning(path, revision) if self._memory else None
        return f"{warning}\n\n" if warning is not None else ""

    @contextmanager
    def _open_text(
        self, file_path: str, context: ToolExecutionContext
    ) -> Iterator[tuple[Path, TextIO]]:
        path = self.resolve_path(file_path, context)
        self._check_exists(path, "文件")
        if not path.is_file():
            raise IrisToolExecutionError("FILE_NOT_FOUND: 路径不是文件")
        with path.open("r", encoding="utf-8") as handle:
            yield path, handle

    def read_file(
        self, params: ReadFileInput, context: ToolExecutionContext, *, max_chars: int
    ) -> str | ImageBlock:
        """读取文本页或准备图片；只有文本更新编辑用读取状态。"""
        content, record = self.read_file_observed(params, context, max_chars=max_chars)
        if record is not None:
            self.ensure_read_state(context).merge(record)
        return content

    def list_files(self, params: ListFilesInput, context: ToolExecutionContext) -> str:
        """列出 workspace 内文件。"""
        if params.max_results == 0:
            return ""
        root = self.resolve_path(params.path, context)
        if not root.exists():
            raise IrisToolExecutionError("FILE_NOT_FOUND: 路径不存在")
        paths = self.iter_files(root, context, params.pattern or "*", limit=params.max_results)
        workspace_root = context.workspace_root.resolve()
        return "\n".join(str(path.relative_to(workspace_root)) for path in paths)

    def grep_search(self, params: GrepSearchInput, context: ToolExecutionContext) -> str:
        """搜索 workspace 内文本内容。"""
        if params.max_results == 0:
            return ""
        root = self.resolve_path(params.path, context)
        try:
            regex = re.compile(params.pattern)
        except re.error as exc:
            raise IrisToolValidationError("invalid regex pattern", pattern=params.pattern) from exc
        self._check_exists(root, "路径")
        matches: list[str] = []
        warnings: dict[str, None] = {}
        workspace_root = context.workspace_root.resolve()
        explicit = ".iris" in root.relative_to(workspace_root).parts
        ignore = None if explicit else lambda path: path.name == ".iris"
        memory = self._memory
        for path in self.iter_files(root, context, ignore_directory=ignore):
            try:
                with path.open("r", encoding="utf-8") as handle:
                    revision = memory.source(path, handle) if memory else None
                    for number, line in enumerate(handle, 1):
                        line = line.rstrip("\r\n")
                        if regex.search(line):
                            matches.append(f"{path.relative_to(workspace_root)}:{number}: {line}")
                            if len(matches) == params.max_results:
                                break
                    warning = memory.warning(path, revision) if memory else None
                    if warning is not None:
                        warnings[warning] = None
                    if len(matches) == params.max_results:
                        return "\n".join([*warnings, *matches])
            except UnicodeDecodeError:
                continue
        if memory and memory.root.is_relative_to(workspace_root) and (
            explicit or ".iris" not in memory.root.relative_to(workspace_root).parts
        ):
            for warning in memory.projection_warnings(root):
                if not any(warning in existing for existing in warnings):
                    warnings[warning] = None
        return "\n".join([*warnings, *matches])

    @contextmanager
    def _mutation(
        self, name: str, context: ToolExecutionContext, *, create: bool = True
    ) -> Iterator[Path]:
        """强引用覆盖等待与写入，最后一个使用者退出后路径锁自动回收。"""
        path = self.resolve_path(name, context, write=True)
        with _registry_lock:
            lock = _locks.setdefault(path, Lock())
        with lock:
            if context.cancellation is not None and context.cancellation.requested:
                raise IrisToolExecutionError("FILE_OPERATION_CANCELLED: 文件修改开始前已取消")
            if path.exists():
                self.require_fresh_read(path, context)
            elif not create:
                raise IrisToolExecutionError("FILE_NOT_FOUND: 文件不存在")
            yield path

    def write_file(self, params: WriteFileInput, context: ToolExecutionContext) -> str:
        """写入新文件或覆盖已读且未变的已有文件。"""
        content, record = self.write_file_observed(params, context)
        self.ensure_read_state(context).merge(record)
        return content

    def write_file_observed(
        self, params: WriteFileInput, context: ToolExecutionContext
    ) -> tuple[str, ReadFileRecord]:
        """完成写入与 stat，返回观测但不修改调用方读取状态。"""
        with self._mutation(params.file_path, context) as path:
            self.atomic_write(path, params.content)
            relative = path.relative_to(context.workspace_root.resolve()).as_posix()
            return f"WROTE: {relative}", file_record(path, path.stat())

    def edit_file(self, params: EditFileInput, context: ToolExecutionContext) -> str:
        """对已读且未变的文件执行唯一字符串替换。"""
        observed = self.edit_file_observed(params, context)
        self.ensure_read_state(context).merge(observed.record)
        return observed.content

    def edit_file_observed(
        self, params: EditFileInput, context: ToolExecutionContext
    ) -> EditFileObservation:
        """持锁完成检查、编辑、patch 与 stat，不修改调用方读取状态。"""
        with self._mutation(params.file_path, context, create=False) as path:
            content = path.read_text(encoding="utf-8")
            count = content.count(params.old_string)
            if count == 0:
                raise IrisToolExecutionError("MATCH_NOT_FOUND: 未找到 old_string")
            if count > 1:
                raise IrisToolExecutionError("AMBIGUOUS_MATCH: old_string 匹配多处")
            updated = content.replace(params.old_string, params.new_string, 1)
            relative_path = path.relative_to(context.workspace_root.resolve()).as_posix()
            # 按原子写入时的平台换行转换生成实际落盘文本的差异。
            written_text = updated.replace("\n", os.linesep)
            normalized = written_text.replace("\r\n", "\n").replace("\r", "\n")
            diff = unified_diff(
                content.splitlines(keepends=True), normalized.splitlines(keepends=True),
                fromfile=f"a/{relative_path}", tofile=f"b/{relative_path}",
            )
            patch = "".join(
                line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"
                for line in diff
            )
            self.atomic_write(path, updated)
            return EditFileObservation(
                f"EDITED: {relative_path}", file_record(path, path.stat()), relative_path, patch
            )

class FileTool[InputT: BaseModel](_ModelTool[InputT]):
    """Iris 文件工具协议适配基类。"""
    name: ClassVar[str]
    description: ClassVar[str]
    capabilities: ClassVar[set[ToolCapability]]
    context_retention: ClassVar[Literal["keep", "observation"]] = "keep"

    def __init__(
        self, *, file_service: WorkspaceFileService | None = None, max_result_chars: int = 50000,
    ) -> None:
        """给同一组文件工具绑定共享服务。"""
        self.file_service = file_service or WorkspaceFileService()
        self.definition = ToolDefinition(
            name=self.name, description=self.description, group="file",
            input_schema=schema_from_pydantic_model(self.input_type),
            capabilities=self.capabilities,
            max_result_chars=max_result_chars, context_retention=self.context_retention,
        )

    async def arun(
        self, params: BaseModel | dict[str, Any], context: ToolExecutionContext
    ) -> ToolResult:
        """将已解析参数传给对应的文件操作。"""
        return await self._impl(cast(InputT, params), context)

    @abstractmethod
    async def _impl(self, params: InputT, context: ToolExecutionContext) -> ToolResult:
        raise NotImplementedError

    def _text_result(self, content: str) -> ToolResult:
        blocks = [TextBlock(text=content)] if content else []
        return ToolResult(tool_use_id="", tool_name=self.name, content=blocks)

class ReadFileTool(FileTool[ReadFileInput]):
    """读取 workspace 文本或静态图片，保持同一个文件工具入口。"""
    name = "read_file"
    description = (
        "读取 workspace 内文本或静态 PNG/JPEG/WebP 图片，按文件内容识别。"
        "文本的 offset 为零基行偏移，column 为行内字符偏移。"
        "返回实际 next_offset、next_column 和 has_more；继续时将 next 值作为 offset、column。"
        "需要定位或编辑时可请求行号。图片忽略 offset、column、limit 和 with_line_numbers，"
        "返回整张图片的模型版及文件引用。"
    )
    input_type = ReadFileInput
    capabilities = {ToolCapability.READ}
    context_retention = "observation"

    async def _impl(self, params: ReadFileInput, context: ToolExecutionContext) -> ToolResult:
        worker = context.model_copy(update={"read_state": None})
        content, record = await run_tool_io(
            lambda: self.file_service.read_file_observed(
                params, worker, max_chars=self.definition.max_result_chars
            )
        )
        if record is not None:
            self.file_service.ensure_read_state(context).merge(record)
        if isinstance(content, ImageBlock):
            return ToolResult(
                tool_use_id=context.call_id, tool_name=self.name,
                content=[TextBlock(text=image_reference_text(content)), content],
            )
        return self._text_result(content)

class ListFilesTool(FileTool[ListFilesInput]):
    """列出 workspace 文件路径的工具。"""
    name = "list_files"
    description = "列出 workspace 内文件"
    input_type = ListFilesInput
    capabilities = {ToolCapability.READ}
    context_retention = "observation"

    async def _impl(self, params: ListFilesInput, context: ToolExecutionContext) -> ToolResult:
        worker = context.model_copy(update={"read_state": None})
        content = await asyncio.to_thread(self.file_service.list_files, params, worker)
        return self._text_result(content)

class GrepSearchTool(FileTool[GrepSearchInput]):
    """按正则搜索 workspace 文本内容的工具。"""
    name = "grep_search"
    description = "搜索 workspace 内文本文件"
    input_type = GrepSearchInput
    capabilities = {ToolCapability.READ}
    context_retention = "observation"

    async def _impl(self, params: GrepSearchInput, context: ToolExecutionContext) -> ToolResult:
        worker = context.model_copy(update={"read_state": None})
        content = await asyncio.to_thread(self.file_service.grep_search, params, worker)
        return self._text_result(content)

class WriteFileTool(FileTool[WriteFileInput]):
    """写入 workspace 文本文件的工具。"""
    name = "write_file"
    description = "写入 workspace 内文本文件"
    input_type = WriteFileInput
    capabilities = {ToolCapability.WRITE}

    async def _impl(self, params: WriteFileInput, context: ToolExecutionContext) -> ToolResult:
        worker = _file_mutation_context(context)
        content, record = await run_tool_io(
            lambda: self.file_service.write_file_observed(params, worker)
        )
        self.file_service.ensure_read_state(context).merge(record)
        return self._text_result(content)

class EditFileTool(FileTool[EditFileInput]):
    """编辑 workspace 已读取文本文件的工具。"""
    name = "edit_file"
    description = "编辑 workspace 内已读取文本文件"
    input_type = EditFileInput
    capabilities = {ToolCapability.WRITE}

    async def _impl(self, params: EditFileInput, context: ToolExecutionContext) -> ToolResult:
        worker = _file_mutation_context(context)
        observed = await run_tool_io(
            lambda: self.file_service.edit_file_observed(params, worker)
        )
        self.file_service.ensure_read_state(context).merge(observed.record)
        return ToolResult(
            tool_use_id="", tool_name=self.name,
            content=[TextBlock(text=observed.content)],
            data={"file_change": {"file_path": observed.file_path, "patch": observed.patch}},
        )

def _file_mutation_context(context: ToolExecutionContext) -> ToolExecutionContext:
    """worker 只消费当前不可变文件记录的快照，不共享可变 files 容器。"""
    state = context.read_state
    snapshot = state.model_copy(update={"files": state.files.copy()}) if state else None
    return context.model_copy(update={"read_state": snapshot})

FILE_TOOL_CLASSES: tuple[type[FileTool[Any]], ...] = (
    ReadFileTool, ListFilesTool, GrepSearchTool, WriteFileTool, EditFileTool,
)

def register_file_tools(
    *, registry: ToolRegistry | None = None, max_result_chars: int = 50000,
    file_service: WorkspaceFileService | None = None,
) -> ToolRegistry:
    """注册文件工具并返回 registry。"""
    registry = registry or ToolRegistry()
    service = file_service or WorkspaceFileService()
    for tool_cls in FILE_TOOL_CLASSES:
        registry.register(tool_cls(file_service=service, max_result_chars=max_result_chars))
    return registry
