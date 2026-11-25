"""会话工作记忆的 JSON 文件、批量更新和动态上下文投影。"""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ..exceptions import IrisContextError, IrisTemplateError
from ..prompts import PromptSnapshot
from .source import ContextContribution


class WorkingMemoryItem(BaseModel):
    """一条带稳定身份的当前会话信息。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(min_length=1)
    text: str = Field(pattern=r"\S")


class WorkingMemory(BaseModel):
    """文件读取边界解析出的完整当前状态。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    items: tuple[WorkingMemoryItem, ...] = ()

    @model_validator(mode="after")
    def _unique_ids(self) -> "WorkingMemory":
        if len({item.id for item in self.items}) != len(self.items):
            raise ValueError("工作记忆条目 ID 重复")
        return self


class AddWorkingMemory(BaseModel):
    """新增条目，由程序分配身份。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    op: Literal["add"]
    text: str = Field(pattern=r"\S")


class ReplaceWorkingMemory(BaseModel):
    """替换一个已知条目的正文。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    op: Literal["replace"]
    id: str = Field(min_length=1)
    text: str = Field(pattern=r"\S")


class RemoveWorkingMemory(BaseModel):
    """删除一个已知条目。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    op: Literal["remove"]
    id: str = Field(min_length=1)


WorkingMemoryChange = Annotated[
    AddWorkingMemory | ReplaceWorkingMemory | RemoveWorkingMemory, Field(discriminator="op")
]


def _path(workspace_root: Path, session_id: str) -> Path:
    return workspace_root / ".iris" / "working-memory" / f"{session_id.encode('utf-8').hex()}.json"


def read_working_memory(workspace_root: Path, session_id: str) -> WorkingMemory:
    """读取当前会话文件，首次使用返回空表。"""
    path = _path(workspace_root, session_id)
    try:
        return WorkingMemory.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return WorkingMemory()
    except (OSError, UnicodeError, ValidationError) as exc:
        raise IrisContextError("读取工作记忆失败", path=str(path), error=str(exc)) from exc


def update_working_memory(
    workspace_root: Path, session_id: str, changes: list[WorkingMemoryChange]
) -> None:
    """应用已解析的整批操作，成功后一次替换会话文件。"""
    current = read_working_memory(workspace_root, session_id)
    items = {item.id: item for item in current.items}
    for change in changes:
        if change.op == "add":
            item = WorkingMemoryItem.model_construct(id=uuid4().hex, text=change.text)
            items[item.id] = item
        else:
            if change.id not in items:
                raise IrisContextError(f"条目 {change.id} 不存在，本次修改未保存。")
            if change.op == "remove":
                del items[change.id]
            else:
                items[change.id] = WorkingMemoryItem.model_construct(id=change.id, text=change.text)
    updated = WorkingMemory.model_construct(items=tuple(items.values()))
    path = _path(workspace_root, session_id)
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(updated.model_dump_json(indent=2))
        os.replace(temporary, path)
    except OSError as exc:
        raise IrisContextError("保存工作记忆失败", path=str(path), error=str(exc)) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def render_working_memory(
    memory: WorkingMemory, prompt_snapshot: PromptSnapshot
) -> ContextContribution:
    """渲染完整状态和统一维护规则。"""
    try:
        text = prompt_snapshot.render("working_memory_context", {"items": memory.items})
    except IrisTemplateError as exc:
        raise IrisContextError("工作记忆模板渲染失败", error=str(exc)) from exc
    return ContextContribution("iris.working_memory", text, required=True)
