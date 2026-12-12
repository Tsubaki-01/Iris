"""长期记忆的公共输入、知识条目与概览模型。"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path, PureWindowsPath
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from ._query import tokenize_text


def _new_id() -> str:
    return uuid.uuid4().hex

def _now_iso() -> str:
    return datetime.now().isoformat()

class MemoryCategory(StrEnum):
    """记忆目录类别。记录记忆属于哪个业务域。"""
    USER = "user"
    FEEDBACK = "feedback"
    REFERENCE = "reference"
    TASK = "task"
    SESSION = "session"

class MemorySourceType(StrEnum):
    """记忆来源类型。"""
    MESSAGE = "message"
    TOOL_EVENT = "tool_event"
    ARTIFACT = "artifact"
    TASK = "task"
    REFERENCE = "reference"
    SDK = "sdk"
    GENERATION = "generation"

class MemoryItemKind(StrEnum):
    """长期记忆条目类型。记录记忆的类别和性质。"""
    FACT = "fact"
    PREFERENCE = "preference"
    NOTE = "note"
    SUMMARY = "summary"
    TASK_STATE = "task_state"
    CORRECTION = "correction"

class MemoryItemStatus(StrEnum):
    """长期记忆条目状态。"""
    ACTIVE = "active"
    DELETED = "deleted"
    SUPERSEDED = "superseded"

class _Strict(BaseModel):
    """记忆模型仅接受已声明的输入字段。"""
    model_config = ConfigDict(extra="forbid")

class _Frozen(_Strict):
    """持久材料及阶段结果不可变。"""
    model_config = ConfigDict(frozen=True)

class MemoryArtifactRef(BaseModel):
    """记忆关联产物的本地相对引用。"""
    path: str = Field(pattern=r"\S")
    mime_type: str = "text/plain"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("path")
    @classmethod
    def _validate_relative_path(cls, value: str) -> str:
        if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
            raise ValueError("artifact path 必须是相对路径")
        return value

class MemoryRecord(_Frozen):
    """Episode 内具有稳定标识的原始材料记录。"""
    id: str = Field(default_factory=_new_id)
    role: str = "sdk"
    text: str = ""
    source_type: MemorySourceType = MemorySourceType.SDK
    source_id: str = ""
    occurred_at: str = Field(default_factory=_now_iso)
    artifacts: tuple[MemoryArtifactRef, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)

class MemoryEpisode(_Frozen):
    """有明确材料边界的不可变经历，不代表已经提炼的知识。"""
    id: str = Field(default_factory=_new_id)
    namespace: str = Field(default="project", pattern=r"\S")
    source_type: MemorySourceType = MemorySourceType.SDK
    source_id: str = ""
    records: tuple[MemoryRecord, ...] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_now_iso)

    @field_validator("records")
    @classmethod
    def _unique_record_ids(cls, records: tuple[MemoryRecord, ...]) -> tuple[MemoryRecord, ...]:
        if len({record.id for record in records}) != len(records):
            raise ValueError("Episode 内原文记录 ID 必须唯一")
        return records

def has_learning_text(record: MemoryRecord, start: int = 0) -> bool:
    """沿用 flush refs 的非空正文与 evidence_allowed 条件。"""
    return len(record.text) > start and bool(record.metadata.get("evidence_allowed", True))

def has_remaining_content(
    episode: MemoryEpisode, record_index: int = 0, text_offset: int = 0
) -> bool:
    """判断当前字符游标之后是否还存在能进入模型提炼的证据。"""
    return any(
        has_learning_text(record, text_offset if index == record_index else 0)
        for index, record in enumerate(episode.records[record_index:], record_index)
    )

class MemoryEvidenceRef(_Frozen):
    """定位经历中一段非空原文。"""
    kind: Literal["episode"]
    source_id: str = Field(pattern=r"\S")
    record_id: str = Field(min_length=1)
    start: int = Field(default=0, ge=0)
    end: int

    @model_validator(mode="after")
    def _validate_locator(self) -> Self:
        if self.end <= self.start:
            raise ValueError("Episode 证据必须包含非空半开区间")
        return self

class MemoryObservation(_Frozen):
    """从材料中提出的不可变观察，整理进度由 store 单独持有。"""
    id: str = Field(default_factory=_new_id)
    namespace: str = Field(default="project", pattern=r"\S")
    text: str = Field(pattern=r"\S")
    applicability: str = ""
    category: MemoryCategory = MemoryCategory.USER
    kind: MemoryItemKind = MemoryItemKind.NOTE
    reason: str = Field(pattern=r"\S")
    evidence: tuple[MemoryEvidenceRef, ...] = Field(min_length=1)
    target_item_ids: tuple[str, ...] = ()
    generation_model: str = ""
    created_at: str = Field(default_factory=_now_iso)

class MemoryWriteInput(_Strict):
    """写入长期记忆的 SDK 输入。"""
    namespace: str = Field(default="project", pattern=r"\S")
    text: str = Field(pattern=r"\S")
    reason: str = Field(pattern=r"\S")
    category: MemoryCategory = MemoryCategory.USER
    kind: MemoryItemKind = MemoryItemKind.NOTE
    source_type: MemorySourceType = MemorySourceType.SDK
    source_id: str = ""
    evidence: tuple[MemoryEvidenceRef, ...] = ()
    artifacts: list[MemoryArtifactRef] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

class MemoryItem(MemoryWriteInput):
    """正式知识拓展写入内容，保存身份、生命周期及版本时间。"""
    id: str = Field(default_factory=_new_id)
    reason: str = ""
    status: MemoryItemStatus = MemoryItemStatus.ACTIVE
    superseded_by: str | None = None
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)
    deleted_at: str | None = None

@dataclass(frozen=True, slots=True)
class MemoryNamespaceState:
    """namespace 的条目版本与最后完整正文投影版本。"""
    namespace: str
    item_revision: int = 0
    projection_revision: int | None = None

@dataclass(frozen=True, slots=True)
class MemoryNamespaceSnapshot:
    """同一读事务得到的版本状态与完整 active 正式条目。"""
    state: MemoryNamespaceState
    items: tuple[MemoryItem, ...]

class MemoryItemPatch(_Strict):
    """长期记忆条目的部分更新，省略字段不修改，显式 null 不表示省略。"""
    text: str | SkipJsonSchema[None] = Field(default_factory=lambda: None, pattern=r"\S")
    category: MemoryCategory | SkipJsonSchema[None] = Field(default_factory=lambda: None)
    kind: MemoryItemKind | SkipJsonSchema[None] = Field(default_factory=lambda: None)
    status: MemoryItemStatus | SkipJsonSchema[None] = Field(default_factory=lambda: None)
    artifacts: list[MemoryArtifactRef] | SkipJsonSchema[None] = Field(default_factory=lambda: None)
    evidence: tuple[MemoryEvidenceRef, ...] | SkipJsonSchema[None] = Field(
        default_factory=lambda: None
    )
    metadata: dict[str, Any] | SkipJsonSchema[None] = Field(default_factory=lambda: None)

    @field_validator("*", mode="before")
    @classmethod
    def _reject_explicit_null(cls, value: Any) -> Any:
        """必需条目字段可省略，但显式 null 不能进入可信 patch。"""
        if value is None:
            raise ValueError("更新字段不能显式设为 null；不修改时请省略该字段")
        return value

class _ItemUpdate(MemoryItemPatch):
    """绑定宿主来源的内部更新，工具参数只开放业务字段。"""
    reason: str
    source_type: MemorySourceType
    source_id: str

class MemorySearchQuery(_Strict):
    """SDK 与工具共享的搜索输入，读取范围由调用方单独绑定。"""
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    required_terms: list[str] = Field(default_factory=list)
    categories: list[MemoryCategory] = Field(default_factory=list)
    kinds: list[MemoryItemKind] = Field(default_factory=list)
    limit: int = Field(default=8, ge=1, le=100)

    @field_validator("required_terms")
    @classmethod
    def _validate_required_terms(cls, value: list[str]) -> list[str]:
        if not all(map(tokenize_text, value)):
            raise ValueError("required_terms 中每个词组必须包含可索引字符")
        return value

@dataclass(frozen=True, slots=True)
class MemorySearchHit:
    """一条搜索命中的最小定位信息与原文片段。"""
    item_id: str
    namespace: str
    category: MemoryCategory
    kind: MemoryItemKind
    snippet: str
    is_complete: bool

@dataclass(frozen=True, slots=True)
class MemorySearchResponse:
    """按相关度排序的有限命中，以及是否仍有候选。"""
    items: tuple[MemorySearchHit, ...]
    has_more: bool

class MemoryObserveInput(_Strict):
    """独立 SDK 的经历取材输入。"""
    namespace: str = Field(default="project", pattern=r"\S")
    text: str = ""
    source_type: MemorySourceType = MemorySourceType.SDK
    source_id: str = ""
    records: tuple[MemoryRecord, ...] = ()
    artifacts: list[MemoryArtifactRef] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

class MemoryOverviewConfig(_Strict):
    """显式概览生成与后续窗口采用的独立预算配置。"""
    input_budget_tokens: int = Field(default=96000, gt=0)
    max_tokens: int = Field(default=8192, gt=0)
    system_budget_ratio: float = Field(default=0.02, gt=0, le=1)

class MemoryOverviewContent(_Strict):
    """模型一次生成的核心事实与覆盖全部已知主题的知识范围。"""
    core_facts: str
    knowledge_scope: str = Field(pattern=r"\S")

@dataclass(frozen=True, slots=True)
class MemoryOverviewDocument:
    """供窗口采用的完整概览、知识范围节和读后新鲜度。"""
    namespace: str
    path: Path
    source_revision: int | None
    text: str
    navigation: str
    warning: str | None = None

@dataclass(frozen=True, slots=True)
class MemoryOverviewGenerationResult:
    """一次显式生成的实际来源、发布结果与 provider 用量。"""
    namespace: str
    path: Path
    source_revision: int
    current_revision: int
    projection_revision: int | None
    item_count: int
    published: bool
    publication_reason: str | None
    usage: dict[str, int]
    elapsed_seconds: float
