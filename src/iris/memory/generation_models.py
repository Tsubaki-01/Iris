"""记忆生成阶段的配置、持久结果和内部批次契约。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from . import models as m


class MemoryGenerationConfig(m._Strict):
    """自动维护开关和各生成阶段的独立预算。"""
    enabled: bool = False
    flush_input_budget_tokens: int = Field(default=32000, gt=0)
    flush_output_budget_tokens: int = Field(default=8000, gt=0)
    flush_reasoning_effort: str | None = Field(default=None, min_length=1)
    dream_input_budget_tokens: int = Field(default=32000, gt=0)
    dream_output_budget_tokens: int = Field(default=8000, gt=0)

class MemoryConsumedRange(m._Frozen):
    """一次成功 flush 实际消费的稳定原文半开区间。"""
    episode_id: str
    record_id: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)

class GenerationResult(m._Frozen):
    """一次阶段执行的实际结果、成本和错误；不混入主 run usage。"""
    id: str = Field(default_factory=m._new_id)
    namespace: str
    stage: Literal["capture", "flush", "dream", "overview"]
    status: Literal["completed", "empty", "failed", "cancelled", "conflict"]
    usage: dict[str, int] = Field(default_factory=dict)
    elapsed_seconds: float = 0
    error: str | None = None
    input_ids: tuple[str, ...] = ()
    consumed_ranges: tuple[MemoryConsumedRange, ...] = ()
    counts: dict[str, int] = Field(default_factory=dict)
    item_revision: int | None = None
    has_more: bool = False
    created_at: str = Field(default_factory=m._now_iso)

@dataclass(frozen=True, slots=True)
class MemoryCycleResult:
    """一轮有界维护的真实阶段结果；空轮次不伪造生成记录。"""
    cycle_id: str
    results: tuple[GenerationResult, ...]
    has_more: bool

class MemoryCaptureSource(m._Frozen):
    """一个 lifecycle run 的持久捕获水位。"""
    lifecycle_source_id: str
    run_id: str
    session_id: str
    namespace: str
    initial_message_count: int = Field(ge=0)
    captured_until: int = Field(ge=0)
    terminal_message_count: int | None = Field(default=None, ge=0)
    outcome: str | None = None

@dataclass(frozen=True, slots=True)
class MemorySource:
    """待消费输入关联的生命周期来源，不复制运行状态。"""
    lifecycle_source_id: str
    run_id: str
    session_id: str

@dataclass(frozen=True, slots=True)
class MemoryLearningSource:
    """一个尚有原文积压的 Run，仅包含准入判定需要的短事实。"""
    source: MemorySource
    complete: bool
    admitted: bool
    has_content: bool

@dataclass(frozen=True, slots=True)
class MemoryLearningReadiness:
    """原文准入候选及待处理观察状态。"""
    sources: tuple[MemoryLearningSource, ...]
    has_unsourced: bool
    item_revision: int
    projection_revision: int | None
    has_pending_derived: bool

@dataclass(frozen=True, slots=True)
class MemoryMaintenanceScope:
    """宿主提供本轮范围，并在生成与消费前重查实际输入资格。"""
    allowed_sources: frozenset[tuple[str, str]]
    check: Callable[[tuple[MemorySource, ...]], Awaitable[bool]]
    episode_sources: frozenset[tuple[str, str]]

@dataclass(frozen=True, slots=True)
class EpisodeCursor:
    """指向不可变记录序列内下一个待处理字符。"""
    record_index: int = 0
    text_offset: int = 0

@dataclass(frozen=True, slots=True)
class EpisodeProgress:
    """不可变经历与可变 flush 处理位置的读取投影。"""
    episode: m.MemoryEpisode
    cursor: EpisodeCursor
    source_outcome: str | None = None
    source: MemorySource | None = None

@dataclass(frozen=True, slots=True)
class EpisodeSlice:
    """一次 flush 精确消费的原文半开区间。"""
    episode_id: str
    record_id: str
    start: int
    end: int
    text: str

@dataclass(frozen=True, slots=True)
class FlushCommit:
    """同一事务提交的观察、原文进度与阶段成本。"""
    namespace: str
    slices: tuple[EpisodeSlice, ...]
    observations: tuple[m.MemoryObservation, ...]
    result: GenerationResult

@dataclass(frozen=True, slots=True)
class ObservationState:
    """观察的历史处理结果，区别于当前 Item 支持关系。"""
    observation: m.MemoryObservation
    status: str
    item_id: str | None = None
    reason: str = ""

@dataclass(frozen=True, slots=True)
class DreamSnapshot:
    """一次数据库读快照中的固定输入及全部必要比较材料。"""
    namespace: str
    item_revision: int
    observations: tuple[m.MemoryObservation, ...]
    items: tuple[m.MemoryItem, ...]
    sources: tuple[MemorySource, ...] = ()

@dataclass(frozen=True, slots=True, kw_only=True)
class DreamOperation:
    """模型提出并由程序绑定新 ID 的知识修订操作。"""
    reason: str
    action: Literal["add", "update", "merge", "delete", "support"]
    target_id: str | None = None
    new_id: str | None = None
    text: str | None = None
    category: m.MemoryCategory = m.MemoryCategory.USER
    kind: m.MemoryItemKind = m.MemoryItemKind.NOTE
    evidence: tuple[m.MemoryEvidenceRef, ...] = ()
    merge_ids: tuple[str, ...] = ()

@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationResolution:
    """一个观察本次归入的主条目，或无需保留的原因。"""
    reason: str
    observation_id: str
    item_id: str | None = None

@dataclass(frozen=True, slots=True, kw_only=True)
class DreamPlan:
    """完整批次的最终条目操作和观察去向。"""
    operations: tuple[DreamOperation, ...] = ()
    resolutions: tuple[ObservationResolution, ...] = ()

@dataclass(frozen=True, slots=True)
class GenerationState:
    """当前 namespace 的持久积压和最近执行结果。"""
    namespace: str
    pending_episodes: int
    pending_observations: int
    item_revision: int
    projection_revision: int | None
    latest_results: tuple[GenerationResult, ...]
    overview_revision: int | None = None
