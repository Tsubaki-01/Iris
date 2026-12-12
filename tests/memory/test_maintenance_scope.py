"""自动维护只消费已封源且宿主允许的材料。"""

import asyncio
import json
from pathlib import Path

import pytest

from iris.memory import MemoryMaintenanceScope, MemoryService
from iris.memory.generation_models import (
    EpisodeSlice,
    FlushCommit,
    GenerationResult,
    MemoryCaptureSource,
    MemorySource,
)
from iris.memory.models import (
    MemoryEpisode,
    MemoryEvidenceRef,
    MemoryObservation,
    MemoryRecord,
)
from iris.memory.sqlite import SQLiteMemoryStore
from iris.message import LLMRequest, LLMResponse, TextBlock
from iris.prompts import PromptSource


def capture(
    store: SQLiteMemoryStore,
    run_id: str,
    *,
    terminal: bool = True,
    call_id: str = "",
    lifecycle_source_id: str = "host",
    evidence_allowed: bool = True,
) -> MemoryEpisode:
    """写入一个保留真实来源关系的捕获片段。"""
    source = MemoryCaptureSource(
        lifecycle_source_id=lifecycle_source_id,
        run_id=run_id,
        session_id=run_id,
        namespace="project",
        initial_message_count=0,
        captured_until=0,
    )
    store.register_source(source)
    episode = MemoryEpisode(
        source_id=run_id,
        records=(
            MemoryRecord(
                text="使用 uv", metadata={"call_id": call_id, "evidence_allowed": evidence_allowed}
            ),
        ),
        metadata={
            "lifecycle_source_id": lifecycle_source_id,
            "run_id": run_id,
            "session_id": run_id,
        },
    )
    sealed = source.model_copy(
        update={
            "captured_until": 1,
            "terminal_message_count": 1 if terminal else None,
            "outcome": "failed" if terminal else None,
        }
    )
    assert store.commit_capture(sealed, expected_captured_until=0, episode=episode)
    return episode


def test_scope_filters_before_limit_and_counts_only_eligible(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    capture(store, "waiting")
    capture(store, "unsealed", terminal=False)
    eligible = capture(store, "ready")
    allowed = frozenset({("host", "ready"), ("host", "unsealed")})
    progresses = store.list_pending_episodes("project", limit=1, allowed_sources=allowed)
    assert [p.episode.id for p in progresses] == [eligible.id]
    assert progresses[0].source_outcome == "failed"
    assert (
        store.generation_state(
            "project", allowed_sources=allowed, episode_sources=allowed
        ).pending_episodes
        == 1
    )
    assert {s.run_id for s in store.list_pending_sources("project")} == {
        "waiting",
        "unsealed",
        "ready",
    }


def test_mixed_observation_requires_all_sources(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    episodes = [capture(store, run) for run in ("ready", "waiting")]
    mixed = MemoryObservation(
        text="共同约定",
        reason="两次经历",
        evidence=tuple(
            MemoryEvidenceRef(kind="episode", source_id=e.id, record_id=e.records[0].id, end=5)
            for e in episodes
        ),
    )
    assert store.commit_flush(
        FlushCommit(
            "project",
            tuple(EpisodeSlice(e.id, e.records[0].id, 0, 5, "使用 uv") for e in episodes),
            (mixed,),
            GenerationResult(namespace="project", stage="flush", status="completed"),
        )
    )
    ready = frozenset({("host", "ready")})
    both = frozenset({("host", "ready"), ("host", "waiting")})
    assert store.read_dream_snapshot("project", allowed_sources=ready).observations == ()
    assert {source.run_id for source in store.list_pending_sources("project")} == {
        "ready",
        "waiting",
    }
    snapshot = store.read_dream_snapshot("project", allowed_sources=both)
    assert [o.id for o in snapshot.observations] == [mixed.id]
    assert store.generation_state("project", allowed_sources=ready).pending_observations == 0


class ScopeProvider:
    """按批次返回空提取或无修改计划，保留真实请求以验证选材。"""

    def __init__(self) -> None:
        self.requests: list[LLMRequest] = []
        self.after_model = lambda: None

    def estimate_input_tokens(self, request: LLMRequest) -> int:
        return len(request.messages[1].text)

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        data = json.loads(request.messages[1].text)
        result = (
            {"observations": []}
            if "records" in data
            else {
                "operations": [],
                "resolutions": [
                    {"observation_id": o["id"], "reason": "无需保留"} for o in data["observations"]
                ],
            }
        )
        self.after_model()
        return LLMResponse(
            provider="test", finish_reason="stop", content=[TextBlock(text=json.dumps(result))]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("has_evidence", [True, False])
async def test_flush_rechecks_actual_batch_before_consuming(
    tmp_path: Path, has_evidence: bool
) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    capture(store, "ready", evidence_allowed=has_evidence)
    provider = ScopeProvider()
    memory = MemoryService(
        store,
        generation_provider=provider,
        generation_model="test",
        prompt_source=PromptSource.initialize(tmp_path),
    )
    checks: list[tuple[MemorySource, ...]] = []

    async def check(sources: tuple[MemorySource, ...]) -> bool:
        checks.append(sources)
        return len(checks) == 1

    scope = MemoryMaintenanceScope(
        frozenset({("host", "ready")}), check, episode_sources=frozenset({("host", "ready")})
    )
    with pytest.raises(asyncio.CancelledError):
        await memory.flush("project", scope=scope)
    assert len(checks) == 2 and checks[0] == checks[1]
    assert checks[0][0].run_id == "ready"
    assert len(provider.requests) == int(has_evidence)
    assert memory.generation_state("project").pending_episodes == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["before_retry", "during_retry"])
async def test_truncated_flush_rechecks_scope_and_cancellation_on_retry(
    tmp_path: Path, boundary: str
) -> None:
    class TruncatedProvider(ScopeProvider):
        """首轮截断后，第二轮模拟前台取消。"""

        async def complete(self, request: LLMRequest) -> LLMResponse:
            response = await super().complete(request)
            if len(self.requests) == 1:
                return response.model_copy(
                    update={
                        "finish_reason": "length",
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "total_tokens": 15,
                    }
                )
            raise asyncio.CancelledError

    store = SQLiteMemoryStore(tmp_path / "memory.db")
    capture(store, "ready")
    provider = TruncatedProvider()
    memory = MemoryService(
        store,
        generation_provider=provider,
        generation_model="test",
        prompt_source=PromptSource.initialize(tmp_path),
    )
    checks: list[tuple[MemorySource, ...]] = []

    async def check(sources: tuple[MemorySource, ...]) -> bool:
        checks.append(sources)
        return boundary != "before_retry" or len(checks) == 1

    allowed = frozenset({("host", "ready")})
    scope = MemoryMaintenanceScope(allowed, check, episode_sources=allowed)
    with pytest.raises(asyncio.CancelledError):
        await memory.flush("project", scope=scope)
    assert len(checks) == 2 and checks[0] == checks[1]
    assert len(provider.requests) == (1 if boundary == "before_retry" else 2)
    progress = store.list_pending_episodes("project")[0]
    assert progress.cursor.record_index == 0 and progress.cursor.text_offset == 0
    state = memory.generation_state("project")
    assert state.pending_observations == 0
    assert state.latest_results[0].status == "cancelled"
    assert state.latest_results[0].usage["total_tokens"] == 15
    assert state.latest_results[0].consumed_ranges == ()


@pytest.mark.asyncio
async def test_dream_rechecks_sources_after_model(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    episode = capture(store, "ready")
    evidence = MemoryEvidenceRef(
        kind="episode", source_id=episode.id, record_id=episode.records[0].id, end=5
    )
    observation = MemoryObservation(text="使用 uv", reason="约定", evidence=(evidence,))
    assert store.commit_flush(
        FlushCommit(
            "project",
            (EpisodeSlice(episode.id, episode.records[0].id, 0, 5, "使用 uv"),),
            (observation,),
            GenerationResult(namespace="project", stage="flush", status="completed"),
        )
    )
    provider = ScopeProvider()
    memory = MemoryService(
        store,
        generation_provider=provider,
        generation_model="test",
        prompt_source=PromptSource.initialize(tmp_path),
    )
    allowed = frozenset({("host", "ready")})

    async def check(sources: tuple[MemorySource, ...]) -> bool:
        assert sources == (MemorySource("host", "ready", "ready"),)
        return not provider.requests

    with pytest.raises(asyncio.CancelledError):
        await memory.dream("project", scope=MemoryMaintenanceScope(allowed, check, allowed))
    assert len(provider.requests) == 1
    assert memory.generation_state("project").pending_observations == 1
