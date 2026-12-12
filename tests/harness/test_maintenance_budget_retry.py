"""自动维护在预算不足时保留待处理观察，宿主重启后按当前资格处理。"""

import asyncio
from pathlib import Path

import pytest

from iris.exceptions import IrisMemoryError
from iris.harness import AgentRunner, MaintenanceCoordinator, MemoryMaintenanceBinding
from iris.lifecycle import AgentRunRequest
from iris.memory import MemoryObserveInput
from iris.memory.generation_models import (
    MemoryCycleResult,
    MemoryLearningReadiness,
    MemoryMaintenanceScope,
)
from iris.message import ToolUseBlock
from iris.store import InMemoryLifecycleStore, SQLiteStore
from iris.tools import ToolCapability, ToolRegistry

from ..memory.test_generation import Provider, flush_one, service
from .fakes import StaticProvider, build_runtime, tool_response
from .test_maintenance_coordinator import configured_runner, memory_service


def _ignore_observation(payload: dict[str, object]) -> dict[str, object]:
    """按实际待处理标识完成观察，不额外写入新知识。"""
    return {
        "operations": [],
        "resolutions": [
            {
                "observation_id": payload["observations"][0]["id"],
                "target_id": None,
                "reason": "无新增知识",
            }
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [1, 32000])
async def test_reopened_host_processes_pending_observation_with_current_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    """超预算的观察保持待处理，重启后仅在预算足够时发起模型调用。"""
    original = service(tmp_path, Provider(flush_one), dream_input_budget_tokens=1)
    original.observe(MemoryObserveInput(text="本项目使用 uv"))
    await original.flush("project")
    with pytest.raises(IrisMemoryError):
        await original.dream("project")
    assert original.generation_state("project").pending_observations == 1

    provider = Provider(_ignore_observation)
    reopened = service(tmp_path, provider, dream_input_budget_tokens=budget)
    first_probe = asyncio.Event()
    read = reopened.aread_learning_readiness
    maintain = reopened.maintain_cycle
    cycles: list[MemoryCycleResult] = []

    async def observed_read(namespace: str) -> MemoryLearningReadiness:
        readiness = await read(namespace)
        first_probe.set()
        return readiness

    async def observed_cycle(
        namespace: str, *, scope: MemoryMaintenanceScope, cycle_id: str
    ) -> MemoryCycleResult:
        result = await maintain(namespace, scope=scope, cycle_id=cycle_id)
        cycles.append(result)
        return result

    monkeypatch.setattr(reopened, "aread_learning_readiness", observed_read)
    monkeypatch.setattr(reopened, "maintain_cycle", observed_cycle)
    coordinator = MaintenanceCoordinator(idle_seconds=0)
    coordinator._attach(
        MemoryMaintenanceBinding(
            service=reopened, database_path=tmp_path / "memory.db", namespace="project"
        ),
        InMemoryLifecycleStore(),
    )
    try:
        await coordinator.prepare()
        await asyncio.wait_for(first_probe.wait(), 2)
        async with asyncio.timeout(2):
            while coordinator._memory.task is not None:
                await asyncio.sleep(0)
        if budget == 1:
            assert len(cycles) == 1 and not provider.requests
            assert [(item.stage, item.status) for item in cycles[0].results] == [
                ("dream", "failed")
            ]
            assert reopened.generation_state("project").pending_observations == 1
        else:
            assert len(cycles) == len(provider.requests) == 1
            assert [(result.stage, result.status) for result in cycles[0].results] == [
                ("dream", "completed")
            ]
            assert not cycles[0].has_more
            after = reopened.generation_state("project")
            assert after.pending_observations == 0
    finally:
        await coordinator.aclose()


@pytest.mark.asyncio
async def test_pending_observation_resumes_after_lifecycle_only_waiting_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """待处理观察遵守原始会话资格，生命周期恢复即可继续整理。"""
    original = memory_service(tmp_path / "memory.db", Provider(flush_one))
    lifecycle_path = tmp_path / "lifecycle.db"
    runner = configured_runner(tmp_path, original, store=SQLiteStore(lifecycle_path))
    previous = MaintenanceCoordinator(idle_seconds=3600)
    runner.bind_maintenance(
        previous,
        memory=MemoryMaintenanceBinding(
            service=original, database_path=tmp_path / "memory.db", namespace="project"
        ),
    )
    try:
        await runner.start(AgentRunRequest(input="本项目使用 uv", session_id="shared"))
        assert (await original.flush("project")).status == "completed"
        assert original.generation_state("project").pending_observations == 1
        assert original.generation_state("project").pending_episodes == 0
        original.mirror.rebuild_from_store(original.store, "project")
    finally:
        await runner.aclose()
        await previous.aclose()

    registry = ToolRegistry()
    registry.register_function(
        lambda: "written", name="write", description="写", capabilities={ToolCapability.WRITE}
    )
    peer = AgentRunner(
        runtime=build_runtime(
            tmp_path,
            provider=StaticProvider(tool_response(ToolUseBlock(id="write", name="write"))),
            registry=registry,
        ),
        store=SQLiteStore(lifecycle_path),
    )
    provider = Provider(_ignore_observation)
    reopened = memory_service(tmp_path / "memory.db", provider)
    coordinator = MaintenanceCoordinator(idle_seconds=0)
    first_probe = asyncio.Event()
    read = reopened.aread_learning_readiness

    async def observed_read(namespace: str) -> MemoryLearningReadiness:
        readiness = await read(namespace)
        first_probe.set()
        return readiness

    monkeypatch.setattr(reopened, "aread_learning_readiness", observed_read)
    coordinator._attach(
        MemoryMaintenanceBinding(
            service=reopened, database_path=tmp_path / "memory.db", namespace="project"
        ),
        SQLiteStore(lifecycle_path),
    )
    try:
        waiting = await peer.start(AgentRunRequest(input="等待许可", session_id="shared"))
        assert waiting.pending_interaction is not None
        await coordinator.prepare()
        await asyncio.wait_for(first_probe.wait(), 2)
        async with asyncio.timeout(2):
            while coordinator._memory.task is not None:
                await asyncio.sleep(0)
        assert provider.requests == []
        before = reopened.store.read_learning_readiness("project")
        assert before.sources == () and before.has_pending_derived
        await peer.cancel(waiting.run.run_id)
        assert reopened.store.read_learning_readiness("project") == before
        async with asyncio.timeout(3):
            while reopened.generation_state("project").pending_observations:
                await asyncio.sleep(0.01)
        assert len(provider.requests) == 1
        assert reopened.generation_state("project").pending_observations == 0
    finally:
        await peer.aclose()
        await coordinator.aclose()
