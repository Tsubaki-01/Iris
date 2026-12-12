"""Memory 写工具立即生效，原文学习单独遵守来源会话资格。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from iris.agents import AgentConfig
from iris.harness import AgentRunner, MaintenanceCoordinator, MemoryMaintenanceBinding
from iris.hitl import QuestionInteractionResponse
from iris.lifecycle import AgentRunRequest, RunPhase
from iris.memory import MemoryWriteInput
from iris.message import LLMRequest, LLMResponse, ToolUseBlock

from .fakes import StaticProvider, text_response, tool_response
from .test_maintenance_coordinator import memory_service


class SourceGenerationProvider(StaticProvider):
    """以空操作消费合格来源，概览修复与学习请求分别计数。"""

    def __init__(self) -> None:
        super().__init__()
        self.flush_requests: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """依真实输入形状返回该领域响应，不伪造工具或捕获记录。"""
        self.requests.append(request)
        data = json.loads(request.messages[1].text)
        if "groups" in data:
            return text_response('{"core_facts":"", "knowledge_scope":"项目工作偏好"}')
        assert "records" in data
        self.flush_requests.append(request)
        return text_response('{"observations":[]}')


async def wait_for_maintenance(coordinator: MaintenanceCoordinator) -> None:
    """等到本轮真实调度与捕获通知收口，不以固定 sleep 猜模型是否执行。"""
    async with asyncio.timeout(5):
        while coordinator._memory.task is not None or any(
            resource.dirty and not resource.probe_only
            for resource in coordinator._memory.resources.values()
        ):
            await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["remember", "update", "forget"])
async def test_memory_tool_writes_immediately_but_waits_to_learn_from_run(
    tmp_path: Path, operation: str
) -> None:
    """写工具完成后即使会话等待，条目已更新，终态后才提炼原文。"""
    generation = SourceGenerationProvider()
    service = memory_service(tmp_path / "memory.db", generation)
    params: dict[str, object] = {"reason": "用户明确说明"}
    if operation == "remember":
        params["text"] = "用户偏好中文回答"
    else:
        item = service.remember(MemoryWriteInput(text="原偏好", reason="已有知识"))
        params["item_id"] = item.id
        if operation == "update":
            params["patch"] = {"text": "用户偏好中文回答"}
    provider = StaticProvider(
        tool_response(ToolUseBlock(id="memory-call", name=f"memory_{operation}", input=params)),
        tool_response(
            ToolUseBlock(id="question", name="ask_question", input={"question": "继续？"})
        ),
        text_response("已完成"),
    )
    config = AgentConfig.model_validate(
        {
            "name": "writer",
            "model": "openai/test",
            "system": "帮助用户",
            "context_policy": {"enabled": False},
            "permissions": {"workspace": str(tmp_path), "writes": "allow"},
            "memory": {"enabled": True, "generation": {"enabled": True}},
            "tools": {"builtin": [f"memory.{operation}", "human.ask"]},
        }
    )
    runner = AgentRunner.from_config(config, provider=provider, memory_service=service)
    coordinator = MaintenanceCoordinator(idle_seconds=0, min_pending_runs=1)
    runner.bind_maintenance(
        coordinator,
        memory=MemoryMaintenanceBinding(
            service=service,
            database_path=tmp_path / "memory.db",
            namespace="project",
        ),
    )
    try:
        waiting = await runner.start(AgentRunRequest(input="保存我的偏好", session_id="a"))
        assert waiting.run.phase is RunPhase.WAITING
        await wait_for_maintenance(coordinator)
        texts = [entry.text for entry in service.list_items(["project"])]
        assert texts == ([] if operation == "forget" else ["用户偏好中文回答"])
        assert generation.flush_requests == []
        assert all(request.model == "overview" for request in generation.requests)

        completed = await runner.resume(
            waiting.run.run_id,
            interaction_id=waiting.pending_interaction.interaction_id,
            response=QuestionInteractionResponse(answer="继续"),
        )
        assert completed.run.phase is RunPhase.TERMINAL
        await wait_for_maintenance(coordinator)
        assert service.generation_state("project").pending_episodes == 0
        assert len(generation.flush_requests) == 1
    finally:
        await coordinator.aclose()
        await runner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("same_run_id", [False, True])
async def test_repeated_tool_call_ids_do_not_mix_independent_sources(
    tmp_path: Path, same_run_id: bool
) -> None:
    """另一来源的同名调用正在 WAITING，仍可独立提炼 A 的经历。"""
    generation = SourceGenerationProvider()
    service = memory_service(tmp_path / "memory.db", generation)
    config = AgentConfig.model_validate(
        {
            "name": "writer",
            "model": "openai/test",
            "system": "帮助用户",
            "context_policy": {"enabled": False},
            "permissions": {"workspace": str(tmp_path), "writes": "allow"},
            "memory": {"enabled": True, "generation": {"enabled": True}},
            "tools": {"builtin": ["memory.remember", "human.ask"]},
        }
    )
    first = AgentRunner.from_config(
        config,
        memory_service=service,
        provider=StaticProvider(
            tool_response(
                ToolUseBlock(
                    id="call_1",
                    name="memory_remember",
                    input={
                        "text": "A 的事实",
                        "reason": "用户明确说明",
                    },
                )
            ),
            text_response("A 完成"),
        ),
    )
    second = AgentRunner.from_config(
        config,
        memory_service=service,
        provider=StaticProvider(
            tool_response(
                ToolUseBlock(
                    id="call_1",
                    name="memory_remember",
                    input={
                        "text": "B 的事实",
                        "reason": "用户明确说明",
                    },
                )
            ),
            tool_response(
                ToolUseBlock(id="ask", name="ask_question", input={"question": "继续？"})
            ),
            text_response("B 完成"),
        ),
    )
    coordinator = MaintenanceCoordinator(idle_seconds=0, min_pending_runs=1)
    binding = MemoryMaintenanceBinding(
        service=service,
        database_path=tmp_path / "memory.db",
        namespace="project",
    )
    first.bind_maintenance(coordinator, memory=binding)
    second.bind_maintenance(coordinator, memory=binding)
    coordinator._foreground_enter()
    try:
        await first.start(AgentRunRequest(input="A", session_id="shared", run_id="run-a"))
        waiting = await second.start(
            AgentRunRequest(
                input="B",
                session_id="shared",
                run_id="run-a" if same_run_id else "run-b",
            )
        )
    finally:
        coordinator._foreground_exit()
    try:
        assert waiting.run.phase is RunPhase.WAITING
        assert first.store.source_id != second.store.source_id
        await wait_for_maintenance(coordinator)
        assert {item.text for item in service.list_items(["project"])} == {"A 的事实", "B 的事实"}
        assert len(generation.flush_requests) == 1
        first_batch = json.loads(generation.flush_requests[0].messages[1].text)
        assert [item["text"] for item in first_batch["records"] if item["role"] == "user"] == ["A"]
        await second.resume(
            waiting.run.run_id,
            interaction_id=waiting.pending_interaction.interaction_id,
            response=QuestionInteractionResponse(answer="继续"),
        )
        await wait_for_maintenance(coordinator)
        assert len(generation.flush_requests) == 2
        assert service.generation_state("project").pending_episodes == 0
    finally:
        await coordinator.aclose()
        await first.aclose()
        await second.aclose()
