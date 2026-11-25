"""主入口的工作记忆更新与逐步快照。"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from iris.agents import AgentConfig
from iris.harness import AgentRunner, AgentRunRequest
from iris.message import ToolUseBlock
from iris.prompts import PromptSource

from .fakes import StaticProvider, text_response, tool_response


@pytest.mark.asyncio
async def test_tool_update_next_step_and_next_run(tmp_path: Path) -> None:
    provider = StaticProvider(
        tool_response(
            ToolUseBlock(
                id="add",
                name="update_working_memory",
                input={"changes": [{"op": "add", "text": "用户要求中文"}]},
            )
        ),
        text_response("已记住"),
        text_response("继续"),
        text_response("新会话"),
    )
    runner = AgentRunner.from_config(
        AgentConfig(
            name="test",
            model="openai/test",
            system="按用户要求工作",
            context_policy={"working_memory": True},
            permissions={"workspace": str(tmp_path), "writes": "allow"},
        ),
        provider=provider,
    )
    try:
        first = await runner.start(AgentRunRequest(input="以后用中文", session_id="s42"))
        assert first.run.stop_reason.value == "completed"
        assert "当前会话工作记忆为空" in provider.requests[0].messages[-1].text
        path = tmp_path / ".iris/working-memory/733432.json"
        item = json.loads(path.read_text("utf-8"))["items"][0]
        assert item["text"] in provider.requests[1].messages[-1].text
        assert item["id"] in provider.requests[1].messages[-1].text
        await runner.start(AgentRunRequest(input="继续", session_id="s42"))
        assert item["text"] in provider.requests[2].messages[-1].text
        await runner.start(AgentRunRequest(input="你好", session_id="other"))
        assert "当前会话工作记忆为空" in provider.requests[3].messages[-1].text
        assert all(
            message.metadata.get("context_kind") != "runtime_snapshot"
            for message in runner.get_session("s42").messages
        )
        provider.responses.extend(
            [
                tool_response(
                    ToolUseBlock(
                        id="remove",
                        name="update_working_memory",
                        input={"changes": [{"op": "remove", "id": item["id"]}]},
                    )
                ),
                text_response("已撤销"),
            ]
        )
        await runner.start(AgentRunRequest(input="解除中文要求", session_id="s42"))
        assert "当前会话工作记忆为空" in provider.requests[-1].messages[-1].text
        assert item["text"] not in provider.requests[-1].messages[-1].text
        assert json.loads(path.read_text("utf-8")) == {"items": []}
    finally:
        await runner.aclose()


def test_working_memory_requires_context_policy() -> None:
    with pytest.raises(ValidationError, match="working_memory"):
        AgentConfig(
            name="test",
            model="openai/test",
            context_policy={"enabled": False, "working_memory": True},
        )


def test_compaction_template_switch(tmp_path: Path) -> None:
    prompts = PromptSource.initialize(tmp_path).snapshot()
    enabled = prompts.render("compaction", {"working_memory_enabled": True})
    disabled = prompts.render("compaction", {"working_memory_enabled": False})
    assert "iris.working_memory" in enabled
    assert "iris.working_memory" not in disabled


@pytest.mark.asyncio
async def test_disabled_does_not_register_or_read_memory(tmp_path: Path) -> None:
    path = tmp_path / ".iris/working-memory/733432.json"
    path.parent.mkdir(parents=True)
    path.write_text("{broken", encoding="utf-8")
    provider = StaticProvider(text_response("完成"))
    runner = AgentRunner.from_config(
        AgentConfig(
            name="test",
            model="openai/test",
            system="工作",
            permissions={"workspace": str(tmp_path)},
        ),
        provider=provider,
    )
    try:
        result = await runner.start(AgentRunRequest(input="工作", session_id="s42"))
        assert result.run.stop_reason.value == "completed"
        assert all(tool.name != "update_working_memory" for tool in provider.requests[0].tools)
        assert "iris.working_memory" not in provider.requests[0].messages[-1].text
    finally:
        await runner.aclose()
