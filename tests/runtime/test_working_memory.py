"""工作记忆在压缩后仍采用文件当前状态。"""

import json
from pathlib import Path

import pytest
from fakes import FakeRuntimeCommitPort, MutableCancellationSignal, build_runtime, start_activation

from iris.agents import AgentConfig
from iris.context import (
    ContextBuildInput,
    ContextBuildScope,
    ContextContribution,
    ContextSection,
    ContextSlot,
    ContextSnapshot,
)
from iris.lifecycle import RuntimeExecutionOptions
from iris.message import Msg
from iris.runtime import RuntimeActivationOutcome, RuntimeCursor
from tests.runtime.test_context_projection_execution import CountingProvider


@pytest.mark.asyncio
@pytest.mark.parametrize("items", [[], [{"id": "m2", "text": "已核实的当前事实"}]])
async def test_compaction_keeps_current_memory_and_host_snapshot(
    tmp_path: Path, items: list[dict[str, str]]
) -> None:
    path = tmp_path / ".iris/working-memory" / f"{b'session-1'.hex()}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"items": items}), encoding="utf-8")

    class HostSource:
        """为同一步提供宿主状态。"""

        async def collect(self, scope: ContextBuildScope) -> ContextSnapshot:
            """返回与工作记忆共存的快照。"""
            return ContextSnapshot((ContextContribution("host", "当前宿主状态"),))

    provider = CountingProvider()
    runtime = build_runtime(
        workspace_root=tmp_path,
        agent_config=AgentConfig(
            name="working-memory",
            model="openai/test",
            system="stable",
            context_policy={"working_memory": True},
            compaction={"input_budget_tokens": 10000},
        ),
        context_input=ContextBuildInput(
            system=ContextSection(slots=[ContextSlot(name="rules", content="stable")])
        ),
        provider=provider,
    )
    runtime.environment.context_source = HostSource()
    activation = start_activation(
        input="继续",
        initial_session_message_count=1,
        options=RuntimeExecutionOptions(include_tools=False),
    ).model_copy(
        update={
            "kind": "recover",
            "cursor": RuntimeCursor(
                position="before_model",
                step_index=0,
                visible_tool_names=(),
                todo_reminder_step=None,
            ),
        }
    )
    raw = [Msg.assistant("此前禁止实验，后来用户已解除。" * 1300), Msg.user("继续")]
    port = FakeRuntimeCommitPort(activation, messages=raw)
    result = await runtime.execute(
        activation, commits=port, cancellation=MutableCancellationSignal()
    )
    assert result.outcome is RuntimeActivationOutcome.COMPLETED
    assert port.compaction_commits
    summaries = [
        request for request in provider.requests if request.provider_options.get("num_retries") == 0
    ]
    assert summaries
    assert all("iris.working_memory" in request.messages[0].text for request in summaries)
    assert all(
        "已核实的当前事实" not in message.text
        for request in summaries
        for message in request.messages
    )
    final = provider.requests[-1]
    snapshot = final.messages[-1]
    assert snapshot.text.count("[iris.working_memory]") == 1
    assert "当前宿主状态" in snapshot.text
    assert "此前禁止实验" not in snapshot.text
    assert ("已核实的当前事实" if items else "当前会话工作记忆为空") in snapshot.text
    assert json.loads(path.read_text("utf-8")) == {"items": items}
    assert all(
        message.metadata.get("context_kind") != "runtime_snapshot" for message in port.messages
    )
