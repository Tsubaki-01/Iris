"""确定性减载与原文摘要、memory 专用额度的集成边界。"""

from math import ceil
from pathlib import Path
from typing import Any

import pytest
from fakes import (
    FakeProvider,
    FakeRuntimeCommitPort,
    MutableCancellationSignal,
    build_runtime,
    start_activation,
)

from iris.agents import AgentConfig
from iris.context import ContextBuildInput, ContextSection, ContextSlot
from iris.exceptions import IrisProviderError
from iris.harness._context_access import ContextAccess
from iris.lifecycle import (
    RuntimeExecutionOptions,
    SessionContextWindow,
    SessionToolResultProjection,
)
from iris.memory import MemoryService, SQLiteMemoryStore
from iris.message import (
    ImageBlock,
    ImageFileRef,
    LLMRequest,
    LLMResponse,
    Msg,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from iris.runtime import RuntimeActivationOutcome
from iris.runtime._tool_context import select_tool_context
from iris.store import InMemoryLifecycleStore
from iris.tools import ToolRegistry, ToolResult
from iris.tools.context_access import ContextReadTool


def _batch(text: str, call_id: str) -> list[Msg]:
    return [
        Msg.assistant([ToolUseBlock(id=call_id, name="read", input={"path": "x"})]),
        Msg.tool_result(
            tool_use_id=call_id,
            name="read",
            content=text,
            metadata={"extra": {"context_retention": "observation", "context_tool_name": "read"}},
        ),
    ]


class CountingProvider:
    """每次计量完整工具/schema及正文，摘要与主响应均可控。"""

    def __init__(self) -> None:
        self.requests: list[LLMRequest] = []
        self.estimates: list[LLMRequest] = []

    def estimate_input_tokens(self, request: LLMRequest) -> int:
        self.estimates.append(request)
        return len(str(request.tools)) + sum(
            len(
                block.text
                if isinstance(block, ToolResultBlock)
                else block.text
                if isinstance(block, TextBlock)
                else str(block.input)
            )
            for message in request.messages
            for block in message.blocks
        )

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(
            provider="test",
            finish_reason="stop",
            content=[
                TextBlock(
                    text="summary" if request.provider_options.get("num_retries") == 0 else "done"
                )
            ],
        )


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ContextReadTool(ContextAccess(InMemoryLifecycleStore())))
    return registry


@pytest.mark.asyncio
async def test_images_remain_visible_across_ordinary_tool_steps(tmp_path: Path) -> None:
    """主请求不会按看图次数移走图片，用户图和已提交工具图持续随历史发送。"""
    ref = ImageFileRef(path=tmp_path / "plot.png", mime_type="image/png", width=40, height=20)
    image = ImageBlock(original=ref, model=ref)
    provider = FakeProvider(
        [
            LLMResponse(
                provider="test",
                finish_reason="tool_calls",
                content=[ToolUseBlock(id=call_id, name="capture")],
            )
            for call_id in ("first", "second")
        ]
        + [LLMResponse(provider="test", finish_reason="stop", content=[TextBlock(text="done")])]
    )

    def capture() -> ToolResult:
        """返回已有图片引用，不执行文件副作用。"""
        return ToolResult(tool_use_id="", tool_name="capture", content=[image])

    registry = ToolRegistry()
    registry.register_function(capture)
    runtime = build_runtime(
        workspace_root=tmp_path,
        agent_config=AgentConfig(name="images", model="openai/test", system="rules"),
        context_input=ContextBuildInput(
            system=ContextSection(slots=[ContextSlot(name="rules", content="rules")])
        ),
        provider=provider,
        tool_registry=registry,
    )
    activation = start_activation().model_copy(update={"run_input": [image]})
    port = FakeRuntimeCommitPort(activation)
    result = await runtime.execute(
        activation, commits=port, cancellation=MutableCancellationSignal()
    )
    assert result.outcome is RuntimeActivationOutcome.COMPLETED
    assert len(provider.requests) == 3 and port.compaction_commits == []
    for index, request in enumerate(provider.requests):
        assert [
            block
            for message in request.messages
            for block in message.blocks
            if isinstance(block, ImageBlock)
        ] == [image]
        assert [
            part
            for message in request.messages
            for block in message.tool_results
            for part in block.content
            if isinstance(part, ImageBlock)
        ] == [image] * index
    assert len(port.tool_commits) == 2


@pytest.mark.asyncio
async def test_remaining_pressure_summarizes_raw_body_and_accepts_final_projection(
    tmp_path: Path,
) -> None:
    provider = CountingProvider()
    raw = [
        *_batch("result-A-full-prefix" + "A" * 3000, "a"),
        *_batch("result-B-full-prefix" + "B" * 3000, "b"),
        *_batch("result-C-full-prefix" + "C" * 3000, "c"),
    ]
    runtime = build_runtime(
        workspace_root=tmp_path,
        agent_config=AgentConfig.model_validate(
            {
                "name": "summary",
                "model": "openai/test",
                "system": "rules",
                "compaction": {"input_budget_tokens": 10000},
            }
        ),
        context_input=ContextBuildInput(
            system=ContextSection(slots=[ContextSlot(name="rules", content="fixed" * 800)])
        ),
        provider=provider,
        tool_registry=_registry(),
    )
    activation = start_activation(input="continue", initial_session_message_count=len(raw))
    port = FakeRuntimeCommitPort(activation, messages=raw)
    result = await runtime.execute(
        activation, commits=port, cancellation=MutableCancellationSignal()
    )
    assert result.outcome is RuntimeActivationOutcome.COMPLETED
    summaries = [
        request for request in provider.requests if request.provider_options.get("num_retries") == 0
    ]
    assert summaries and len(port.compaction_commits) == 1
    material = "\n".join(request.messages[1].text for request in summaries)
    assert "result-A-full-prefix" in material
    assert "历史正文已移出当前窗口" not in material
    assert any(
        "历史正文已移出当前窗口" in block.text
        for request in provider.estimates
        for message in request.messages
        for block in message.tool_results
    )
    assert (
        provider.estimate_input_tokens(provider.requests[-1])
        <= runtime.environment.agent_config.compaction.trigger_tokens
    )
    assert port.messages[: len(raw)] == raw


@pytest.mark.asyncio
async def test_memory_delta_uses_unpruned_history_then_final_window_is_reduced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import iris.runtime.runtime as runtime_module

    full = SessionContextWindow(memory_overview="FULL" * 1000, mode="full")
    navigation = SessionContextWindow(memory_overview="NAV" * 30, mode="navigation")

    async def windows(**kwargs: Any) -> tuple[SessionContextWindow, SessionContextWindow]:
        return full, navigation

    monkeypatch.setattr(runtime_module, "load_context_windows", windows)
    provider = CountingProvider()
    raw = [*_batch("body" * 750, "a"), *_batch("body" * 750, "b")]
    config = AgentConfig.model_validate(
        {
            "name": "memory-boundary",
            "model": "openai/test",
            "system": "rules",
            "context_policy": {"preserve_recent_tool_groups": 0},
        }
    )
    runtime = build_runtime(
        workspace_root=tmp_path,
        agent_config=config,
        context_input=ContextBuildInput(
            system=ContextSection(slots=[ContextSlot(name="rules", content="fixed")])
        ),
        provider=provider,
        tool_registry=_registry(),
        memory_service=MemoryService(SQLiteMemoryStore(tmp_path / "memory.db")),
    )
    base, _ = runtime._build_model_request(
        history=[*raw, Msg.user("continue")],
        options=RuntimeExecutionOptions(),
        context_window=SessionContextWindow(),
        tool_selection=select_tool_context(
            runtime.environment.tool_bridge.tool_view,
            None,
            include_tools=True,
            tool_choice=None,
        ),
    )
    baseline = provider.estimate_input_tokens(base)
    runtime.environment.agent_config = config.model_copy(
        update={
            "compaction": config.compaction.model_copy(
                update={"input_budget_tokens": ceil((baseline + 50) / 0.8)}
            )
        }
    )
    activation = start_activation(input="continue", initial_session_message_count=len(raw))
    port = FakeRuntimeCommitPort(activation, messages=raw)
    result = await runtime.execute(
        activation, commits=port, cancellation=MutableCancellationSignal()
    )
    assert result.outcome is RuntimeActivationOutcome.COMPLETED
    assert port.context_window.memory_overview == navigation.memory_overview
    assert port.context_window.mode == navigation.mode
    assert len(port.projection_commits) == 1
    assert len(provider.requests) == 1 and not port.compaction_commits
    actual = provider.requests[0]
    assert actual.messages[0].text.endswith(navigation.memory_overview)
    assert any(
        "重复正文已折叠" in block.text
        for message in actual.messages
        for block in message.tool_results
    )
    assert (
        provider.estimate_input_tokens(actual)
        < runtime.environment.agent_config.compaction.trigger_tokens
    )
    full_trials = [
        request
        for request in provider.estimates
        if full.memory_overview in request.messages[0].text
    ]
    assert full_trials
    assert all(
        sum(len(message.tool_results) for message in request.messages) == 2
        for request in full_trials
    )
    assert all(
        block.text == "body" * 750
        for request in full_trials
        for message in request.messages
        for block in message.tool_results
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "commit", "provider"])
async def test_main_request_follows_adoption_and_failure_keeps_the_right_window(
    tmp_path: Path, failure: str | None
) -> None:
    """81%→65% 不调用摘要；发送前已提交，提交失败不发送，provider 失败不回滚。"""
    body = "original observation" * 100
    raw = [message for name in ("a", "b", "c") for message in _batch(body, name)]

    class Provider(CountingProvider):
        """模拟候选耗尽但已解除压力的完整请求计量。"""

        def estimate_input_tokens(self, request: LLMRequest) -> int:
            results = [block for message in request.messages for block in message.tool_results]
            return 6500 + 1600 * (results[0].text == body)

        async def complete(self, request: LLMRequest) -> LLMResponse:
            assert request.provider_options.get("num_retries") != 0
            assert len(port.projection_commits) == 1
            entry = port.context_window.result_projections[0]
            assert request.messages[2].tool_results[0].text == entry.text
            if failure == "provider":
                self.requests.append(request)
                raise IrisProviderError("provider failed")
            return await super().complete(request)

    provider = Provider()
    runtime = build_runtime(
        workspace_root=tmp_path,
        agent_config=AgentConfig(
            name="projection",
            model="openai/test",
            system="rules",
            compaction={"input_budget_tokens": 10000},
        ),
        context_input=ContextBuildInput(
            system=ContextSection(slots=[ContextSlot(name="rules", content="fixed")])
        ),
        provider=provider,
        tool_registry=_registry(),
    )
    activation = start_activation(initial_session_message_count=len(raw))
    port = FakeRuntimeCommitPort(
        activation,
        messages=raw,
        fail_at="commit_context_projection" if failure == "commit" else None,
    )
    result = await runtime.execute(
        activation, commits=port, cancellation=MutableCancellationSignal()
    )
    assert not port.compaction_commits
    assert port.messages[: len(raw)] == raw
    if failure == "commit":
        assert result.outcome is RuntimeActivationOutcome.FAILED
        assert provider.requests == [] and port.context_window.result_projections == ()
    else:
        assert len(provider.requests) == 1
        assert len(port.context_window.result_projections) == 1
        assert result.outcome is (
            RuntimeActivationOutcome.FAILED if failure else RuntimeActivationOutcome.COMPLETED
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("with_memory", [False, True])
@pytest.mark.parametrize("summary_failure", [False, True])
async def test_compaction_keeps_only_uncovered_fixed_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_memory: bool, summary_failure: bool
) -> None:
    """摘要读原文；两个窗口采用分支均保留尾部固定文字，失败不发布候选。"""
    import iris.runtime.runtime as runtime_module

    raw = [*_batch("A" * 2000, "a"), Msg.assistant("old history" * 1500), *_batch("B" * 2000, "b")]
    entries = tuple(
        SessionToolResultProjection(
            message_index=index, block_index=0, text=f"fixed result:{index}:0"
        )
        for index in (1, 4)
    )
    adopted = SessionContextWindow(result_projections=entries)

    async def windows(**kwargs: Any) -> tuple[SessionContextWindow, SessionContextWindow]:
        window = SessionContextWindow(memory_overview="new memory", mode="full")
        return window, window

    monkeypatch.setattr(runtime_module, "load_context_windows", windows)

    class Provider(CountingProvider):
        async def complete(self, request: LLMRequest) -> LLMResponse:
            response = await super().complete(request)
            if summary_failure and request.provider_options.get("num_retries") == 0:
                return response.model_copy(update={"content": []})
            return response

    provider = Provider()
    runtime = build_runtime(
        workspace_root=tmp_path,
        agent_config=AgentConfig(
            name="projection",
            model="openai/test",
            system="rules",
            compaction={"input_budget_tokens": 10000},
        ),
        context_input=ContextBuildInput(
            system=ContextSection(slots=[ContextSlot(name="rules", content="fixed")])
        ),
        provider=provider,
        tool_registry=_registry(),
        memory_service=MemoryService(SQLiteMemoryStore(tmp_path / "memory.db"))
        if with_memory
        else None,
    )
    activation = start_activation(initial_session_message_count=len(raw))
    port = FakeRuntimeCommitPort(activation, messages=raw)
    port.context_window = adopted
    result = await runtime.execute(
        activation, commits=port, cancellation=MutableCancellationSignal()
    )
    summaries = [
        request for request in provider.requests if request.provider_options.get("num_retries") == 0
    ]
    assert summaries and not port.projection_commits
    assert "A" * 2000 in "\n".join(request.messages[1].text for request in summaries)
    assert port.messages[: len(raw)] == raw
    if summary_failure:
        assert result.outcome is RuntimeActivationOutcome.FAILED
        assert port.context_window == adopted and port.compaction_commits == []
    else:
        assert result.outcome is RuntimeActivationOutcome.COMPLETED, result.error
        assert port.compaction.covered_message_count == 3
        assert port.context_window.result_projections == entries[1:]
        assert [
            block.text
            for message in provider.requests[-1].messages
            for block in message.tool_results
        ] == [entries[1].text]
