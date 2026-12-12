"""AgentRunner start-to-terminal 测试。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from iris.agents import AgentConfig
from iris.config import Config
from iris.exceptions import IrisProviderError, IrisRunConflictError, IrisRunPersistenceError
from iris.harness import AgentRunner
from iris.lifecycle import (
    AgentRunOptions,
    AgentRunRequest,
    RunEvent,
    RunEventKind,
    RunPhase,
    RunRecord,
    RunStopReason,
    RuntimeExecutionOptions,
    ToolCallPhase,
    ToolErrorPolicy,
)
from iris.message import LLMRequest, LLMResponse, Msg, ToolUseBlock
from iris.observability.service import Observability
from iris.runtime import SteeringInput
from iris.store import InMemoryLifecycleStore
from iris.tools import (
    ToolCapability,
    ToolRegistry,
)

from .fakes import (
    BlockingProvider,
    CountingAgentRuntime,
    StaticProvider,
    build_runtime,
    text_response,
    tool_response,
)


@pytest.mark.asyncio
async def test_file_runner_run_and_wait_share_durable_result(tmp_path: Path) -> None:
    """等待已有运行不重复调用模型。"""
    path = tmp_path / "agent.yaml"
    path.write_text("name: test\nmodel: openai/test\nsystem: hello\n", encoding="utf-8")
    provider = BlockingProvider()
    runner = AgentRunner.from_config_file(path, provider=provider)
    try:
        request = AgentRunRequest(input="你好", session_id="session", run_id="run")
        task = asyncio.create_task(runner.run(request))
        await asyncio.wait_for(provider.started.wait(), 5)
        waiting = asyncio.create_task(runner.wait("run"))
        await asyncio.sleep(0)
        assert not waiting.done()
        provider.release.set()
        assert await waiting == await task == runner.get_result("run")
        assert len(provider.requests) == 1
    finally:
        await runner.aclose()


def test_runner_constructor_failure_closes_unhanded_observability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    observability: tuple[Observability, InMemorySpanExporter],
) -> None:
    from iris.runtime import _assembly

    service, _ = observability
    closed: list[bool] = []
    monkeypatch.setattr(Observability, "from_config", lambda *args, **kwargs: service)
    monkeypatch.setattr(service, "_shutdown", lambda: closed.append(True))
    monkeypatch.setattr(_assembly, "get_config", lambda: Config())
    config = AgentConfig(
        name="test",
        model="openai/test",
        system="hello",
        permissions={"workspace": str(tmp_path)},
        observability={"enabled": True},
    )
    with pytest.raises(ValueError, match="observer_event_timeout_s"):
        AgentRunner.from_config(config, provider=StaticProvider(), observer_event_timeout_s=0)
    assert closed == [True]


@pytest.mark.asyncio
async def test_runner_start_returns_reloaded_terminal_result(tmp_path: Path) -> None:
    """若 runner 返回 transient engine fact，durable result/history/events 会不一致。"""
    store = InMemoryLifecycleStore()
    runtime = build_runtime(tmp_path)
    runner = AgentRunner(runtime=runtime, store=store)

    result = await runner.start(
        AgentRunRequest(input="你好", session_id="session-1", run_id="run-1")
    )

    assert result == store.load_result("run-1")
    assert result.run.phase is RunPhase.TERMINAL
    assert result.run.stop_reason is RunStopReason.COMPLETED
    assert result.assistant_message is not None
    assert result.assistant_message.text == "完成"
    assert [message.role.value for message in store.load_session("session-1").messages] == [
        "user",
        "assistant",
    ]
    assert [event.kind for event in runner.list_events("run-1")] == [
        RunEventKind.RUN_STARTED,
        RunEventKind.ACTIVATION_STARTED,
        RunEventKind.MODEL_STEP_RESERVED,
        RunEventKind.MODEL_STEP_COMMITTED,
        RunEventKind.RUN_TERMINAL,
    ]
    assert runner.get_run("run-1") == result.run
    assert runner.get_result("run-1") == result


@pytest.mark.asyncio
async def test_activation_spans_rebind_each_run_and_keep_host_parent(
    tmp_path: Path, observability: tuple[Observability, InMemorySpanExporter]
) -> None:
    """连续 Run 不继承旧业务身份；空 observer/普通结算没有重复区间。"""
    observation, exporter = observability
    runner = AgentRunner(
        runtime=build_runtime(
            tmp_path,
            provider=StaticProvider(text_response(), text_response()),
            observability=observation,
        ),
        store=InMemoryLifecycleStore(),
    )
    with observation.bind({"iris.run.id": "old", "iris.step.index": 999}):
        with observation.scope("host") as host:
            for index in (1, 2):
                await runner.start(
                    AgentRunRequest(input="input", session_id=f"s{index}", run_id=f"r{index}")
                )
                assert trace.get_current_span() is host
    spans = exporter.get_finished_spans()
    drivers = [span for span in spans if span.name == "invoke_agent runner-agent"]
    assert len(drivers) == 2
    for index, driver in enumerate(drivers, 1):
        assert driver.parent.span_id == host.get_span_context().span_id
        assert driver.attributes["iris.run.id"] == f"r{index}"
        assert driver.attributes["gen_ai.conversation.id"] == f"s{index}"
        assert driver.attributes["iris.lifecycle.source_id"] == runner.store.source_id
        assert driver.attributes["iris.activation.id"]
        assert "iris.step.index" not in driver.attributes
        assert driver.attributes["iris.run.status"] == "completed"
        assert driver.attributes["iris.driver.outcome"] == "returned"
        model = next(
            span
            for span in spans
            if span.name.startswith("chat ") and span.attributes["iris.run.id"] == f"r{index}"
        )
        assert model.parent.span_id == driver.context.span_id
        assert model.attributes["iris.step.index"] != 999
    assert not any(span.name in {"iris.run.control", "iris.observer.delivery"} for span in spans)


@pytest.mark.asyncio
async def test_observation_result_read_failure_keeps_committed_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    observability: tuple[Observability, InMemorySpanExporter],
) -> None:
    """仅为观测补读状态失败时，已完成驱动仍返回原 durable result。"""
    observation, exporter = observability
    store = InMemoryLifecycleStore()
    runner = AgentRunner(runtime=build_runtime(tmp_path, observability=observation), store=store)
    load_run = store.load_run

    def fail_after_driver_cleanup(run_id: str) -> RunRecord | None:
        if run_id not in runner._active and store.load_result(run_id) is not None:
            raise IrisRunPersistenceError("观测补读失败")
        return load_run(run_id)

    monkeypatch.setattr(store, "load_run", fail_after_driver_cleanup)
    result = await runner.start(AgentRunRequest(input="input", run_id="observed"))
    assert result == store.load_result("observed")
    assert result.run.stop_reason is RunStopReason.COMPLETED
    assert "观测 Run 结果读取失败" in caplog.text
    driver = next(
        span for span in exporter.get_finished_spans() if span.name.startswith("invoke_agent ")
    )
    assert driver.attributes["iris.driver.outcome"] == "returned"
    assert "iris.run.status" not in driver.attributes


@pytest.mark.asyncio
async def test_start_activation_records_existing_raw_history_boundary(tmp_path: Path) -> None:
    """后续 run 的原始输入和历史起点取自创建事务。"""
    runtime = CountingAgentRuntime(
        build_runtime(tmp_path, provider=StaticProvider(text_response(), text_response()))
    )
    runner = AgentRunner(runtime=runtime, store=InMemoryLifecycleStore())
    await runner.start(AgentRunRequest(input="第一轮"))
    await runner.start(AgentRunRequest(input="第二轮"))

    assert [activation.run_input for activation in runtime.activations] == ["第一轮", "第二轮"]
    assert [activation.initial_session_message_count for activation in runtime.activations] == [
        0,
        2,
    ]


@pytest.mark.asyncio
async def test_managed_start_signals_after_registration_and_relays_live_events(
    tmp_path: Path,
) -> None:
    """Managed admission 不等待 provider，且 relay 覆盖 create、commit 与 finish。"""
    provider = BlockingProvider()
    store = InMemoryLifecycleStore()
    runner = AgentRunner(runtime=build_runtime(tmp_path, provider=provider), store=store)
    activation_started = asyncio.Event()
    relayed: list[RunEvent] = []
    running = asyncio.create_task(
        runner._start_managed(
            AgentRunRequest(input="等待", session_id="session-managed", run_id="run-managed"),
            durable_event_callback=relayed.append,
            activation_started=activation_started,
        )
    )

    try:
        await asyncio.wait_for(activation_started.wait(), timeout=1)
        active = store.load_run("run-managed")
        assert active is not None and active.phase is RunPhase.ACTIVE
        assert "run-managed" in runner._active
        assert not running.done()
        await asyncio.wait_for(provider.started.wait(), timeout=1)
    finally:
        provider.release.set()
    result = await running

    assert result.run.stop_reason is RunStopReason.COMPLETED
    assert relayed == store.list_events("run-managed")
    assert len({(event.run_id, event.sequence) for event in relayed}) == len(relayed)


@pytest.mark.asyncio
async def test_runner_cancellation_does_not_rescan_collected_event_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = BlockingProvider()
    store = InMemoryLifecycleStore()
    runner = AgentRunner(runtime=build_runtime(tmp_path, provider=provider), store=store)
    relayed: list[RunEvent] = []
    running = asyncio.create_task(
        runner._start_managed(
            AgentRunRequest(input="等待", run_id="run-collector"),
            durable_event_callback=relayed.append,
        )
    )
    prior_sequence_reads = 0
    original_getattribute = RunEvent.__getattribute__

    try:
        await asyncio.wait_for(provider.started.wait(), timeout=1)
        prior_ids = {id(event) for event in relayed}

        def getattribute(event: RunEvent, name: str) -> object:
            nonlocal prior_sequence_reads
            if name == "sequence" and id(event) in prior_ids:
                prior_sequence_reads += 1
            return original_getattribute(event, name)

        with monkeypatch.context() as patch:
            patch.setattr(RunEvent, "__getattribute__", getattribute)
            runner.request_cancel("run-collector")
    finally:
        provider.release.set()
    await running

    assert prior_sequence_reads == 0
    assert relayed == store.list_events("run-collector")


@pytest.mark.asyncio
async def test_managed_start_relays_model_commit_before_steering_ack(
    tmp_path: Path,
) -> None:
    """Durable RunEvent relay 必须先于同一 steering submission 的 delivered ack。"""
    order: list[str] = []

    class RecordingSteeringPort:
        def __init__(self) -> None:
            self.input: SteeringInput | None = SteeringInput(
                submission_id="submission-1",
                message=Msg.user("新方向"),
            )

        async def claim(self, run_id: str, activation_id: str) -> SteeringInput | None:
            del run_id, activation_id
            claimed, self.input = self.input, None
            return claimed

        def acknowledge(self, submission_id: str) -> None:
            assert submission_id == "submission-1"
            order.append("acknowledge")

        def fail(self, submission_id: str, reason: str) -> None:
            raise AssertionError(f"unexpected steering failure: {submission_id} {reason}")

    def record_event(event: RunEvent) -> None:
        if event.kind is RunEventKind.MODEL_STEP_COMMITTED:
            order.append("model-step-committed")

    provider = StaticProvider(text_response("第一轮"), text_response("最终轮"))
    runner = AgentRunner(
        runtime=build_runtime(tmp_path, provider=provider),
        store=InMemoryLifecycleStore(),
    )

    result = await runner._start_managed(
        AgentRunRequest(input="开始", run_id="run-steering-order"),
        steering=RecordingSteeringPort(),
        durable_event_callback=record_event,
    )

    assert result.run.stop_reason is RunStopReason.COMPLETED
    assert order == ["model-step-committed", "acknowledge", "model-step-committed"]


@pytest.mark.asyncio
async def test_runner_maps_structured_engine_failure_to_durable_terminal(
    tmp_path: Path,
) -> None:
    """受控 provider 失败应作为结果返回，而不是逃逸异常。"""

    class FailingProvider:
        def estimate_input_tokens(self, request: LLMRequest) -> int:
            """为非计量测试返回固定输入估算。"""
            return 1

        async def complete(self, request: LLMRequest) -> LLMResponse:
            del request
            raise IrisProviderError("provider 不可用", provider="fake")

    store = InMemoryLifecycleStore()
    runner = AgentRunner(
        runtime=build_runtime(tmp_path, provider=FailingProvider()),
        store=store,
    )

    result = await runner.start(
        AgentRunRequest(input="失败", session_id="session-fail", run_id="run-fail")
    )

    assert result == store.load_result("run-fail")
    assert result.run.stop_reason is RunStopReason.FAILED
    assert result.error is not None
    assert result.error.source == "provider"
    assert (
        sum(event.kind is RunEventKind.RUN_TERMINAL for event in store.list_events("run-fail")) == 1
    )


@pytest.mark.asyncio
async def test_runner_maps_tool_stop_policy_after_durable_error_result(
    tmp_path: Path,
) -> None:
    """STOP policy 也必须先提交工具错误事实再结算 run。"""
    provider = StaticProvider(tool_response(ToolUseBlock(id="missing-1", name="missing", input={})))
    store = InMemoryLifecycleStore()
    runner = AgentRunner(
        runtime=build_runtime(tmp_path, provider=provider),
        store=store,
    )

    result = await runner.start(
        AgentRunRequest(input="调用缺失工具", run_id="run-tool-stop"),
        options=AgentRunOptions(
            runtime=RuntimeExecutionOptions(tool_error_policy=ToolErrorPolicy.STOP)
        ),
    )

    assert result.run.stop_reason is RunStopReason.FAILED
    assert result.error is not None
    assert result.error.code == "TOOL_NOT_ALLOWED"
    [tool_call] = store.list_tool_calls("run-tool-stop")
    assert tool_call.phase is ToolCallPhase.COMMITTED
    assert tool_call.result is not None and tool_call.result.is_error


@pytest.mark.asyncio
async def test_runner_returns_waiting_result_and_keeps_session_lane(tmp_path: Path) -> None:
    """waiting 必须已持久化 interaction，并继续占用 session lane。"""

    def write(value: str) -> str:
        return value

    registry = ToolRegistry()
    registry.register_function(
        write,
        description="写入",
        capabilities={ToolCapability.WRITE},
    )
    provider = StaticProvider(
        tool_response(ToolUseBlock(id="write-1", name="write", input={"value": "x"}))
    )
    store = InMemoryLifecycleStore()
    runner = AgentRunner(
        runtime=build_runtime(tmp_path, registry=registry, provider=provider),
        store=store,
    )

    result = await runner.start(
        AgentRunRequest(input="写入", session_id="session-wait", run_id="run-wait")
    )

    assert result == store.load_result("run-wait")
    assert result.run.phase is RunPhase.WAITING
    assert result.pending_interaction is not None
    assert store.load_interaction(result.pending_interaction.interaction_id) is not None
    assert "run-wait" not in runner._active
    with pytest.raises(IrisRunConflictError, match="lane"):
        await runner.start(
            AgentRunRequest(
                input="冲突",
                session_id="session-wait",
                run_id="run-wait-conflict",
            )
        )
