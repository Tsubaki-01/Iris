"""固定投影与高低水位的完整请求行为。"""

from collections.abc import Callable

import pytest

from iris.agents import ContextPolicyConfig
from iris.lifecycle import SessionToolResultProjection
from iris.message import LLMRequest, Msg
from iris.runtime._context_projection import ContextProjectionResult, project_context_request
from iris.runtime._request_measurement import measure_request

from .test_context_projection import _batch


def _plan(
    raw: list[Msg],
    estimate: Callable[[LLMRequest], int],
    *,
    high: int = 80000,
    low: int = 60000,
    projections: tuple[SessionToolResultProjection, ...] = (),
    tools: bool = True,
    optional: bool = False,
) -> ContextProjectionResult:
    request = LLMRequest(
        model="test",
        messages=[Msg.system("rules"), *raw],
        tools=[{"name": "context_read", "input_schema": {}}] if tools else [],
    )
    if optional:
        request.tools.append(type(request.tools[0])(name="optional", input_schema={}))
    return project_context_request(
        measure_request(request, estimate),
        source_indices={id(message): index for index, message in enumerate(raw)},
        config=ContextPolicyConfig(preserve_recent_tool_groups=1, old_result_preview_chars=0),
        trigger_tokens=high,
        target_tokens=low,
        projections=projections,
        estimate_input_tokens=estimate,
        select_optional=True,
        optional_tool_names=("optional",) if optional else (),
    )


def test_prune_releases_a_batch_to_low_water() -> None:
    """跨过高水位后继续裁到低水位，保留下一批的增长余量。"""
    bodies = [str(index) * 2000 for index in range(5)]
    raw = [
        message for index, body in enumerate(bodies) for message in _batch(body, call_id=str(index))
    ]

    def estimate(request: LLMRequest) -> int:
        return 20000 + 10000 * sum(
            result.text in bodies for message in request.messages for result in message.tool_results
        )

    planned = _plan(raw, estimate, high=64000, low=48000)
    assert planned.measured.input_tokens == 40000
    assert len(planned.additions) == 3
    assert [entry.message_index for entry in planned.additions] == [1, 3, 5]


@pytest.mark.parametrize("tools", [True, False])
def test_replay_survives_lower_pressure_and_new_duplicate(tools: bool) -> None:
    """低压力、无回读和新重复结果均不改变已经采用的文字。"""
    body = "observation" * 300
    raw = [*_batch(body, call_id="a"), *_batch(body, call_id="b")]

    def estimate(request: LLMRequest) -> int:
        return 10000 + 40000 * sum(
            result.text == body for message in request.messages for result in message.tool_results
        )

    first = _plan(raw, estimate)
    assert len(first.additions) == 1
    assert "result:1:0" in first.additions[0].text
    assert "result:3:0" not in first.additions[0].text
    replay = _plan(
        [*raw, *_batch(body, call_id="c")],
        estimate,
        high=200000,
        low=150000,
        projections=first.additions,
        tools=tools,
    )
    assert replay.additions == ()
    assert replay.measured.request.messages[2].tool_results[0].text == first.additions[0].text


def test_exhausted_candidates_below_high_water_are_adopted() -> None:
    """81% 到 65% 的批次可采用，无需为了达到 60% 再生成摘要。"""
    body = "older" * 400
    raw = [*_batch(body, call_id="old"), *_batch("recent", call_id="new")]

    def estimate(request: LLMRequest) -> int:
        return 65000 + 16000 * (request.messages[2].tool_results[0].text == body)

    planned = _plan(raw, estimate)
    assert planned.measured.input_tokens == 65000
    assert len(planned.additions) == 1


@pytest.mark.parametrize(
    "base,expected_additions,keep_tool", [(50000, 1, True), (70000, 1, False), (85000, 0, False)]
)
def test_tool_removal_follows_prune_and_failed_batch_returns_only_old_view(
    base: int, expected_additions: int, keep_tool: bool
) -> None:
    """正文优先保住工具前缀；组合仍超额时丢弃未采用正文，保留工具选择。"""
    body = "older" * 400
    raw = [*_batch(body, call_id="old"), *_batch("recent", call_id="new")]

    def estimate(request: LLMRequest) -> int:
        return (
            base
            + 20000 * (request.messages[2].tool_results[0].text == body)
            + 10000 * any(tool.name == "optional" for tool in request.tools)
        )

    planned = _plan(raw, estimate, optional=True)
    assert len(planned.additions) == expected_additions
    assert any(tool.name == "optional" for tool in planned.measured.request.tools) == keep_tool
    if not expected_additions:
        assert planned.measured.request.messages[2].tool_results[0].text == body
