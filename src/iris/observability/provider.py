"""保持 provider 能力和业务结果的内部模型观测包装。"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

from opentelemetry import context
from opentelemetry.context import Context
from opentelemetry.trace import Span, SpanKind

from .. import message as msg
from ..exceptions import IrisProviderError
from ..providers._usage import known_usage
from ..providers.protocols import CompletionProvider, StreamingProvider, streaming_provider_for
from .service import Observability

logger = logging.getLogger(__name__)

def observe_provider(provider: CompletionProvider,
                     observability: Observability) -> CompletionProvider:
    """在启用时保留原 provider 的 complete-only 或 streaming 能力。"""
    if not observability.enabled:
        return provider
    streaming = streaming_provider_for(provider)
    if streaming is not None:
        return _StreamingProvider(provider, observability, streaming)
    return _CompletionProvider(provider, observability)

@dataclass(slots=True)
class _Call:
    """完整响应与流式调用共用的观测结果，首个终态决定结局。"""
    obs: Observability
    span: Span
    truncated: tuple[str, ...]
    outcome: str | None = None
    usage: Mapping[str, int] | None = None

    def complete(self, response: msg.LLMResponse) -> None:
        """记录完整响应，已有用量快照优先。"""
        self.outcome = "completed"
        if self.usage is None:
            self.usage = known_usage(response)
        values: dict[str, str | tuple[str, ...]] = {
            "gen_ai.provider.name": response.provider, "gen_ai.response.id": response.id,
            "gen_ai.response.model": response.model,
        }
        if response.finish_reason:
            values["gen_ai.response.finish_reasons"] = (response.finish_reason,)
        self.obs.attributes(self.span, {k: v for k, v in values.items() if v})
        self.obs.record_response(self.span, response, truncated_fields=self.truncated)
    def fail(self, error: Exception | str) -> None:
        """只在尚无终态时记录失败。"""
        if self.outcome is None:
            self.outcome = "failed"
            self.obs.error(self.span, error)

@contextmanager
def _chat(obs: Observability, request: msg.LLMRequest,
          parent: Context | None = None) -> Iterator[_Call]:
    span = obs.start_span(
        f"chat {request.model}", kind=SpanKind.CLIENT, context=parent,
        attributes={"gen_ai.operation.name": "chat", "gen_ai.request.model": request.model},
    )
    call = _Call(obs, span, obs.record_request(span, request))
    try:
        yield call
    except asyncio.CancelledError:
        call.outcome = call.outcome or "cancelled"
        raise
    except Exception as error:
        call.fail(error)
        if isinstance(error, IrisProviderError) and error.context.get("usage") is not None:
            call.usage = error.context["usage"]
        raise
    finally:
        obs.attributes(span, {"iris.model.outcome": call.outcome or "abandoned"})
        if call.usage is not None:
            keys = ("input_tokens", "output_tokens")
            usage = {f"gen_ai.usage.{k}": call.usage[k] for k in keys if k in call.usage}
            obs.attributes(span, usage)
        obs.end_span(span)

@dataclass(slots=True)
class _CompletionProvider:
    """观测非流式请求，直接委托本地估算。"""
    provider: CompletionProvider
    obs: Observability
    def estimate_input_tokens(self, request: msg.LLMRequest) -> int:
        """不采集纯本地估算。"""
        return self.provider.estimate_input_tokens(request)
    async def complete(self, request: msg.LLMRequest) -> msg.LLMResponse:
        """在专属区间内等待模型。"""
        with _chat(self.obs, request) as call:
            with self.obs.use_span(call.span):
                response = await self.provider.complete(request)
            call.complete(response)
            return response

@dataclass(slots=True)
class _StreamingProvider(_CompletionProvider):
    """在拉取和关闭时激活模型区间，交付事件前恢复调用方上下文。"""
    streaming: StreamingProvider
    def stream(self, request: msg.LLMRequest) -> AsyncIterator[msg.ModelStreamEvent]:
        """在调用时冻结父上下文。"""
        return self._stream(request, context.get_current())

    async def _stream(self, request: msg.LLMRequest,
                      parent: Context) -> AsyncIterator[msg.ModelStreamEvent]:
        obs = self.obs
        with _chat(obs, request, parent) as call:
            span = call.span
            with obs.use_span(span, context=parent):
                events = self.streaming.stream(request)
            first = True
            try:
                while True:
                    with obs.use_span(span, context=parent):
                        event = await anext(events, None)
                    if event is None:
                        call.fail("Provider stream ended without a terminal event")
                        return
                    if first:
                        first = False
                        obs.attributes(span, {"gen_ai.provider.name": event.scope.provider,
                                              "gen_ai.response.model": event.scope.model,
                                              "iris.model_stream.id": event.scope.model_stream_id})
                    if isinstance(event, msg.ModelResponseStarted):
                        obs.attributes(span, {"gen_ai.response.id": event.response_id})
                    elif isinstance(event, msg.ModelUsageUpdated):
                        call.usage = known_usage(event.usage)
                    elif call.outcome is None:
                        if isinstance(event, msg.ModelResponseCompleted):
                            call.complete(event.response)
                        elif isinstance(event, msg.ModelResponseFailed):
                            call.fail(event.error.message)
                        elif isinstance(event, msg.ModelResponseCancelled):
                            call.outcome = "cancelled"
                    yield event
            finally:
                if (close := getattr(events, "aclose", None)) is not None:
                    try:
                        with obs.use_span(span, context=parent):
                            await close()
                    except Exception:
                        logger.warning("关闭 provider stream 失败", exc_info=True)
