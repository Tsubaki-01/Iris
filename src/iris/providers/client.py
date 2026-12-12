"""Provider 双协议调用客户端。"""
import json
from collections.abc import AsyncGenerator, Mapping
from typing import Any, Literal
from uuid import uuid4

import litellm
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from .. import exceptions as errors
from ..exceptions import IrisProviderError
from ..message.llm import LLMRequest, LLMResponse
from ..message.streaming import ModelStreamEvent, ModelStreamScope
from ._chat_completions_streaming import ChatCompletionsStreamAccumulator
from ._responses_streaming import ResponsesStreamAccumulator
from ._stream_utils import StreamAccumulator, close_raw_stream, failed_before_start
from .chat_completions import ChatCompletionsAdapter
from .responses import ResponsesAdapter


class ProviderClient(BaseModel):
    """Provider 双协议调用层。"""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    provider: str
    litellm_provider: str | None = None
    api_style: Literal["responses", "chat_completions"] = "responses"
    api_key: str
    base_url: str | None = None
    timeout: float | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    _adapter: ResponsesAdapter | ChatCompletionsAdapter = PrivateAttr()
    _accumulator_type: type[StreamAccumulator] = PrivateAttr()
    def model_post_init(self, context: Any) -> None:
        """构造时选定协议，后续请求不重新选择或回退。"""
        if self.api_style == "responses":
            self._adapter = ResponsesAdapter()
            self._accumulator_type = ResponsesStreamAccumulator
        else:
            self._adapter = ChatCompletionsAdapter()
            self._accumulator_type = ChatCompletionsStreamAccumulator

    def estimate_input_tokens(self, request: LLMRequest) -> int:
        """从所选协议的实际输入投影本地计量输入，不发起生成请求。"""
        transport = self.litellm_provider or self.provider
        model = request.model.removeprefix(f"{transport}/")
        try:
            projection = self._adapter.token_count_projection(request, transport=transport)
            count = litellm.token_counter(model=model, **projection)
            if request.response_format is not None:
                fmt = self._adapter.format_for_count(request.response_format)
                text = json.dumps(fmt, ensure_ascii=False)
                count += litellm.token_counter(model=model, text=text)
            return count
        except Exception as exc:
            raise self._map_provider_error(exc) from exc
    async def complete(self, request: LLMRequest) -> LLMResponse:
        """发送选定协议的非流式请求并返回标准响应。"""
        if request.stream:
            raise IrisProviderError("complete() 不支持 stream=True，请使用 stream() 接口",
                                    provider=self.provider)
        try:
            response = await self._adapter.invoke(self._to_adapter_kwargs(request))
            return self._adapter.parse_response(self._as_mapping(response), provider=self.provider)
        except Exception as exc:
            raise self._map_provider_error(exc) from exc

    async def stream(self, request: LLMRequest) -> AsyncGenerator[ModelStreamEvent, None]:
        """发送选定协议的流式请求并产出标准事件。"""
        if not request.stream:
            raise IrisProviderError("stream() 不支持 stream=False", provider=self.provider)
        scope = ModelStreamScope(model_stream_id=f"model-stream-{uuid4().hex}",
                                 provider=self.provider, model=request.model, attempt=1)
        try:
            kwargs = self._to_adapter_kwargs(request)
            kwargs["stream"] = True
            raw_stream = await self._adapter.invoke(kwargs)
        except Exception as exc:
            yield failed_before_start(scope=scope, error=self._map_provider_error(exc))
            return
        accumulator = self._accumulator_type(scope=scope, as_mapping=self._as_mapping)
        try:
            async for chunk in raw_stream:
                for event in accumulator.feed(chunk):
                    yield event
                if accumulator.terminal_emitted:
                    return
            for event in accumulator.finish():
                yield event
        except Exception as exc:
            for event in accumulator.failure_events(self._map_provider_error(exc)):
                yield event
        finally:
            await close_raw_stream(raw_stream)

    def _to_adapter_kwargs(self, request: LLMRequest) -> dict[str, Any]:
        transport = self.litellm_provider or self.provider
        model = request.model
        if model.partition("/")[0] != transport:
            model = f"{transport}/{model}"
        kwargs = self._adapter.encode_request(request, transport=transport)
        kwargs.update(model=model, api_key=self.api_key)
        if self.base_url:
            kwargs["api_base"] = self.base_url
        if self.headers:
            kwargs["extra_headers"] = self.headers
        for name in ("temperature", "top_p"):
            value = getattr(request, name)
            if value is not None:
                kwargs[name] = value
        timeout = request.timeout if request.timeout is not None else self.timeout
        if timeout is not None:
            kwargs["timeout"] = timeout
        if "num_retries" in request.provider_options:
            kwargs["num_retries"] = request.provider_options["num_retries"]
        return kwargs

    def _map_provider_error(self, exc: Exception) -> IrisProviderError:
        if isinstance(exc, IrisProviderError):
            return exc
        status = getattr(exc, "status_code", None)
        if not isinstance(status, int):
            status = getattr(getattr(exc, "response", None), "status_code", None)
        name = type(exc).__name__
        error: type[IrisProviderError] = IrisProviderError
        if status in (401, 403) or name in {"AuthenticationError", "PermissionDeniedError"}:
            error = errors.IrisAuthenticationError
        elif status == 429 or name in {"RateLimitError", "RouterRateLimitError"}:
            error = errors.IrisRateLimitExceededError
        elif status == 408 or name in {"APIConnectionError", "APITimeoutError"}:
            error = errors.IrisAPIConnectionError
        return error(str(exc) or "provider API 调用失败", provider=self.provider,
                     status_code=status if isinstance(status, int) else None)
    def _as_mapping(self, value: Any) -> Mapping[str, Any]:
        """在响应边界将 dict 或 LiteLLM/Pydantic 对象转换为 Mapping。"""
        if isinstance(value, Mapping):
            return value
        if hasattr(value, "model_dump"):
            dumped = value.model_dump()
            return dumped if isinstance(dumped, Mapping) else {}
        return {}
