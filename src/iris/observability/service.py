"""统一的 OTel 记录与上下文操作，不接管业务执行和权威状态。"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import INVALID_SPAN, Span, SpanKind, Status, StatusCode, TracerProvider
from opentelemetry.util.types import AttributeValue

from ..exceptions import IrisCancellationRequestedError, IrisConfigError
from . import content
from .config import AgentObservabilityConfig, ObservabilityExportConfig

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider

    from ..message import LLMRequest, LLMResponse
    from ..tools.base import ToolResult

_logger = logging.getLogger(__name__)
_ASSOCIATION = otel_context.create_key("iris.observability.association")

@contextmanager
def _attached(context: Context) -> Iterator[None]:
    token = None
    try:
        token = otel_context.attach(context)
    except Exception:
        _logger.exception("观测上下文绑定失败")
    try:
        yield
    finally:
        if token is not None:
            otel_context.detach(token)

class Observability:
    """构建期固定策略与标准 OTel 服务；共享使用者不拥有 SDK。"""
    def __init__(self, capture_config: AgentObservabilityConfig | None = None,
                 tracer_provider: TracerProvider | None = None, *,
                 owned_provider: SDKTracerProvider | None = None) -> None:
        self._config = capture_config if capture_config is not None else AgentObservabilityConfig()
        self._tracer = tracer_provider.get_tracer("iris") if tracer_provider else None
        self._owned_provider = owned_provider
    @property
    def enabled(self) -> bool:
        """返回固定的采集开关，区别于某次 span 的采样结果。"""
        return self._config.enabled

    @classmethod
    def from_config(cls, capture_config: AgentObservabilityConfig,
                    export_config: ObservabilityExportConfig, *,
                    tracer_provider: TracerProvider | None = None) -> Observability:
        """借用宿主 provider 或自建私有 SDK，不注册 OTel global。"""
        if not capture_config.enabled:
            return cls(capture_config)
        if tracer_provider is not None:
            return cls(capture_config, tracer_provider)
        if not export_config.traces_endpoint:
            raise IrisConfigError("启用 observability 需要 traces_endpoint 或 tracer_provider")
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
        except ImportError as exc:
            raise IrisConfigError("启用 OTLP 导出需要安装 iris[observability]") from exc
        provider = SDKTracerProvider(
            resource=Resource.create({"service.name": export_config.service_name}),
            shutdown_on_exit=False,
        )
        try:
            exporter = OTLPSpanExporter(endpoint=export_config.traces_endpoint,
                                        headers=export_config.headers,
                                        timeout=export_config.timeout_seconds)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            return cls(capture_config, provider, owned_provider=provider)
        except Exception as exc:
            provider.shutdown()
            raise IrisConfigError("observability 导出配置初始化失败") from exc

    def start_span(self, name: str, *,
                   kind: SpanKind = SpanKind.INTERNAL, context: Context | None = None,
                   attributes: Mapping[str, AttributeValue] | None = None) -> Span:
        """开始标准 span；记录失败不阻断业务。"""
        if self._tracer is None:
            return INVALID_SPAN
        try:
            values = dict(self.association(context=context))
            values.update(attributes or {})
            return self._tracer.start_span(name, context=context, kind=kind, attributes=values)
        except Exception:
            _logger.exception("观测 span 创建失败")
            return INVALID_SPAN
    def end_span(self, span: Span) -> None:
        """结束已创建区间，不覆盖业务返回或异常。"""
        try:
            span.end()
        except Exception:
            _logger.exception("观测 span 结束失败")
    def use_span(self, span: Span, *,
                 context: Context | None = None) -> AbstractContextManager[None]:
        """仅在模型执行期间激活 span。"""
        if not self.enabled or span is INVALID_SPAN:
            return nullcontext()
        return _attached(trace.set_span_in_context(span, context))

    @contextmanager
    def scope(self, name: str, *, kind: SpanKind = SpanKind.INTERNAL,
              attributes: Mapping[str, AttributeValue] | None = None) -> Iterator[Span]:
        """组合标准 span 操作；领域结果仍由调用 owner 提供。"""
        if not self.enabled:
            yield INVALID_SPAN
            return
        span = self.start_span(name, kind=kind, attributes=attributes)
        try:
            with self.use_span(span):
                yield span
        except IrisCancellationRequestedError:
            raise
        except Exception as exc:
            self.error(span, exc)
            raise
        finally:
            self.end_span(span)
    def bind(self, attributes: Mapping[str, AttributeValue],
             *, replace: bool = False) -> AbstractContextManager[None]:
        """在唯一 OTel 私有键内绑定不可变关联。"""
        if not self.enabled:
            return nullcontext()
        values = dict(attributes) if replace else {**self.association(), **attributes}
        return _attached(otel_context.set_value(_ASSOCIATION, MappingProxyType(values)))
    def association(self, *, context: Context | None = None) -> Mapping[str, AttributeValue]:
        """读取已有不可变关联，供 owner 识别当前区间，不另存执行状态。"""
        if not self.enabled:
            return {}
        return cast(Mapping[str, AttributeValue],
                    otel_context.get_value(_ASSOCIATION, context) or {})
    def detached(self) -> AbstractContextManager[None]:
        """清空延后工作的 OTel 上下文，保留其他 Python ContextVars。"""
        return _attached(Context()) if self.enabled else nullcontext()
    def attributes(self, span: Span, values: Mapping[str, AttributeValue]) -> None:
        """记录现有事实，不验证已类型化的业务值。"""
        try:
            if span.is_recording():
                span.set_attributes(values)
        except Exception:
            _logger.exception("观测属性记录失败")
    def event(self, span: Span, name: str, values: Mapping[str, AttributeValue]) -> None:
        """记录由领域 owner 提供的少量结果或决定事件。"""
        try:
            if span.is_recording():
                span.add_event(name, values)
        except Exception:
            _logger.exception("观测事件记录失败")

    def maintenance_result(self, kind: str, stage: str, status: str,
                           *, revision_id: str | None = None) -> None:
        """将领域结果记录到当前维护区间；独立 SDK 不产生维护事件。"""
        if self.association().get("iris.maintenance.kind") != kind:
            return
        span = trace.get_current_span()
        attributes = {"iris.maintenance.kind": kind, "iris.maintenance.stage": stage,
                      "iris.maintenance.status": status}
        if revision_id is not None:
            attributes["iris.maintenance.revision_id"] = revision_id
        self.event(span, "iris.maintenance.result", attributes)
        if status == "failed":
            self.error(span, f"{kind}.{stage}: failed")
    def error(self, span: Span, error: BaseException | str) -> None:
        """标记真实失败；取消和正常等待由 owner 单独分类。"""
        try:
            if span.is_recording():
                span.set_status(Status(StatusCode.ERROR, str(error)))
        except Exception:
            _logger.exception("观测错误状态记录失败")

    def _capture(self, span: Span, project: Callable[[int], dict[str, AttributeValue]],
                 previous: tuple[str, ...] = ()) -> tuple[str, ...]:
        try:
            if self._config.capture_content and span.is_recording():
                values = project(self._config.max_content_chars)
                key = "iris.content.truncated_fields"
                truncated = tuple(cast(list[str], values.get(key, [])))
                if previous:
                    values[key] = [*previous, *truncated]
                span.set_attributes(values)
                return truncated
        except Exception:
            _logger.exception("观测正文投影失败")
        return ()
    def record_request(self, span: Span, request: LLMRequest) -> tuple[str, ...]:
        """记录请求并返回截断字段。"""
        return self._capture(span, lambda n: content.request_attributes(request, n))
    def record_response(self, span: Span, response: LLMResponse, *,
                        truncated_fields: tuple[str, ...] = ()) -> None:
        """合并请求与响应的截断字段。"""
        self._capture(span, lambda n: content.response_attributes(response, n), truncated_fields)
    def record_tool(self, span: Span, arguments: dict[str, Any],
                    result: ToolResult | None = None) -> None:
        """按采集策略记录工具参数和已有结果。"""
        self._capture(span, lambda n: content.tool_attributes(arguments, result, n))
    def _shutdown(self) -> None:
        """关闭尚未移交或正常退出的自建 SDK；借用 provider 不动。"""
        provider, self._owned_provider = self._owned_provider, None
        if provider is not None:
            try:
                provider.shutdown()
            except Exception:
                _logger.exception("观测 SDK 关闭失败")
    async def aclose(self) -> None:
        """在线程执行自建 SDK 的同步排空与关闭。"""
        if self._owned_provider is not None:
            await asyncio.to_thread(self._shutdown)
