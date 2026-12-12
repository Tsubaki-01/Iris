"""Responses 展示增量与原生终态解析。"""
from ..exceptions import IrisProviderError, IrisProviderStreamInterruptedError
from ..exceptions import IrisProviderStreamProtocolError as ProtocolError
from ..message import ModelBlockDelta, ModelStreamEvent
from ._stream_utils import Payload, StreamAccumulator
from ._usage import parse_usage
from .responses import ResponsesMapper

_TEXT_EVENTS = {"response.output_text": ("text", "content_index", "text"),
                "response.refusal": ("text", "content_index", "refusal"),
                "response.reasoning_text": ("thinking", "content_index", "text"),
                "response.reasoning_summary_text": ("thinking", "summary_index", "text")}

def _output_index(event: Payload) -> int:
    value = event.get("output_index")
    if not isinstance(value, int) or value < 0:
        raise ProtocolError("Responses output_index 必须为非负整数")
    return value

class ResponsesStreamAccumulator(StreamAccumulator):
    """增量用于展示，最终响应仅取原生 response.output。"""
    def _consume(self, event: Payload) -> None:
        kind = event.get("type")
        if not isinstance(kind, str):
            raise ProtocolError("Responses event 缺少 type")
        response = self.mapping(event.get("response"))
        self.response_id = response.get("id") or self.response_id
        self._start()
        if kind in {"response.completed", "response.failed", "response.incomplete"}:
            if response.get("status") != kind.removeprefix("response."):
                raise ProtocolError("Responses event 与 response.status 不一致")
            parsed = ResponsesMapper().parse_response(response, provider=self.scope.provider)
            for block in self.blocks.values():
                self._close(block)
            self._complete(parsed)
        elif kind == "error":
            usage = event.get("usage")
            raise IrisProviderError(
                "Responses stream 返回 error", status="error",
                reason=f"{event.get('code') or 'error'}: {event.get('message', '')}",
                **({"usage": parse_usage(usage)} if usage is not None else {}),
            )
        elif kind == "response.output_item.added":
            item = self.mapping(event.get("item"))
            if item.get("type") == "function_call":
                key = (_output_index(event), "function_call", 0)
                if key not in self.blocks and (not item.get("id") or not item.get("call_id")):
                    raise ProtocolError("工具参数事件缺少对应 function_call item")
                block = self._block(key, "tool_call", item.get("id"), item.get("call_id"))
                # added 仅提供工具身份，参数由 delta/done 累积。
                if name := item.get("name"):
                    self._emit(ModelBlockDelta, block=block.ref, channel="tool_name",
                               delta=name, snapshot=name)
        elif kind == "response.output_item.done":
            index = _output_index(event)
            for key, block in self.blocks.items():
                if key[0] == index:
                    self._close(block)
        else:
            prefix, _, suffix = kind.rpartition(".")
            if suffix in {"delta", "done"}:
                self._fragment(event, prefix, suffix)

    def _fragment(self, event: Payload, prefix: str, suffix: str) -> None:
        if prefix == "response.function_call_arguments":
            key = (_output_index(event), "function_call", 0)
            if key not in self.blocks:
                raise ProtocolError("工具参数事件缺少对应 function_call item")
            block = self.blocks[key]
            channel, field = "tool_arguments", "arguments"
        elif prefix in _TEXT_EVENTS:
            channel, index_field, field = _TEXT_EVENTS[prefix]
            key = (_output_index(event), prefix, event.get(index_field, 0))
            block = self._block(key, channel, f"{event.get('item_id') or key[0]}:{prefix}:{key[2]}")
        else:
            return
        if suffix == "delta":
            delta = event.get("delta")
            if not isinstance(delta, str):
                raise ProtocolError("Responses 文本增量必须是字符串")
            self._append(block, channel, delta)
        else:
            text = event.get(field)
            if not isinstance(text, str) or not text.startswith(block.snapshot):
                raise ProtocolError("Responses done 内容与已发送增量不一致")
            self._append(block, channel, text[len(block.snapshot):])
            self._close(block)
    def finish(self) -> tuple[ModelStreamEvent, ...]:
        """EOF 不能替代原生终态。"""
        if not self.terminal_emitted:
            raise IrisProviderStreamInterruptedError("Responses stream 在原生终态前结束")
        return ()
