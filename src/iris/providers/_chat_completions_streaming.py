"""Chat Completions 分片校验和响应组装。"""
import json
from collections.abc import Callable
from typing import Any

from .. import message as msg
from ..exceptions import IrisProviderError, IrisProviderStreamInterruptedError
from ..exceptions import IrisProviderStreamProtocolError as ProtocolError
from ._stream_utils import Block, Payload, StreamAccumulator
from ._usage import known_usage, parse_usage
from .chat_completions import chat_reasoning_field


def _string(data: Payload, key: str) -> str:
    value = data.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ProtocolError(f"{key} 必须是字符串")
    return value

def _tool(block: Block) -> msg.ToolUseBlock:
    if not block.name:
        raise ProtocolError("tool call缺少完整name")
    try:
        arguments = json.loads(block.snapshot)
    except json.JSONDecodeError as exc:
        raise ProtocolError("tool arguments不是合法JSON object") from exc
    if not isinstance(arguments, dict):
        raise ProtocolError("tool arguments必须是JSON object")
    return msg.ToolUseBlock(id=block.ref.block_id, name=block.name, input=arguments)

class ChatCompletionsStreamAccumulator(StreamAccumulator):
    """在 finish_reason 处完成块，读取尾包用量后于 EOF 结算。"""
    def __init__(self, *, scope: msg.ModelStreamScope,
                 as_mapping: Callable[[Any], Payload]) -> None:
        super().__init__(scope=scope, as_mapping=as_mapping)
        self._identity: dict[str, str] = {}
        self._finish_reason = self._refusal = ""
        self._reasoning_field: str | None = None
        self._usage: msg.ModelUsageSnapshot | None = None
        self._tools: list[msg.ToolUseBlock] = []
    def _object(self, data: Payload, key: str) -> Payload:
        raw = data.get(key)
        if raw is None:
            return {}
        result = self.mapping(raw)
        if not result and raw != {}:
            raise ProtocolError(f"{key} 不是可解析的 mapping")
        return result

    def _consume(self, chunk: Payload) -> None:
        if not chunk:
            raise ProtocolError("provider chunk 不是可解析的 mapping")
        for key in ("id", "model", "object"):
            value = _string(chunk, key)
            if value and self._identity.setdefault(key, value) != value:
                raise ProtocolError(f"{key} 在chunks之间不一致")
        self.response_id = self._identity.get("id", self.response_id)
        choices = chunk.get("choices")
        if choices is not None and (not isinstance(choices, list) or len(choices) > 1):
            raise ProtocolError("Iris 只支持单 choice 列表")
        choice = self.mapping(choices[0]) if choices else {}
        if choices and (not choice or choice.get("index", 0) != 0):
            raise ProtocolError("stream choice 必须为 index 0 的 mapping")
        if chunk.get("usage") is not None:
            try:
                usage = parse_usage(self._object(chunk, "usage"), chat_completions=True)
                self._usage = msg.ModelUsageSnapshot(**usage)
            except (TypeError, ValueError) as exc:
                raise ProtocolError("usage token字段无效") from exc
        self._start()
        if choice:
            self._choice(choice)
        if chunk.get("usage") is not None:
            self._emit(msg.ModelUsageUpdated, usage=self._usage)

    def _choice(self, choice: Payload) -> None:
        delta = self._object(choice, "delta")
        self._refusal += _string(delta, "refusal")
        field = chat_reasoning_field(delta)
        if field is not None:
            self._reasoning_field = field
        for kind, key in (("thinking", field), ("text", "content")):
            if key and (value := _string(delta, key)):
                scope = self.scope
                block_id = f"{scope.model_stream_id}:block:{scope.attempt}:{len(self.blocks)}"
                self._append(self._block((0, kind, 0), kind, block_id), kind, value)
        calls = delta.get("tool_calls")
        if calls is not None:
            if not isinstance(calls, list):
                raise ProtocolError("tool_calls delta 必须是list")
            for call in calls:
                self._tool_delta(self.mapping(call))
        reason = _string(choice, "finish_reason")
        # 用量尾包允许空 choice，但不得再出现语义增量。
        if self._finish_reason and (self._pending or reason):
            raise ProtocolError("finish reason 后不得再出现语义 choice")
        if reason:
            self._finish_reason = reason
            if reason in {"stop", "tool_calls"}:
                for block in self.blocks.values():
                    if block.ref.kind == "tool_call":
                        self._tools.append(_tool(block))
                    self._close(block)

    def _tool_delta(self, call: Payload) -> None:
        index = call.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ProtocolError("tool call index 必须是非负整数")
        if call.get("type") not in (None, "", "function"):
            raise ProtocolError("只支持function tool call")
        raw_id = _string(call, "id")
        call_id = raw_id or f"{self.scope.model_stream_id}:tool:{self.scope.attempt}:{index}"
        block = self._block((index, "tool_call", 0), "tool_call", call_id, call_id)
        if raw_id and raw_id != block.ref.tool_call_id:
            raise ProtocolError("tool call id在fragments之间不一致")
        if block.completed:
            raise ProtocolError("completed tool block后仍收到delta")
        function = self.mapping(call.get("function") or {})
        self._append(block, "tool_name", _string(function, "name"))
        self._append(block, "tool_arguments", _string(function, "arguments"))
    def _failure_usage(self, error: IrisProviderError) -> msg.ModelUsageSnapshot | None:
        return self._usage.model_copy(update={"complete": True}) if self._usage else None

    def finish(self) -> tuple[msg.ModelStreamEvent, ...]:
        """仅在收到合法结束原因后将已完成块组装成响应。"""
        if self.terminal_emitted:
            raise ProtocolError("provider terminal 已生成")
        if not self._finish_reason:
            raise IrisProviderStreamInterruptedError("provider stream 在 finish reason 前结束")
        if self._refusal:
            raise IrisProviderError("Chat 拒绝生成回答", status="refusal")
        if self._finish_reason not in {"stop", "tool_calls"}:
            raise IrisProviderError("Chat stream 响应未完成", status=self._finish_reason)
        raw = self._identity.get("object", "").removesuffix(".chunk")
        metadata: dict[str, Any] = {"raw_object": raw or "chat.completion"}
        if self._reasoning_field is not None:
            metadata["chat_completions"] = {"reasoning_field": self._reasoning_field}
        text = self.blocks.get((0, "text", 0))
        thinking = self.blocks.get((0, "thinking", 0))
        content: list[msg.ContentBlock] = [msg.TextBlock(text=text.snapshot)] if text else []
        content.extend(self._tools)
        self._complete(msg.LLMResponse(
            provider=self.scope.provider, id=self.response_id,
            model=self._identity.get("model", self.scope.model), content=content,
            finish_reason="tool_calls" if self._tools else "stop", metadata=metadata,
            reasoning=thinking.snapshot if thinking else "",
            **(known_usage(self._usage) if self._usage else {}),
        ))
        return self._publish()
