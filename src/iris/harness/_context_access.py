"""有界读取与搜索当前会话的原文和工具产物。"""
import json
from dataclasses import dataclass
from pathlib import Path

from ..exceptions import IrisToolExecutionError, IrisToolValidationError
from ..lifecycle import LifecycleStore
from ..message import (
    ContentBlock,
    ImageBlock,
    Msg,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    image_reference_text,
)
from ..tools import ToolArtifact, WorkspacePolicy
from ..tools import context_access as ctx

_SOURCE = "CONTEXT_SOURCE_UNAVAILABLE"
_REPRESENTATION = "CONTEXT_REPRESENTATION_UNAVAILABLE"


def _text(block: ContentBlock) -> str:
    if isinstance(block, TextBlock):
        return block.text
    if isinstance(block, ImageBlock):
        return image_reference_text(block)
    if isinstance(block, ToolUseBlock):
        return json.dumps(block.input, ensure_ascii=False, sort_keys=True)
    return "\n".join(map(_text, block.content))


def _message_text(message: Msg) -> str:
    lines = [f"role={message.role.value} sender={message.sender}"]
    for i, block in enumerate(message.blocks):
        lines.append(f"[block {i} {block.type}]")
        if isinstance(block, ToolUseBlock):
            lines.append(f"{block.name} call_id={block.id}")
        elif isinstance(block, ToolResultBlock):
            lines.append(f"{block.name} call_id={block.tool_use_id} is_error={block.is_error}")
        lines.append(_text(block))
    return "\n".join(lines)


def _read_file(path: Path, root: Path, offset: int, limit: int) -> str:
    try:
        resolved = WorkspacePolicy().resolve_path(str(path), workspace_root=root)
        with resolved.open("r", encoding="utf-8", newline="") as source:
            while offset and (chunk := source.read(min(offset, 8192))):
                offset -= len(chunk)
            return source.read(limit + 1)
    except (OSError, UnicodeError, IrisToolValidationError) as exc:
        raise IrisToolExecutionError("已保存的工具材料不可读取", code=_SOURCE) from exc


@dataclass(slots=True)
class ContextAccess:
    """通过 Runner 的存储按会话读取已提交材料。"""
    store: LifecycleStore

    def read(
        self, session_id: str, params: ctx.ContextReadInput, workspace_root: Path,
    ) -> ctx.ContextReadPage:
        """按 Unicode 字符读取一页，文件最多多读一个字符判断后续页。"""
        kind, index, *rest = params.ref.split(":")
        page = self.store.read_session_messages(session_id, start=int(index), limit=1)
        if not page.items:
            raise IrisToolExecutionError("原文引用不在当前会话中", code=_SOURCE)
        message = page.items[0][1]
        offset, limit = params.offset, params.limit
        raw = params.representation == "raw"
        if kind == "message":
            if raw:
                raise IrisToolExecutionError("message 引用没有 raw 表示", code=_REPRESENTATION)
            fragment = _message_text(message)[offset : offset + limit + 1]
        else:
            blocks, i = message.blocks, int(rest[0])
            if i >= len(blocks) or not isinstance(blocks[i], ToolResultBlock):
                raise IrisToolExecutionError("引用不对应工具结果块", code=_SOURCE)
            block = blocks[i]
            path = None
            if "artifact" in block.metadata:
                artifact = ToolArtifact.model_validate(block.metadata["artifact"])
                path = artifact.path if raw else artifact.text_path
            if raw and path is None:
                raise IrisToolExecutionError("该结果没有原生 artifact", code=_REPRESENTATION)
            fragment = (_read_file(path, workspace_root, offset, limit) if path is not None
                        else _text(block)[offset : offset + limit + 1])
        content = fragment[:limit]
        return ctx.ContextReadPage(params.ref, params.representation, offset,
                                   offset + len(content), len(fragment) > limit, content)

    def search(self, session_id: str, params: ctx.ContextSearchInput) -> ctx.ContextSearchPage:
        """每条消息只返回首个命中，不读取外部文件。"""
        page = self.store.read_session_messages(session_id, start=params.after, limit=200)
        matches, after, query = [], params.after, params.query.casefold()
        for i, message in page.items:
            after = i + 1
            for j, block in enumerate(message.blocks):
                text = _text(block)
                position = text.casefold().find(query)
                if position < 0:
                    continue
                # casefold 可能扩展字符，先将命中位置还原到原文。
                start = 0
                while position > 0:
                    position -= len(text[start].casefold())
                    start += 1
                start = max(0, start - 40)
                ref = f"result:{i}:{j}" if isinstance(block, ToolResultBlock) else f"message:{i}"
                name = block.name if isinstance(block, ToolUseBlock | ToolResultBlock) else ""
                matches.append(ctx.ContextSearchHit(ref, message.role.value, name,
                                                    text[start : start + 240]))
                break
            if len(matches) == params.limit:
                break
        return ctx.ContextSearchPage(tuple(matches), after, after < page.total_count)
