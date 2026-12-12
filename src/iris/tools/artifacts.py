"""工具结果正文与显式文件产物的本地存储。"""

import json
import mimetypes
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from ..exceptions import IrisToolExecutionError
from ..message import DataBlock, ImageBlock, TextBlock, image_reference_text
from ._paths import safe_path_segment
from .base import ToolArtifact, ToolExecutionContext, ToolResult


class ToolArtifactStore:
    """将工具结果正文和发布文件副本写入 `.iris/tool-results`。"""

    def __init__(
        self, root: Path, preview_chars: int = 8000, *,
        preview_mode: Literal["head", "head_tail"] = "head",
    ) -> None:
        """初始化 artifact 存储目录。"""
        self.root = root
        self.preview_chars, self.preview_mode = preview_chars, preview_mode

    def persist_file(self, tool_use_id: str, source: Path, *, preview: str) -> ToolArtifact:
        """分块复制已解析源文件，完整关闭后交付独立副本；失败删除本次半成品。"""
        created = False
        try:
            path = self._new_path(tool_use_id, source.suffix)
            with source.open("rb") as original, path.open("xb") as output:
                created = True
                shutil.copyfileobj(original, output, length=1024 * 1024)
                size = output.tell()
            mime_type = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        except (OSError, ValueError) as exc:
            if created:
                try:
                    path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    raise IrisToolExecutionError(
                        "ARTIFACT_ERROR: 复制失败且部分副本无法删除"
                    ) from cleanup_error
            raise IrisToolExecutionError("ARTIFACT_ERROR: 复制发布文件失败") from exc
        return ToolArtifact(path=path, mime_type=mime_type, size_bytes=size, preview=preview)

    def _new_path(self, tool_use_id: str, suffix: str) -> Path:
        """统一生成当前 store 下尚未写入的唯一结果路径。"""
        root = self.root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        filename = f"{safe_path_segment(tool_use_id)}-{uuid4().hex}{suffix}"
        path = (root / filename).resolve()
        path.relative_to(root)
        return path

    def persist_json(
        self, tool_use_id: str, payload: Mapping[str, Any], *, preview: str
    ) -> ToolArtifact:
        """严格序列化完整 MCP 结果；序列化或落盘失败统一报告 artifact 错误。"""
        try:
            content = json.dumps(dict(payload), ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise IrisToolExecutionError("ARTIFACT_ERROR: MCP 结果无法序列化") from exc
        return self._persist_text(
            tool_use_id, content, suffix=".mcp.json", mime_type="application/json", preview=preview
        )

    def _persist_text(
        self, tool_use_id: str, content: str, *, suffix: str, mime_type: str, preview: str
    ) -> ToolArtifact:
        """复用单一路径编码和写入边界。"""
        try:
            path = self._new_path(tool_use_id, suffix)
            with path.open("xb") as output:
                size = output.write(content.encode("utf-8"))
        except (OSError, ValueError) as exc:
            raise IrisToolExecutionError("ARTIFACT_ERROR: 写入工具 artifact 失败") from exc
        return ToolArtifact(path=path, mime_type=mime_type, size_bytes=size, preview=preview)

    def persist_if_large(self, result: ToolResult, *, max_chars: int) -> ToolResult:
        """必要时将工具结果落盘，并把模型内容替换为预览说明。"""
        content = result.model_content
        if len(content) <= max_chars:
            return result

        preview = _preview_text(content, self.preview_chars, self.preview_mode)
        image_refs = "\n".join(
            image_reference_text(block) for block in result.content if isinstance(block, ImageBlock)
        )
        saved_content = f"{image_refs}\n\n{content}" if image_refs else content
        text_artifact = self._persist_text(
            result.tool_use_id, saved_content, suffix=".model.txt" if result.artifact else ".txt",
            mime_type="text/plain", preview=preview,
        )
        artifact = (result.artifact or text_artifact).model_copy(
            update={"text_path": text_artifact.path}
        )

        suffix = (
            f"\n\n[工具 {result.tool_name} 结果已截断，已保存的工具结果正文：{text_artifact.path}。"
            "可读取该文件查看已保存正文。建议将 .iris/ 加入 .gitignore。]"
        )
        if result.artifact is not None:
            suffix += f"\n[原生结果：{artifact.path}]"
        if len(suffix) + _prefix_chars(result) > max_chars:
            raise IrisToolExecutionError("ARTIFACT_ERROR: 工具结果额度不足以容纳完整回读提示")
        limited = truncate_tool_result(
            result, max_chars=max_chars, preview_chars=self.preview_chars,
            suffix=suffix, preview_mode=self.preview_mode,
        )
        limited.artifact = artifact
        limited.metadata = {**result.metadata, "gitignore_hint": "建议将 .iris/ 加入 .gitignore"}
        return limited

def _prefix_chars(result: ToolResult) -> int:
    return len(f"Error[{result.error.code}]: ") if result.is_error and result.error else 0

def truncate_tool_result(
    result: ToolResult, *, max_chars: int, preview_chars: int, suffix: str,
    preview_mode: Literal["head", "head_tail"] = "head",
) -> ToolResult:
    """按最终正文预算裁剪，保留错误码和调用方提供的完整取回提示。"""
    error = result.error if result.is_error else None
    prefix_chars = _prefix_chars(result)
    body = result.model_content[prefix_chars:]
    available = max(0, max_chars - len(suffix) - prefix_chars)
    message = _preview_text(body, min(preview_chars, available), preview_mode) + suffix
    # 只替换首个文本位置，保持它前后的图片顺序。
    content: list[DataBlock] = [b for b in result.content if isinstance(b, ImageBlock)]
    index = next((i for i, b in enumerate(result.content) if isinstance(b, TextBlock)), 0)
    content.insert(index, TextBlock(text=message))
    return result.model_copy(update={
        "content": content, "hook_feedback": (),
        "error": error.model_copy(update={"message": message}) if error else result.error,
    })

def _preview_text(text: str, limit: int, mode: Literal["head", "head_tail"]) -> str:
    """只在实际裁剪时插入省略标记，标记占用同一字符额度。"""
    if len(text) <= limit or mode == "head":
        return text[:limit]
    marker = "\n[中间内容已省略]\n"
    if limit <= len(marker):
        return marker[:limit]
    available = limit - len(marker)
    head = (available + 1) // 2
    tail = available - head
    return text[:head] + marker + (text[-tail:] if tail else "")

def artifact_store_for(
    context: ToolExecutionContext, *, preview_chars: int,
    preview_mode: Literal["head", "head_tail"] = "head",
) -> ToolArtifactStore:
    """按本次调用的 session 取得既有 artifact store，不绑定某个 root run。"""
    session_id = safe_path_segment(context.session_id)
    root = context.workspace_root / ".iris" / "tool-results" / session_id
    return ToolArtifactStore(root=root, preview_chars=preview_chars, preview_mode=preview_mode)
