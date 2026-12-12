"""当前会话上下文的只读工具与宿主读取协议。"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field

from ..exceptions import IrisToolExecutionError
from ..message import TextBlock
from . import base
from ._io import run_tool_io


class ContextReadInput(BaseModel):
    """读取已提交消息或单个结果的有界字符页。"""
    ref: str = Field(pattern=r"^(?:message:[0-9]+|result:[0-9]+:[0-9]+)$")
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=4000, ge=1, le=8000)
    representation: Literal["text", "raw"] = Field(
        default="text", description=(
            "回读历史原文通常使用text：获取当时保存的完整最终模型文本。"
            "图片返回名称及original/model引用，可用已注册的read_file读取model路径查看。"
            "raw仅用于已有artifact的result引用，读取原生文件（如MCP原始JSON）；"
            "普通内联结果和message引用不支持raw。"
        ),
    )
    model_config = ConfigDict(extra="forbid", frozen=True)

class ContextSearchInput(BaseModel):
    """在当前会话的已保存正文、预览和图片引用内查找子串。"""
    query: str = Field(pattern=r"\S")
    after: int = Field(default=0, ge=0)
    limit: int = Field(default=10, ge=1, le=20)
    model_config = ConfigDict(extra="forbid", frozen=True)

@dataclass(frozen=True, slots=True)
class ContextReadPage:
    """正文分页结果；offset 均为 Python Unicode 字符位置。"""
    ref: str
    representation: str
    offset: int
    next_offset: int
    has_more: bool
    content: str

@dataclass(frozen=True, slots=True)
class ContextSearchHit:
    """一条消息中的首个命中与稳定原文位置。"""
    ref: str
    role: str
    tool_name: str
    snippet: str

@dataclass(frozen=True, slots=True)
class ContextSearchPage:
    """有限扫描的命中及后续扫描游标。"""
    matches: tuple[ContextSearchHit, ...]
    next_after: int
    has_more: bool

class ContextAccessPort(Protocol):
    """宿主提供当前 session 的原文读取；工具不持有 lifecycle store。"""
    def read(
        self, session_id: str, params: ContextReadInput, workspace_root: Path
    ) -> ContextReadPage:
        """读取一个原文字符页。"""
    def search(self, session_id: str, params: ContextSearchInput) -> ContextSearchPage:
        """扫描一页已提交历史，不读取 artifact 正文。"""

class _ContextTool(base._ModelTool[BaseModel]):
    """两个历史查询共用的输入解析和分页结果投影。"""
    _name: str
    _description: str

    def __init__(self, access: ContextAccessPort) -> None:
        self.access = access
        self.definition = base.ToolDefinition(
            name=self._name, description=self._description, group="context",
            input_schema=self.input_model.model_json_schema(),
            capabilities={base.ToolCapability.READ}, max_result_chars=12000,
        )

    def _result(
        self, call_id: str, page: ContextReadPage | ContextSearchPage, text: str
    ) -> base.ToolResult:
        return base.ToolResult(
            tool_use_id=call_id, tool_name=self.name, data=asdict(page),
            content=[TextBlock(text=text)],
        )

class ContextReadTool(_ContextTool):
    """按稳定引用分页回读历史。"""
    _name, input_type = "context_read", ContextReadInput
    _description = (
        "分页读取当前会话的 message:<index> 或 result:<message_index>:<block_index>；"
        "默认text读取当时保存的完整最终文本，包括内联或外置结果；"
        "图片显示名称及original/model引用，查看图片可用已注册的read_file读取model路径；"
        "raw仅适用于已有artifact的result引用。不会重新执行工具。"
    )

    async def arun(
        self, params: BaseModel | dict[str, Any], context: base.ToolExecutionContext
    ) -> base.ToolResult:
        """在工作线程回读一页原文。"""
        query = cast(ContextReadInput, params)
        try:
            page = await run_tool_io(
                lambda: self.access.read(context.session_id, query, context.workspace_root)
            )
        except IrisToolExecutionError as exc:
            return base.ToolResult(
                tool_use_id=context.call_id, tool_name=context.tool_name, is_error=True,
                error=base.ToolErrorInfo(code=str(exc.context["code"]), message=exc.message),
            )
        header = (f"{page.ref} {page.representation} offset={page.offset} "
                  f"next_offset={page.next_offset} has_more={str(page.has_more).lower()}\n")
        return self._result(context.call_id, page, header + page.content)

class ContextSearchTool(_ContextTool):
    """搜索已归档正文及预览。"""
    _name, input_type = "context_search", ContextSearchInput
    _description = (
        "在当前会话已提交正文、工具预览和图片名称/引用中以 Unicode casefold 子串搜索；"
        "不打开图片、不做OCR、不搜索 artifact 完整正文。每次最多扫描200条消息，"
        "无命中且has_more为true时继续next_after；用context_read展开命中。"
    )

    async def arun(
        self, params: BaseModel | dict[str, Any], context: base.ToolExecutionContext
    ) -> base.ToolResult:
        """在工作线程扫描一页历史。"""
        query = cast(ContextSearchInput, params)
        page = await run_tool_io(lambda: self.access.search(context.session_id, query))
        header = f"next_after={page.next_after} has_more={str(page.has_more).lower()}\n"
        hits = "\n".join(f"{h.ref} {h.role} {h.tool_name}\n{h.snippet}" for h in page.matches)
        return self._result(context.call_id, page, header + hits)
