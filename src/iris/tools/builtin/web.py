"""通过 Tavily 或 DeepSeek 搜索来源和提取网页正文的内置工具。"""

from typing import Annotated, Any, Literal, cast

import httpx2
import pydantic as p

from ...exceptions import IrisToolExecutionError
from ...message import TextBlock
from ..base import ToolCapability, ToolDefinition, ToolExecutionContext, ToolResult, _ModelTool
from ..schema import schema_from_pydantic_model, validate_tool_input

WebProvider = Literal["tavily", "deepseek"]
_PROVIDERS = {
    "tavily": ("Tavily", "https://api.tavily.com"),
    "deepseek": ("DeepSeek", "https://api.deepseek.com/v1/tools"),
}

NonEmptyText = Annotated[str, p.StringConstraints(strip_whitespace=True, min_length=1)]
HttpUrl = Annotated[p.AnyHttpUrl, p.PlainSerializer(str, return_type=str)]

class WebSearchInput(p.BaseModel):
    """搜索来源的模型参数；深度固定为 basic。"""
    model_config = p.ConfigDict(extra="forbid")
    query: NonEmptyText = p.Field(description="搜索查询。")
    max_results: int = p.Field(10, ge=1, le=20, strict=True, description="最多返回的来源数。")
    time_range: Literal["day", "week", "month", "year"] | None = p.Field(
        default=None, description="按 Tavily 的来源日期语义限定时间范围。"
    )
    include_domains: list[str] = p.Field(
        default_factory=list, max_length=300, description="仅搜索这些域名。"
    )
    exclude_domains: list[str] = p.Field(
        default_factory=list, max_length=150, description="排除这些域名。"
    )

class WebFetchInput(p.BaseModel):
    """批量提取正文或按 query 选取摘录的模型参数。"""
    model_config = p.ConfigDict(extra="forbid")
    urls: list[HttpUrl] = p.Field(min_length=1, max_length=20, description="要提取的 HTTP(S) URL。")
    query: NonEmptyText | None = p.Field(
        None, description="可选摘录查询，对整批 URL 生效；省略时返回服务提取的完整正文。",
    )

class DeepSeekWebSearchInput(p.BaseModel):
    """DeepSeek 搜索参数，过滤条件直接写入原生 query。"""
    model_config = p.ConfigDict(extra="forbid")
    query: NonEmptyText = p.Field(
        max_length=128,
        description=(
            "1–128 个字符的查询；支持 site:、-site:、after:、before:、lang: 和引号精确匹配。"
            "多个包含站点用 OR 连接，例如 Python site:docs.python.org OR site:peps.python.org。"
        ),
    )
    max_results: int = p.Field(10, ge=1, le=50, strict=True, description="最多返回的来源数。")

class DeepSeekWebFetchInput(p.BaseModel):
    """DeepSeek 单页 Markdown 抓取参数。"""
    model_config = p.ConfigDict(extra="forbid")
    url: Annotated[HttpUrl, p.UrlConstraints(max_length=8192)] = p.Field(
        description="要读取的单个 HTTP(S) URL，最多 8192 字符，不能包含用户名或密码。"
    )

    @p.field_validator("url")
    @classmethod
    def _reject_url_credentials(cls, value: p.AnyHttpUrl) -> p.AnyHttpUrl:
        if value.username is not None or value.password is not None:
            raise ValueError("DeepSeek URL 不能包含用户名或密码")
        return value

class _Page(p.BaseModel):
    """DeepSeek 抓取的页面或搜索结果的标题及内容。"""
    title: str
    content: str

class _Source(_Page):
    """搜索来源。"""
    url: str

class _DeepSeekSource(_Source):
    """DeepSeek 的正文摘录来自 summary。"""
    content: str = p.Field(validation_alias="summary")

class _Search[T: _Source](p.BaseModel):
    """按原顺序解析各服务的搜索结果。"""
    results: list[T]

class _ExtractResult(p.BaseModel):
    """提取成功的 URL 与正文。"""
    url: str
    raw_content: str

class _ExtractFailure(p.BaseModel):
    """提取失败的 URL 与原因。"""
    url: str
    error: str

class _ExtractResponse(p.BaseModel):
    """Tavily 批量提取的结果。"""
    results: list[_ExtractResult]
    failed_results: list[_ExtractFailure]

class _WebTool[InputT: p.BaseModel](_ModelTool[InputT]):
    """按选定服务绑定输入模型，统一 HTTP 生命周期与错误归因。"""
    _models: dict[WebProvider, tuple[type[InputT], str]]
    _name: str

    def __init__(self, *, api_key: str, provider: WebProvider = "tavily") -> None:
        """根据服务选定参数和说明。"""
        self.provider = provider
        self._api_key = api_key
        self.input_type, description = self._models[provider]
        self.definition = ToolDefinition(
            name=self._name, description=description, group="web", context_retention="observation",
            input_schema=schema_from_pydantic_model(self.input_model),
            capabilities={ToolCapability.NETWORK},
        )

    def validate_input(self, params: dict[str, Any]) -> InputT:
        """按服务解析输入。"""
        return validate_tool_input(self.input_type, params, self.name)

    async def _post[T: p.BaseModel](
        self, endpoint: str, payload: dict[str, Any], model: type[T]
    ) -> T:
        label, url = _PROVIDERS[self.provider]
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            async with httpx2.AsyncClient(timeout=30.0) as client:
                response = await client.post(f"{url}/{endpoint}", headers=headers, json=payload)
                response.raise_for_status()
            return model.model_validate_json(response.content)
        except httpx2.HTTPStatusError as exc:
            raise IrisToolExecutionError(
                f"{label} {endpoint} HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx2.RequestError as exc:
            raise IrisToolExecutionError(f"{label} {endpoint} 请求失败: {exc}") from exc
        except p.ValidationError as exc:
            raise IrisToolExecutionError(f"{label} {endpoint} 响应无法解析: {exc}") from exc

    def _result(self, context: ToolExecutionContext, text: str) -> ToolResult:
        return ToolResult(
            tool_use_id=context.call_id, tool_name=self.name, content=[TextBlock(text=text)]
        )

class WebSearchTool(_WebTool[WebSearchInput | DeepSeekWebSearchInput]):
    """获取搜索来源供主模型判断。"""
    _name = "web_search"
    _help = "搜索网页来源，返回标题、URL 和相关片段；可用 web_fetch 读取正文。"
    _models = {"tavily": (WebSearchInput, _help), "deepseek": (DeepSeekWebSearchInput, _help)}

    async def arun(
        self, params: p.BaseModel | dict[str, Any], context: ToolExecutionContext
    ) -> ToolResult:
        """执行一次搜索，保留服务返回的顺序。"""
        inputs = cast(WebSearchInput | DeepSeekWebSearchInput, params)
        if self.provider == "deepseek":
            payload = {"query": inputs.query, "count": inputs.max_results, "need_content": False}
            sources = (await self._post("search", payload, _Search[_DeepSeekSource])).results
        else:
            payload = {key: v for key, v in inputs.model_dump(exclude_none=True).items() if v}
            payload.update(
                search_depth="basic", topic="general", include_answer=False,
                include_raw_content=False, auto_parameters=False,
            )
            if "include_domains" in payload:
                payload["include_domains_mode"] = "filter"
            sources = (await self._post("search", payload, _Search[_Source])).results
        sections = [f"# Web Search\n\nQuery: {inputs.query}\nResults: {len(sources)}"]
        sections.extend(
            f"## {i}. {item.title}\nURL: {item.url}\n\n{item.content}"
            for i, item in enumerate(sources, 1)
        )
        return self._result(context, "\n\n".join(sections))

class WebFetchTool(_WebTool[WebFetchInput | DeepSeekWebFetchInput]):
    """按服务获取网页，Tavily 还支持批量与定向摘录。"""
    _name = "web_fetch"
    _models = {
        "tavily": (
            WebFetchInput, "批量读取 URL：省略 query 获取服务提取的完整正文，"
            "提供 query 获取相关摘录；结果保留来源 URL 及各页面失败原因。",
        ),
        "deepseek": (DeepSeekWebFetchInput, "读取单个 URL 的网页标题与完整 Markdown 正文，"
                     "保留来源 URL。"),
    }

    async def arun(
        self, params: p.BaseModel | dict[str, Any], context: ToolExecutionContext
    ) -> ToolResult:
        """提取正文，保留来源和各页面的失败信息。"""
        if self.provider == "deepseek":
            url = str(cast(DeepSeekWebFetchInput, params).url)
            page = await self._post("fetch", {"url": url}, _Page)
            text = f"# Web Fetch\n\nURL: {url}\nTitle: {page.title}\n\n{page.content}"
            return self._result(context, text)

        inputs = cast(WebFetchInput, params)
        payload = inputs.model_dump(exclude_none=True)
        payload.update(extract_depth="basic", format="markdown")
        response = await self._post("extract", payload, _ExtractResponse)
        results, failures = response.results, response.failed_results
        mode = f"excerpts\nQuery: {inputs.query}" if inputs.query is not None else "full_content"
        sections = [
            f"# Web Fetch\n\nMode: {mode}\nSucceeded: {len(results)}\nFailed: {len(failures)}"
        ]
        if failures:
            reasons = "\n".join(f"- {item.url}\n  Reason: {item.error}" for item in failures)
            sections.append(f"## Failed URLs\n\n{reasons}")
        if not results:
            raise IrisToolExecutionError(
                "Tavily Extract 未返回正文。\n\n" + "\n\n".join(sections), tool_name=self.name
            )
        sections.extend(f"## Content: {item.url}\n\n{item.raw_content}" for item in results)
        return self._result(context, "\n\n".join(sections))

__all__ = [
    "DeepSeekWebFetchInput", "DeepSeekWebSearchInput", "WebFetchInput", "WebFetchTool",
    "WebProvider", "WebSearchInput", "WebSearchTool",
]
