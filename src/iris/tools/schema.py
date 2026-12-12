"""工具参数 JSON Schema 生成。"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, get_type_hints

from pydantic import BaseModel, Field, ValidationError, create_model

from ..exceptions import IrisToolValidationError


@dataclass(slots=True)
class DocstringInfo:
    """Google Style docstring 提取结果。"""
    summary: str = ""
    args: dict[str, str] = field(default_factory=dict)
    returns: str = ""
    examples: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

class DocstringSchemaExtractor:
    """从函数 docstring 提取 schema 可用的说明文本。"""

    def extract(self, func: Callable[..., Any]) -> DocstringInfo:
        """提取函数 docstring 中的概要、参数说明和示例。"""
        doc = inspect.getdoc(func) or ""
        if not doc:
            return DocstringInfo(warnings=["缺少 docstring"])
        lines = doc.splitlines()
        info = DocstringInfo(summary=lines[0].strip())
        section = current_arg = ""
        for raw_line in lines[1:]:
            text = raw_line.strip()
            if not text:
                continue
            if text in {"Args:", "Arguments:", "Parameters:"}:
                section, current_arg = "Args:", ""
            elif text in {"Returns:", "Raises:", "Example:", "Examples:"}:
                section = text
            elif section == "Args:":
                if ":" in text:
                    name, description = text.split(":", 1)
                    current_arg = name.split(" ", 1)[0].strip()
                    info.args[current_arg] = description.strip()
                elif current_arg:
                    info.args[current_arg] = f"{info.args[current_arg]} {text}".strip()
            elif section == "Returns:":
                info.returns = f"{info.returns} {text}".strip()
            elif section in {"Example:", "Examples:"}:
                info.examples.append(text)
        return info

def validate_tool_input[T: BaseModel](model: type[T], params: dict[str, Any], name: str) -> T:
    """解析工具原始参数，将字段错误保留到工具校验异常中。"""
    try:
        return model.model_validate(params)
    except ValidationError as exc:
        raise IrisToolValidationError(f"{name} 参数校验失败", errors=exc.errors()) from exc

def schema_from_pydantic_model(model: type[BaseModel]) -> dict[str, Any]:
    """从输入校验模型导出完整 JSON Schema。"""
    return model.model_json_schema()

def schema_from_callable(
    func: Callable[..., Any], *, preset_kwargs: set[str]
) -> dict[str, Any]:
    """从函数的动态输入模型导出包含参数说明的 JSON Schema。"""
    return schema_from_pydantic_model(callable_input_model(func, preset_kwargs))

def callable_input_model(
    func: Callable[..., Any], preset_kwargs: set[str]
) -> type[BaseModel]:
    """从函数签名、类型注解和参数说明构造唯一输入契约。"""
    fields: dict[str, Any] = {}
    try:
        type_hints = get_type_hints(func, include_extras=True)
    except NameError as exc:
        raise IrisToolValidationError("工具函数类型注解无法解析", error=str(exc)) from exc
    doc_info = DocstringSchemaExtractor().extract(func)
    for name, parameter in inspect.signature(func).parameters.items():
        variadic = parameter.kind in {parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD}
        if name in preset_kwargs or variadic:
            continue
        if parameter.kind == parameter.POSITIONAL_ONLY:
            raise IrisToolValidationError("工具函数只支持普通参数和关键字参数", parameter=name)
        annotation = type_hints.get(name, parameter.annotation)
        if annotation is inspect.Parameter.empty:
            raise IrisToolValidationError("工具函数参数必须包含类型注解", parameter=name)
        default = ... if parameter.default is inspect.Parameter.empty else parameter.default
        fields[name] = (annotation, Field(default=default, description=doc_info.args.get(name)))
    model_name = func.__name__.title().replace("_", "") + "ToolInput"
    return create_model(model_name, **fields)
