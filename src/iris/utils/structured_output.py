"""把领域响应模型投影为严格 JSON Schema 输出契约。"""
from typing import Any

from pydantic import BaseModel

from ..message.llm import JsonSchemaFormat


def _require_fields(schema: dict[str, Any]) -> None:
    schema.pop("default", None)
    if "properties" in schema:
        schema["required"] = list(schema["properties"])
        schema["additionalProperties"] = False
        for child in schema["properties"].values():
            _require_fields(child)
    for child in schema.get("$defs", {}).values():
        _require_fields(child)
    if "items" in schema:
        _require_fields(schema["items"])
    for child in schema.get("anyOf", []):
        _require_fields(child)

def structured_output(model: type[BaseModel]) -> JsonSchemaFormat:
    """构造对象模型的严格输出格式，保留领域字段及约束。"""
    schema = model.model_json_schema()
    _require_fields(schema)
    return {"name": model.__name__.lstrip("_"), "schema": schema, "strict": True}
