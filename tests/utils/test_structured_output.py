"""验证生成请求的严格 schema 保留约束并显式要求可空字段。"""

from pydantic import BaseModel, ConfigDict, Field

from iris.utils.structured_output import structured_output


def test_nested_output_requires_all_fields_without_defaults() -> None:
    """嵌套对象、数组和可空字段均使用严格输出契约。"""

    class Entry(BaseModel):
        model_config = ConfigDict(extra="forbid")
        text: str = Field(pattern=r"\S")
        reason: str | None = None

    class Result(BaseModel):
        model_config = ConfigDict(extra="forbid")
        entries: tuple[Entry, ...] = ()

    output = structured_output(Result)
    assert output["strict"] is True
    schema = output["schema"]
    assert schema["required"] == ["entries"]
    assert "default" not in schema["properties"]["entries"]
    entry = schema["$defs"]["Entry"]
    assert entry["required"] == ["text", "reason"]
    assert entry["additionalProperties"] is False
    assert "default" not in entry["properties"]["reason"]
    assert entry["properties"]["text"]["pattern"] == r"\S"
    assert {item["type"] for item in entry["properties"]["reason"]["anyOf"]} == {"string", "null"}
