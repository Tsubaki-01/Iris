"""Agent YAML 共享模型约束和相对路径解析。"""
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, StringConstraints, ValidationInfo


def _resolve_path(value: Path, info: ValidationInfo) -> Path:
    config_path: Path | None = (info.context or {}).get("config_path")
    if config_path is not None and not value.is_absolute():
        return (config_path.parent / value).resolve()
    return value

NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
AgentPath = Annotated[Path, AfterValidator(_resolve_path)]

class ConfigModel(BaseModel):
    """所有 Agent 声明采用同一只读配置，拒绝未知字段。"""
    model_config = ConfigDict(extra="forbid", frozen=True)
