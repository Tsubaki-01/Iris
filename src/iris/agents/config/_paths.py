"""Agent YAML 声明的相对路径以所在文件为基准。"""

from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, ValidationInfo


def _resolve_path(value: Path, info: ValidationInfo) -> Path:
    config_path: Path | None = (info.context or {}).get("config_path")
    if config_path is not None and not value.is_absolute():
        return (config_path.parent / value).resolve()
    return value


AgentPath = Annotated[Path, AfterValidator(_resolve_path)]
