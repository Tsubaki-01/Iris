"""Context YAML 配置加载。"""
from pathlib import Path, PureWindowsPath

import yaml  # type: ignore[import-untyped]
from pydantic import ValidationError

from ..exceptions import IrisContextError
from .models import ContextBuildInput

_SECTION_NAMES = ("system", "memory", "before_current_input")

def load_context_build_input(path: str | Path) -> ContextBuildInput:
    """从 YAML 文件加载 ContextBuilder 输入。"""
    config_path = Path(path)
    try:
        content = config_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise IrisContextError("读取 context 配置失败",
                               path=str(config_path), error=str(exc)) from exc
    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise IrisContextError("解析 context 配置失败",
                               path=str(config_path), error=str(exc)) from exc
    if not isinstance(data, dict):
        raise IrisContextError("context 配置顶层必须是对象", path=str(config_path))
    for name in _SECTION_NAMES:
        section = data.get(name)
        if not isinstance(section, dict) or not isinstance(section.get("template"), str | Path):
            continue
        raw = section["template"]
        try:
            template = Path(raw)
            if not template.is_absolute():
                if PureWindowsPath(raw).anchor:
                    raise IrisContextError("context 模板路径不能是锚定的非绝对路径",
                                           path=str(config_path), section=name, template=str(raw))
                template = (config_path.parent / template).resolve()
            data[name] = {**section, "template": template}
        except IrisContextError:
            raise
        except (OSError, ValueError) as exc:
            raise IrisContextError("解析 context 模板路径失败", path=str(config_path),
                                   section=name, template=str(raw), error=str(exc)) from exc
    try:
        return ContextBuildInput.model_validate(data)
    except (ValidationError, TypeError) as exc:
        raise IrisContextError("context 配置校验失败", path=str(config_path),
                               error=str(exc)) from exc
__all__ = ["load_context_build_input"]
