"""共享 Jinja 文件加载、编译缓存和纯文本渲染。"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, cast

import jinja2
from jinja2.loaders import split_template_path

from ..exceptions import IrisTemplateError


class _FrozenLoader(jinja2.BaseLoader):
    """保存文件内容，实际使用时才解码与编译。"""
    def __init__(self, sources: dict[str, bytes]) -> None:
        self._sources = sources
    def get_source(self, environment: jinja2.Environment,
                   template: str) -> tuple[str, str | None, Callable[[], bool] | None]:
        """仅从固定集合取得当前依赖，缺失项不会回读磁盘。"""
        name = os.path.normcase("/".join(split_template_path(template)))
        try:
            source = self._sources[name]
        except KeyError as exc:
            raise jinja2.TemplateNotFound(template) from exc
        return source.decode("utf-8"), None, None

def _environment(loader: jinja2.BaseLoader) -> jinja2.Environment:
    return jinja2.Environment(loader=loader, autoescape=False, undefined=jinja2.StrictUndefined,
                              trim_blocks=True, lstrip_blocks=True)

class TemplateRenderer:
    """按入口目录复用 Jinja 环境，由模板显式选择 XML 转义。"""
    def __init__(self) -> None:
        self._environments: dict[Path, jinja2.Environment] = {}
        self._frozen = False

    @classmethod
    def freeze_directories(cls, directories: Iterable[Path]) -> TemplateRenderer:
        """捕获多个入口目录的全部可加载源，按执行分支惰性编译。"""
        renderer = cls()
        renderer._frozen = True
        for directory in directories:
            directory = directory.resolve()
            path = directory
            try:
                sources = {}
                for name in jinja2.FileSystemLoader(str(directory)).list_templates():
                    path = directory / name
                    sources[os.path.normcase(name)] = path.read_bytes()
            except OSError as exc:
                raise IrisTemplateError("模板来源读取失败", path=str(path), error=str(exc)) from exc
            renderer._environments[directory] = _environment(_FrozenLoader(sources))
        return renderer

    def render_file(self, template_path: Path, context: dict[str, Any]) -> str:
        """使用当前变量渲染文件，保留 Jinja 原生输出。"""
        try:
            template = self._load_template(template_path)
        except (OSError, UnicodeError, jinja2.TemplateError) as exc:
            raise IrisTemplateError("模板来源读取或解析失败",
                                    path=str(template_path), error=str(exc)) from exc
        try:
            return template.render(**context)
        except Exception as exc:
            raise IrisTemplateError("模板渲染失败", path=str(template_path),
                                    error=str(exc)) from exc

    def with_template(self, template_path: Path, source: str) -> TemplateRenderer:
        """在同一冻结来源中替换一个入口，返回独立候选 renderer。"""
        path = template_path.resolve()
        environment = self._environments.get(path.parent)
        if not self._frozen or environment is None:
            raise IrisTemplateError("候选模板需要已冻结的来源", path=str(template_path))
        loader = cast(_FrozenLoader, environment.loader)
        name = os.path.normcase(path.name)
        if name not in loader._sources:
            raise IrisTemplateError("候选模板不在冻结来源中", path=str(template_path))
        candidate = TemplateRenderer()
        candidate._frozen = True
        candidate._environments = dict(self._environments)
        candidate._environments[path.parent] = _environment(
            _FrozenLoader({**loader._sources, name: source.encode("utf-8")})
        )
        return candidate
    def _load_template(self, template_path: Path) -> jinja2.Template:
        template_path = template_path.resolve()
        directory = template_path.parent
        environment = self._environments.get(directory)
        if environment is None:
            if self._frozen:
                raise jinja2.TemplateNotFound(str(template_path))
            environment = _environment(jinja2.FileSystemLoader(str(directory)))
            self._environments[directory] = environment
        return environment.get_template(template_path.name)
