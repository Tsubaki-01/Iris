"""将结构化上下文渲染为 XML。"""
from typing import Any
from xml.sax.saxutils import escape, quoteattr

from ..exceptions import IrisContextError
from .models import ContextSlot, _is_safe_xml_name


class ContextXmlRenderer:
    """将结构化 context slot 渲染为 XML。"""
    def render_section(self, root_tag: str, slots: list[ContextSlot]) -> str:
        """将一个 section 的 slot 渲染为 XML。"""
        if not _is_safe_xml_name(root_tag):
            raise IrisContextError("context XML 根标签必须是安全的 XML 名称")
        return self._render_trusted_section(root_tag, slots)
    def _render_trusted_section(self, root_tag: str, slots: list[ContextSlot]) -> str:
        body = "\n".join(_indent(self.render_slot(slot)) for slot in slots)
        return f"<{root_tag}>\n{body}\n</{root_tag}>"
    def render_slot(self, slot: ContextSlot) -> str:
        """将单个 slot 渲染为 XML 元素。"""
        attributes = "".join(f" {name}={quoteattr(str(value))}" for name,
                             value in sorted(slot.attributes.items()))
        return _element(slot.name, attributes, slot.content)

def _element(tag: str, attributes: str, value: Any) -> str:
    body = _render_value(value)
    return f"<{tag}{attributes}>{body}</{tag}>" if body else f"<{tag}{attributes} />"

def _render_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        items = (_element("item", f" name={quoteattr(str(k))}", value[k])
                 for k in sorted(value, key=str))
    elif isinstance(value, list | tuple):
        items = (_element("item", "", item) for item in value)
    else:
        return escape(str(value))
    return "\n" + "\n".join(_indent(item) for item in items) + "\n"

def _indent(text: str) -> str:
    return "\n".join(f"  {line}" if line else line for line in text.splitlines())
__all__ = ["ContextXmlRenderer"]
