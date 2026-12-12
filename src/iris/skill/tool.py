"""按 catalog 名称安全读取 SKILL.md 的只读工具。"""
import asyncio
import logging
from io import StringIO
from itertools import islice
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field

from .. import tools
from ..exceptions import (
    IrisSkillNotFoundError,
    IrisSkillPathError,
    IrisToolExecutionError,
    IrisToolValidationError,
)
from ..message import TextBlock
from ..tools.base import ToolExecutionContext, _ModelTool
from .models import _NAME_RE, SkillMetadata
from .registry import SkillRegistry

logger = logging.getLogger(__name__)
class LoadSkillInput(BaseModel):
    """load_skill 仅允许模型提交 registry 名称。"""
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(pattern=_NAME_RE.pattern)

class LoadSkillTool(_ModelTool[LoadSkillInput]):
    """按目录快照中的名称读取当前 SKILL.md，不执行其中内容。"""
    input_type = LoadSkillInput

    def __init__(self, registry: SkillRegistry, *,
                 file_service: tools.WorkspaceFileService | None = None,
                 max_result_chars: int = 50000) -> None:
        self.registry = registry
        self.file_service = file_service or tools.WorkspaceFileService()
        self.definition = tools.ToolDefinition(
            name="load_skill",
            description=(
                "按 catalog 中的 skill name 读取对应 SKILL.md 指令；只返回 Markdown，不执行脚本"
            ), input_schema=tools.schema_from_pydantic_model(LoadSkillInput),
            capabilities={tools.ToolCapability.READ}, group="skill", deferred=False,
            max_result_chars=max_result_chars,
        )

    async def arun(self, params: BaseModel | dict[str, Any],
                   context: ToolExecutionContext) -> tools.ToolResult:
        """复查 live path 后通过共享文件服务读取 Skill。"""
        name = cast(LoadSkillInput, params).name
        try:
            metadata = self.registry.get(name)
        except IrisSkillNotFoundError:
            return self._error_result(
                code="SKILL_NOT_FOUND", message=f"Skill 不存在: {name}", retryable=True,
                details={
                    "name": name, "available": list(self.registry.names()),
                },
            )
        try:
            live_file = self._resolve_live_file(metadata, context)
            target = self.file_service.resolve_path(metadata.relative_skill_file, context)
            if target != live_file:
                raise IrisSkillPathError("Skill metadata 与文件服务目标不一致",
                                         path=str(target), expected=str(live_file))
        except (IrisSkillPathError, IrisToolValidationError) as exc:
            return self._path_error(name, exc)
        try:
            worker_context = context.model_copy(update={"read_state": None})
            text, record = await asyncio.to_thread(
                self._read_current_skill, metadata, worker_context,
            )
        except IrisToolValidationError as exc:
            if exc.message.startswith("PATH_OUTSIDE_WORKSPACE"):
                return self._path_error(name, exc)
            raise
        except IrisToolExecutionError as exc:
            reason = ("SKILL.md 不存在或不是普通文件"
                      if exc.message.startswith("FILE_NOT_FOUND:") else "SKILL.md 读取失败")
            return self._read_error(name, reason)
        except UnicodeDecodeError:
            return self._read_error(name, "SKILL.md 不是有效的 UTF-8 文本")
        except OSError:
            return self._read_error(name, "SKILL.md 读取失败")
        self.file_service.ensure_read_state(context).merge(record)
        return tools.ToolResult(tool_use_id="", tool_name="load_skill",
                                content=[TextBlock(text=text)] if text else [])
    def _read_current_skill(self, metadata: SkillMetadata,
                            context: ToolExecutionContext) -> tuple[str, tools.ReadFileRecord]:
        """在 worker 内读取当前文本，保留含 frontmatter 的前 1000 行。"""
        text, record = self.file_service.read_text_observed(metadata.relative_skill_file, context)
        return "\n".join(line.rstrip("\n") for line in islice(StringIO(text), 1000)), record
    def _resolve_live_file(self, metadata: SkillMetadata, context: ToolExecutionContext) -> Path:
        workspace = context.workspace_root.resolve(strict=False)
        root = metadata.root_dir.resolve(strict=False)
        skill_file = metadata.skill_file.resolve(strict=False)
        if not root.is_relative_to(workspace):
            raise IrisSkillPathError("Skill root 不在 workspace 内",
                                     path=str(root), workspace_root=str(workspace))
        if not skill_file.is_relative_to(root):
            raise IrisSkillPathError("Skill 文件不在 Skill root 内",
                                     path=str(skill_file), root=str(root))
        return skill_file
    def _path_error(self, name: str, error: Exception) -> tools.ToolResult:
        logger.warning("load_skill path validation failed for %s: %s", name, error)
        return self._error_result(code="SKILL_PATH_ERROR",
                                  message=f"Skill 路径已失效或越出允许范围: {name}",
                                  retryable=False, details={"name": name})
    def _read_error(self, name: str, reason: str) -> tools.ToolResult:
        return self._error_result(code="SKILL_READ_ERROR", message=f"无法读取 Skill: {name}",
                                  retryable=True, details={"name": name, "reason": reason})
    @staticmethod
    def _error_result(*, code: str, message: str, retryable: bool,
                      details: dict[str, Any]) -> tools.ToolResult:
        return tools.ToolResult(
            tool_use_id="", tool_name="load_skill", is_error=True,
            error=tools.ToolErrorInfo(
                code=code, message=message, retryable=retryable, details=details,
            ),
        )
__all__ = ["LoadSkillTool"]
