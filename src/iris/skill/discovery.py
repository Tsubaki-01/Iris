"""Workspace 内 Skill 目录的确定性发现与优先级归并。"""
from collections.abc import Iterator
from pathlib import Path

from ..exceptions import IrisSkillError, IrisSkillFormatError, IrisSkillPathError
from ..tools.permissions import WorkspacePolicy
from .frontmatter import parse_frontmatter, split_frontmatter
from .models import (
    _NAME_RE,
    SKILL_FILE_NAME,
    SkillDiagnostic,
    SkillDiscoveryOptions,
    SkillDiscoveryResult,
    SkillMetadata,
    SkillScope,
)


def resolve_skills_root(raw_root: str, *, workspace_root: Path,
                        policy: WorkspacePolicy | None = None) -> Path:
    """把配置中的 skills root 解析为 workspace 内的绝对 realpath。"""
    resolved_workspace = workspace_root.resolve(strict=False)
    if not raw_root.strip():
        raise IrisSkillPathError("skills root 不能为空", path=raw_root,
                                 workspace_root=str(resolved_workspace))
    resolved = (resolved_workspace / raw_root).resolve()
    is_contained = (resolved.is_relative_to(resolved_workspace) if policy is None
                    else policy.is_within_workspace(resolved, resolved_workspace))
    if not is_contained:
        raise IrisSkillPathError("skills root 不在 workspace 内", path=str(resolved),
                                 workspace_root=str(resolved_workspace))
    return resolved

def discover_skills(options: SkillDiscoveryOptions) -> SkillDiscoveryResult:
    """按 roots 声明顺序发现、归并并稳定排序 Skill。"""
    workspace_root = options.workspace_root.resolve(strict=False)
    winners: dict[str, SkillMetadata] = {}
    diagnostics: list[SkillDiagnostic] = []
    collisions: list[SkillDiagnostic] = []
    for index, (scope, path) in enumerate(options.roots):
        root = resolve_skills_root(str(path), workspace_root=workspace_root)
        for skill in _scan_root(root, workspace_root, scope, index, options.max_description_chars,
                                diagnostics):
            winner = winners.setdefault(skill.name, skill)
            if winner.root_dir != skill.root_dir:
                collisions.append(SkillDiagnostic(
                    "DUPLICATE_NAME", "较低优先级的同名 Skill 已被忽略", skill.root_dir,
                    {"winner_path": str(winner.root_dir), "winner_scope": winner.scope.value,
                     "loser_path": str(skill.root_dir), "loser_scope": skill.scope.value},
                ))
    return SkillDiscoveryResult(skills=tuple(winners.values()),
                                diagnostics=tuple(diagnostics + collisions))

def _scan_root(root: Path, workspace_root: Path, scope: SkillScope,
               root_index: int, max_description_chars: int,
               diagnostics: list[SkillDiagnostic]) -> Iterator[SkillMetadata]:
    try:
        candidates = sorted(root.iterdir(), key=lambda path: path.name)
    except OSError:
        diagnostics.append(SkillDiagnostic(
            "ROOT_MISSING", "Skill root 不存在、不是目录或无法访问", root,
            {"scope": scope.value, "root_index": str(root_index)},
        ))
        return
    for candidate in candidates:
        if candidate.name.startswith("."):
            continue
        operation = "无法访问 Skill 目录"
        try:
            if not candidate.is_dir():
                continue
            path = candidate.resolve()
            if not _NAME_RE.fullmatch(candidate.name):
                diagnostics.append(SkillDiagnostic(
                    "INVALID_NAME", "Skill 目录名必须是小写 kebab-case", path,
                    {"name": candidate.name},
                ))
                continue
            _require_containment(path, boundary=root, workspace_root=workspace_root)
            operation = "无法枚举 Skill 目录"
            file = next((p for p in candidate.iterdir() if p.name == SKILL_FILE_NAME), None)
            if file is None:
                diagnostics.append(SkillDiagnostic(
                    "MISSING_SKILL_FILE", f"Skill 目录缺少 {SKILL_FILE_NAME}", path,
                ))
                continue
            skill = _load_skill(candidate, skill_file=file, workspace_root=workspace_root,
                                scope=scope, root=root, root_index=root_index,
                                max_description_chars=max_description_chars)
        except OSError as exc:
            diagnostics.append(SkillDiagnostic(
                "INVALID_SKILL", operation, candidate.resolve(), {"reason": str(exc)},
            ))
            continue
        except IrisSkillError as exc:
            path = Path(str(exc.context["path"])) if "path" in exc.context else candidate.resolve()
            diagnostics.append(SkillDiagnostic(
                "INVALID_SKILL", "Skill 无效并已跳过", path, {"reason": exc.message},
            ))
            continue
        if skill.declared_name is not None and skill.declared_name != skill.name:
            diagnostics.append(SkillDiagnostic(
                "NAME_MISMATCH", "frontmatter name 与 Skill 目录名不一致", skill.skill_file,
                {"declared_name": skill.declared_name, "directory_name": skill.name},
            ))
        if skill.description_truncated:
            diagnostics.append(SkillDiagnostic(
                "DESCRIPTION_TRUNCATED", "Skill description 超过字符上限并已截断",
                skill.skill_file, {"limit": str(max_description_chars)},
            ))
        yield skill

def _load_skill(skill_dir: Path, *, skill_file: Path, workspace_root: Path, scope: SkillScope,
                root: Path, root_index: int, max_description_chars: int) -> SkillMetadata:
    path = skill_file.resolve(strict=False)
    _require_containment(path, boundary=root, workspace_root=workspace_root)
    try:
        is_file = path.is_file()
    except OSError as exc:
        raise IrisSkillFormatError(f"无法访问 {SKILL_FILE_NAME}",
                                   path=str(path), reason=str(exc)) from exc
    if not is_file:
        raise IrisSkillFormatError(f"{SKILL_FILE_NAME} 必须是普通文件", path=str(path))
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise IrisSkillFormatError(f"无法以 UTF-8 读取 {SKILL_FILE_NAME}",
                                   path=str(path), reason=str(exc)) from exc
    try:
        frontmatter_text, _ = split_frontmatter(text)
        frontmatter = parse_frontmatter(frontmatter_text)
    except IrisSkillFormatError as exc:
        context = {**exc.context, "path": str(path)}
        raise IrisSkillFormatError(exc.message, **context) from exc
    raw_description = frontmatter.pop("description", None)
    description = raw_description.strip() if isinstance(raw_description, str) else ""
    if not description:
        raise IrisSkillFormatError("Skill description 必须是非空字符串",
                                   path=str(path), field="description")
    raw_name = frontmatter.pop("name", None)
    declared_name = None if raw_name is None else str(raw_name)
    return SkillMetadata.model_construct(
        name=skill_dir.name, description=description[:max_description_chars], scope=scope,
        skill_file=path, root_dir=skill_dir.resolve(),
        relative_skill_file=path.relative_to(workspace_root).as_posix(),
        root_index=root_index, description_truncated=len(description) > max_description_chars,
        declared_name=declared_name, extra_frontmatter=frontmatter,
    )

def _require_containment(path: Path, *, boundary: Path, workspace_root: Path) -> None:
    if not path.is_relative_to(boundary):
        raise IrisSkillPathError("Skill 路径不在允许的目录内", path=str(path),
                                 boundary=str(boundary), workspace_root=str(workspace_root))
__all__ = ["discover_skills", "resolve_skills_root"]
