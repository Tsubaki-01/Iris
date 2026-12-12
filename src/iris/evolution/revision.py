"""修订候选的解析、验证与单文件发布。"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from ..exceptions import IrisError, IrisEvolutionError, IrisTemplateError
from ..message import LLMResponse
from ..prompts import PromptSnapshot
from ..utils.files import atomic_write_text
from ..utils.generation_worker import check_generation_cancelled
from .config import EvolutionConfig
from .models import RevisionTarget


@dataclass(frozen=True, slots=True)
class PromptTarget:
    """消费领域提供的当前变量与固定契约说明。"""
    name: str
    description: str
    sample_variables: dict[str, Any]

@dataclass(frozen=True, slots=True)
class ConfigTarget:
    """装配绑定的唯一主 YAML 与原路径闭包解析器。"""
    path: Path
    validate: Callable[[dict[str, Any]], None]
    descriptions: dict[str, str]

@dataclass(frozen=True, slots=True)
class RevisionContext:
    """修订读取的声明、目标基线及模型可见说明。"""
    prompt_snapshot: PromptSnapshot
    targets: tuple[RevisionTarget, ...]
    prompts: dict[str, PromptTarget]
    config: ConfigTarget | None
    raw_config: dict[str, Any] | None
    baselines: dict[Path, str]
    model_input: dict[str, Any]

@dataclass(frozen=True, slots=True)
class PreparedRevision:
    """已经通过本次目标和候选检查、等待资格检查后发布的结果。"""
    action: Literal["no_change", "prompt", "config"]
    reason: str
    targets: tuple[RevisionTarget, ...]
    effect: str
    baselines: dict[Path, str]
    path: Path | None = None
    content: str | None = None

class _Change(BaseModel):
    """候选理由。"""
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(pattern=r"\S")

class _NoChange(_Change):
    """保留原文件。"""
    action: Literal["no_change"]

class _PromptChange(_Change):
    """替换单个命名模板。"""
    action: Literal["prompt"]
    target: str
    body: str

class _ConfigChange(_Change):
    """仅修改指定叶字段。"""
    action: Literal["config"]
    assignments: dict[str, Any] = Field(min_length=1)

_RESPONSE = TypeAdapter(
    Annotated[_NoChange | _PromptChange | _ConfigChange, Field(discriminator="action")]
)

REVIEW_CONTRACT = (
    "只返回目标的一项 prompt 修订、一组 config 赋值或 no-change，并说明原因。\n"
    "action 匹配 targets 的 kind。prompt 使用 target/body。config/system 使用 "
    '{"action":"config","assignments":{"system":"完整新正文"},"reason":"原因"}。'
    "只返回符合以下 JSON Schema 的 JSON。\n"
    + json.dumps(_RESPONSE.json_schema(), ensure_ascii=False))

def check_targets(targets: tuple[RevisionTarget, ...], config: EvolutionConfig) -> None:
    """确认当前项目已开放这些修订目标。"""
    for target in targets:
        opened = config.prompt_targets if target.kind == "prompt" else config.config_targets
        if target.name not in opened:
            raise IrisEvolutionError("修订目标未开放", kind=target.kind, target=target.name)

def prepare_revision(*, prompt_snapshot: PromptSnapshot, targets: tuple[RevisionTarget, ...],
                     prompt_targets: tuple[PromptTarget, ...],
                     config_target: ConfigTarget | None) -> RevisionContext:
    """固定目标基线，向模型说明本轮允许的修订。"""
    prompts = {target.name: target for target in prompt_targets}
    baselines: dict[Path, str] = {}
    raw: dict[str, Any] | None = None
    descriptions = []
    try:
        for target in targets:
            name = target.name
            entry: dict[str, Any] = {"kind": target.kind, "name": name}
            if target.kind == "prompt":
                binding = prompts[name]
                path = prompt_snapshot.root / f"{name}.j2"
                baselines[path] = path.read_text(encoding="utf-8")
                entry.update(description=binding.description, current_content=baselines[path],
                             sample_variables=binding.sample_variables)
            else:
                if config_target is None:
                    raise IrisEvolutionError("配置修订缺少主 YAML 解析绑定")
                if raw is None:
                    path = config_target.path
                    baselines[path] = path.read_text(encoding="utf-8")
                    raw = yaml.safe_load(baselines[path])
                    if not isinstance(raw, dict):
                        raise IrisEvolutionError("主 YAML 必须是对象", path=str(path))
                section, _, field = name.rpartition(".")
                node = raw.get(section, {}) if section else raw
                if not isinstance(node, dict):
                    raise IrisEvolutionError("配置节必须是对象", name=section)
                entry.update(declared=field in node, current_value=node.get(field))
                entry["description"] = config_target.descriptions.get(name, "")
            descriptions.append(entry)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise IrisEvolutionError("修订目标读取失败", error=str(exc)) from exc
    payload = {"targets": descriptions, "historical_context": "历史采用值未知，以下是当前声明。"}
    return RevisionContext(prompt_snapshot, targets, prompts, config_target, raw,
                           baselines, payload)

def prepare_candidate(response: LLMResponse, context: RevisionContext) -> PreparedRevision:
    """在外部响应边界检查完整候选，不写文件。"""
    if response.finish_reason != "stop":
        raise IrisEvolutionError("修订响应未完整结束", finish_reason=response.finish_reason)
    try:
        candidate = _RESPONSE.validate_json(response.to_msg().text)
    except ValidationError as exc:
        raise IrisEvolutionError("修订响应不符合有限候选契约") from exc
    if candidate.action == "no_change":
        return PreparedRevision("no_change", candidate.reason, context.targets, "目标保持不变。",
                                context.baselines)
    allowed = {(t.kind, t.name): t for t in context.targets}
    if candidate.action == "prompt":
        name, content = candidate.target, candidate.body
        if ("prompt", name) not in allowed:
            raise IrisEvolutionError("修订目标不在本轮范围", target=name)
        try:
            snapshot = context.prompt_snapshot.with_template(name, content)
            snapshot.render(name, context.prompts[name].sample_variables)
        except (IrisTemplateError, UnicodeError) as exc:
            raise IrisEvolutionError("Prompt 候选无法渲染", target=name, error=str(exc)) from exc
        path = context.prompt_snapshot.root / f"{name}.j2"
        effect = ("下一次完整压缩采用。" if name.startswith("compaction") else
                  "下一次项目经验整理采用。" if name == "project_skill_update" else
                  "下一次 Memory 生成操作或自动维护周期采用。")
        targets: tuple[RevisionTarget, ...] = (allowed["prompt", name],)
    else:
        if any(("config", name) not in allowed for name in candidate.assignments):
            raise IrisEvolutionError("配置赋值包含未开放的目标")
        config = cast(ConfigTarget, context.config)
        raw = cast(dict[str, Any], context.raw_config).copy()
        if "system" in candidate.assignments and raw.get("system") is None:
            raise IrisEvolutionError("system 只允许更新当前简单模式的文本")
        try:
            for name, value in candidate.assignments.items():
                section, _, field = name.rpartition(".")
                if section:
                    # 复制所选节，避免 YAML 别名连带修改其他声明。
                    raw[section] = {**raw.get(section, {}), field: value}
                else:
                    raw[field] = value
            config.validate(raw)
            content = yaml.safe_dump(raw, allow_unicode=True, sort_keys=False)
        except (IrisError, TypeError, ValueError, yaml.YAMLError) as exc:
            raise IrisEvolutionError("配置候选未通过原声明解析", error=str(exc)) from exc
        path, effect = config.path, "仅新 runner 采用，已有 runner 保持原配置。"
        targets = tuple(allowed["config", name] for name in candidate.assignments)
    return PreparedRevision(candidate.action, candidate.reason, targets, effect,
                            {path: context.baselines[path]}, path, content)

def publish_revision(candidate: PreparedRevision) -> bool:
    """复核原文件基线，再原子发布；冲突返回 False。"""
    check_generation_cancelled()
    try:
        for path, baseline in candidate.baselines.items():
            if not path.exists() or path.read_text(encoding="utf-8") != baseline:
                return False
        if candidate.path is not None:
            path = candidate.path
            temporary = path.parent.parent if candidate.action == "prompt" else None
            atomic_write_text(path, candidate.content, temporary_directory=temporary)
    except (OSError, UnicodeError) as exc:
        raise IrisEvolutionError("修订发布失败", path=str(path), error=str(exc)) from exc
    return True
