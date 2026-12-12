"""Agent YAML 配置模型与加载入口。"""
import re
from pathlib import Path
from typing import Any, Literal, Self

import yaml  # type: ignore[import-untyped]
from pydantic import Field, ValidationError, field_validator, model_validator

from ...command.config import CommandConfig
from ...evolution.config import EvolutionConfig
from ...exceptions import IrisConfigError, IrisValidationError
from ...goal.models import GoalConfig
from ...memory.config import MemoryConfig
from ...message.llm import ProviderOptions, ResponseFormat, ToolChoice
from ...observability import AgentObservabilityConfig
from ...prompts.config import PromptConfig
from ...providers import ModelRoute, parse_model_route
from ...speech.config import SpeechConfig
from ...todo.config import TodoConfig
from ...tools.builtin.web import WebProvider
from ._common import AgentPath, ConfigModel, NonBlankText
from .compaction import CompactionConfig
from .hooks import HookConfig, MiddlewareConfig
from .mcp import AgentMCPConfig

_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

class ContextPolicyConfig(ConfigModel):
    """控制当前会话上下文的工具回读能力。"""
    enabled: bool = Field(default=True, strict=True)
    preserve_recent_tool_groups: int = Field(default=2, ge=0)
    old_result_preview_chars: int = Field(default=512, ge=0)
    deferred_tools: bool = Field(default=False, strict=True)
    working_memory: bool = Field(default=False, strict=True)
    @model_validator(mode="after")
    def _require_enabled_for_features(self) -> Self:
        if self.deferred_tools and not self.enabled:
            raise ValueError("deferred_tools 需要 context_policy.enabled=true")
        if self.working_memory and not self.enabled:
            raise ValueError("working_memory 需要 context_policy.enabled=true")
        return self
class AgentDecisionConfig(ConfigModel):
    """按声明它的 Agent YAML 解析相对路径，不在模型内读取文件。"""
    path: AgentPath
class EnvironmentRecoveryConfig(ConfigModel):
    """控制 root 是否接纳环境保存与恢复操作。"""
    enabled: bool = False

class ModelConfig(ConfigModel):
    """模型路由配置。"""
    provider: str = Field(pattern=r"\S")
    name: str = Field(pattern=r"\S")
    api_style: Literal["responses", "chat_completions"] = "responses"
    base_url: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    tool_choice: ToolChoice | None = None
    response_format: ResponseFormat | None = None
    timeout: float | None = None
    provider_options: ProviderOptions = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    def to_model_route(self) -> ModelRoute:
        """转换为现有 `ModelRoute`。"""
        return ModelRoute(provider=self.provider, model=self.name)
    def to_llm_request_options(self) -> dict[str, Any]:
        """转换为 `LLMRequest` 支持的请求级选项。"""
        return self.model_dump(exclude={"provider", "name", "base_url", "api_style"},
                               exclude_none=True)
class PythonToolsConfig(ConfigModel):
    """Python 引用扩展配置。"""
    functions: list[str] = Field(default_factory=list)
    registrars: list[str] = Field(default_factory=list)

class ToolsConfig(ConfigModel):
    """工具声明配置。"""
    builtin: list[str] = Field(default_factory=list)
    web_provider: WebProvider = "tavily"
    python: PythonToolsConfig = Field(default_factory=PythonToolsConfig)
    subagent: AgentPath | None = None
    @model_validator(mode="before")
    @classmethod
    def _reject_mixed_python_list(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("python"), list):
            raise ValueError("tools.python 必须使用 functions/registrars 结构，不能使用混合列表")
        return data

class AgentSkillsConfig(ConfigModel):
    """Agent 的 Skill 发现配置。"""
    enabled: bool = Field(default=False, strict=True)
    root: NonBlankText = ".agents/skills"
    require: tuple[str, ...] = ()
    @field_validator("require")
    @classmethod
    def _validate_require(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(_SKILL_NAME_RE.fullmatch(name) is None for name in value):
            raise ValueError("skills.require 必须使用小写 kebab-case 名称")
        return value
class PermissionsConfig(ConfigModel):
    """权限声明配置。"""
    workspace: str = "."
    writes: Literal["confirm", "allow", "deny"] = "confirm"
    execute: Literal["confirm", "allow", "deny"] = "confirm"
class SessionConfig(ConfigModel):
    """会话持久化配置。"""
    backend: Literal["none", "sqlite"] = "none"
    path: str | None = None
    @model_validator(mode="after")
    def _default_sqlite_path(self) -> Self:
        if self.backend == "sqlite" and self.path is None:
            return self.model_copy(update={"path": ".iris/session.db"})
        return self
class AgentContextConfig(ConfigModel):
    """Agent 引用的 context 配置声明。"""
    path: AgentPath
    @field_validator("path", mode="before")
    @classmethod
    def _validate_path(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            raise ValueError("context.path 不能为空")
        return value
class MaintenanceConfig(ConfigModel):
    """宿主共享维护的空闲调度配置，不拥有领域生成预算。"""
    idle_seconds: float = Field(default=300, ge=0, allow_inf_nan=False)
    min_pending_runs: int = Field(default=10, gt=0)

class AgentConfig(ConfigModel):
    """Agent YAML 的稳定 Python 配置模型。"""
    name: str
    model: ModelConfig
    system: str | None = None
    context: AgentContextConfig | None = None
    skills: AgentSkillsConfig | None = None
    mcp: AgentMCPConfig | None = None
    decision: AgentDecisionConfig | None = None
    compaction: CompactionConfig = Field(default_factory=CompactionConfig)
    context_policy: ContextPolicyConfig = Field(default_factory=ContextPolicyConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    prompts: PromptConfig = Field(default_factory=PromptConfig)
    maintenance: MaintenanceConfig = Field(default_factory=MaintenanceConfig)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    goal: GoalConfig = Field(default_factory=GoalConfig)
    todo: TodoConfig = Field(default_factory=TodoConfig)
    observability: AgentObservabilityConfig = Field(default_factory=AgentObservabilityConfig)
    speech: SpeechConfig = Field(default_factory=SpeechConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    hooks: tuple[HookConfig, ...] = ()
    middleware: MiddlewareConfig = Field(default_factory=MiddlewareConfig)
    permissions: PermissionsConfig = Field(default_factory=PermissionsConfig)
    command: CommandConfig = Field(default_factory=CommandConfig)
    environment_recovery: EnvironmentRecoveryConfig = Field(
        default_factory=EnvironmentRecoveryConfig
    )
    session: SessionConfig = Field(default_factory=SessionConfig)

    @field_validator("model", mode="before")
    @classmethod
    def _normalize_model(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        try:
            route = parse_model_route(value)
        except IrisValidationError as exc:
            raise ValueError(str(exc)) from exc
        return {"provider": route.provider, "name": route.model}
    @field_validator("name", "system")
    @classmethod
    def _validate_text(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("字段不能为空")
        return value

    @model_validator(mode="after")
    def _validate_dependencies(self) -> Self:
        if (self.system is None) == (self.context is None):
            raise ValueError("system 和 context 必须且只能配置一个")
        if not self.context_policy.enabled:
            if self.goal.enabled:
                raise ValueError("goal.enabled 要求 context_policy.enabled=true")
            if self.todo.enabled:
                raise ValueError("todo.enabled 要求 context_policy.enabled=true")
        if self.evolution.enabled and (self.skills is None or not self.skills.enabled):
            raise ValueError("evolution.enabled 要求 skills.enabled=true")
        return self
    def to_model_route(self) -> ModelRoute:
        """返回配置对应的模型路由。"""
        return self.model.to_model_route()

def load_agent_config(path: str | Path) -> AgentConfig:
    """从 YAML 文件加载 Agent 配置。"""
    config_path = Path(path)
    if not config_path.exists():
        raise IrisConfigError("Agent 配置文件不存在", path=str(config_path))
    try:
        config_text = config_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise IrisConfigError("Agent 配置文件读取失败", path=str(config_path)) from exc
    try:
        raw_config = yaml.safe_load(config_text)
    except yaml.YAMLError as exc:
        raise IrisConfigError("Agent 配置 YAML 解析失败", path=str(config_path)) from exc
    if not isinstance(raw_config, dict):
        raise IrisConfigError("Agent 配置顶层必须是对象", path=str(config_path))
    return parse_agent_config(raw_config, config_path=config_path)

def parse_agent_config(raw_config: dict[str, Any], *, config_path: Path) -> AgentConfig:
    """从原始声明解析配置，文件加载与写盘前候选共用唯一模型边界。"""
    try:
        return AgentConfig.model_validate(raw_config, context={"config_path": config_path})
    except ValidationError as exc:
        raise IrisConfigError("Agent 配置校验失败", path=str(config_path), error=str(exc)) from exc
