"""Agent 引用 MCP 文件的声明与本地策略。"""

from pydantic import BaseModel, ConfigDict, Field

from ._paths import AgentPath


class MCPServerOverride(BaseModel):
    """按原始 server 名覆盖 Iris 的准备与工具策略。"""

    required: bool | None = Field(default=None, strict=True)
    trust_annotations: bool | None = Field(default=None, strict=True)
    startup_timeout_sec: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    tool_timeout_sec: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)

    model_config = ConfigDict(extra="forbid", frozen=True)


class AgentMCPConfig(BaseModel):
    """引用单个 MCP 文件；读取和环境求值由后续装配与准备负责。"""

    path: AgentPath
    overrides: dict[str, MCPServerOverride] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid", frozen=True)


__all__ = ["AgentMCPConfig", "MCPServerOverride"]
