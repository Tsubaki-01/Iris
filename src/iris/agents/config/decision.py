"""Agent 对独立 Decision 配置文件的引用。"""

from pydantic import BaseModel, ConfigDict

from ._paths import AgentPath


class AgentDecisionConfig(BaseModel):
    """按声明它的 Agent YAML 解析相对路径，不在模型内读取文件。"""

    path: AgentPath

    model_config = ConfigDict(extra="forbid", frozen=True)


__all__ = ["AgentDecisionConfig"]
