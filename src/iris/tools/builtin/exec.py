"""显式 shell 命令工具；与 Python 入口共用命令调用及结果投影。"""

from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field

from ...command.models import ShellCommand
from ...command.service import CommandBinding
from ..base import ToolExecutionContext, ToolResult
from ._command import CommandTool, command_boundary_description


class ExecCommandInput(BaseModel):
    """模型可决定命令、起始目录和更短的前台业务期限。"""
    model_config = ConfigDict(extra="forbid")
    command: str = Field(min_length=1, pattern=r"\S", description="使用当前环境 shell 语法的命令。")
    cwd: str = Field(default=".", description="当前 Agent workspace 内的起始目录。")
    timeout_seconds: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, description="可选前台期限，只能缩短 root 期限。"
    )

class ExecCommandTool(CommandTool[ExecCommandInput]):
    """借用 root 已装配的命令服务，不拥有环境准备、停止或关闭。"""

    def __init__(self, binding: CommandBinding) -> None:
        """绑定同源配置、环境说明和已有服务。"""
        env = binding.environment
        super().__init__(
            binding, ExecCommandInput, "exec_command",
            f"在 {env.mode.value} 环境执行命令：系统 {env.command_os}，shell {env.command_shell}。"
            "每次新 shell；cd/export 不延续。无交互 stdin、无 TTY。"
            f"{command_boundary_description(env.mode)}"
            "单命令超时只停止本次命令，停止不回滚工作文件。"
        )

    async def arun(
        self, params: BaseModel | dict[str, Any], context: ToolExecutionContext
    ) -> ToolResult:
        """把已解析 shell 载荷交给共享命令入口。"""
        inputs = cast(ExecCommandInput, params)
        payload = ShellCommand(inputs.command)
        return await self._execute(payload, inputs.cwd, inputs.timeout_seconds, context)

__all__ = ["ExecCommandInput", "ExecCommandTool"]
