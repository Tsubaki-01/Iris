"""Shell 与 Python 工具共用的请求边界、停止事实交接与结果投影。"""

from dataclasses import asdict
from typing import Any

from pydantic import BaseModel

from ... import exceptions as errors
from ...command import models as cmd
from ...command.service import CommandBinding
from ...message import TextBlock
from .. import base as tools
from ..permissions import WorkspacePolicy
from ..schema import schema_from_pydantic_model, validate_tool_input


def command_boundary_description(mode: cmd.CommandMode) -> str:
    """返回两种工具共同承担的命令环境边界。"""
    if mode is cmd.CommandMode.NATIVE:
        return "代码或命令以宿主用户权限运行；cwd 仅指定起始目录，不限制其他宿主路径访问。"
    return (
        "所有 session/child 共用 root 的 /workspace 挂载与容器文件层。"
        "child workspace 只确定默认 cwd；child writes=deny 只限制原生文件工具，"
        "不保证 Docker 执行只读，写入取决于 root 挂载。"
        "整体停止后依赖文件保留，后台服务不会自动恢复。"
    )


class CommandTool[T: BaseModel](tools._ModelTool[T]):
    """Shell 与 Python 共享执行权限、期限和命令收尾协议。"""
    timeout_owner = tools.ToolTimeoutOwner.TOOL

    def __init__(
        self, binding: CommandBinding, model: type[T], name: str, description: str
    ) -> None:
        """绑定已有命令服务，使用同一模型声明并解析参数。"""
        self.binding = binding
        self.input_type = model
        self.definition = tools.ToolDefinition(
            name=name, description=description, input_schema=schema_from_pydantic_model(model),
            capabilities={tools.ToolCapability.EXECUTE}, group="exec", preview_mode="head_tail",
        )

    def validate_input(self, params: dict[str, Any]) -> T:
        """只解析一次，不改写命令文本或 Python 源码。"""
        return validate_tool_input(self.input_type, params, self.name)

    async def _execute(
        self, payload: cmd.ShellCommand | cmd.PythonCode, cwd: str, timeout: float | None,
        context: tools.ToolExecutionContext,
    ) -> tools.ToolResult:
        directory = WorkspacePolicy().resolve_path(cwd, workspace_root=context.workspace_root)
        if not directory.is_dir():
            raise errors.IrisToolValidationError(f"{self.name} cwd 必须是已存在的目录", cwd=cwd)
        limits = (self.binding.config.timeout_seconds, timeout, context.tool_timeout_seconds)
        deadline = min(limit for limit in limits if limit is not None)
        request = cmd.CommandRequest(context.call_id, payload, directory, deadline)
        scope = cmd.CommandScope(str(context.metadata.get("run_id", "")), context.session_id)
        slot = context.command_stop_slot
        try:
            outcome = await self.binding.service.execute(scope, request)
        except errors.IrisToolOutcomeUnknownError as error:
            slot.record(receipt=error.stop_receipt)
            raise
        except errors.IrisCommandError as error:
            cleanup = error if isinstance(error, errors.IrisCommandCleanupError) else None
            outcome = cleanup.command_outcome if cleanup is not None else None
            if outcome is None and error.context.get("started") is not False:
                raise
            if cleanup is not None:
                slot.record(cleanup_error=cleanup)
            if outcome is None:
                return tools.ToolResult(
                    tool_use_id=context.call_id, tool_name=self.name, is_error=True,
                    error=tools.ToolErrorInfo(
                        code="COMMAND_UNAVAILABLE", message=f"命令尚未启动：{error}"
                    ),
                    data={"mode": self.binding.environment.mode.value, "started": False},
                )
        slot.record(status=outcome.status, receipt=outcome.stop_receipt)
        return _known_result(outcome, context.call_id, self.name)

def _known_result(outcome: cmd.CommandOutcome, call_id: str, name: str) -> tools.ToolResult:
    """命令状态、采集统计置首，stderr 置尾供 artifact 预览。"""
    status, stats = outcome.status, outcome.output_stats
    description, code = {
        cmd.CommandStatus.EXITED: (
            f"前台命令已退出，退出码 {outcome.exit_code}",
            "COMMAND_FAILED" if outcome.exit_code != 0 else None,
        ),
        cmd.CommandStatus.TIMED_OUT: ("命令业务期限已到，本次命令已停止", "COMMAND_TIMEOUT"),
        cmd.CommandStatus.CANCELLED: ("调用已中断，后端已确认本次停止范围", "COMMAND_CANCELLED"),
        cmd.CommandStatus.ENVIRONMENT_INTERRUPTED: (
            "共享命令环境已停止，本次命令被连带中断", "COMMAND_ENVIRONMENT_INTERRUPTED"
        ),
    }[status]
    order = ("byte_limit", "drain_timeout", "stream_error", "stream_closed")
    reasons = [reason for reason in order if reason in stats.truncation_reasons]
    text = (
        f"{description}\nmode: {outcome.mode.value}\nstatus: {status.value}\n"
        f"exit_code: {outcome.exit_code}\ncwd: {outcome.cwd}\n"
        f"duration_seconds: {outcome.duration_seconds:.3f}\n"
        f"stdout_bytes: {stats.stdout_bytes}, retained: {stats.stdout_retained_bytes}\n"
        f"stderr_bytes: {stats.stderr_bytes}, retained: {stats.stderr_retained_bytes}\n"
        f"truncation_reasons: {', '.join(reasons) or 'none'}"
    )
    if stats.truncation_reasons - {"byte_limit"}:
        total = stats.stdout_bytes + stats.stderr_bytes
        text += f"\n输出采集不完整：已读取 {total} bytes，后续未知。"
    elif outcome.output_truncated:
        text += "\n输出达到保留额度，仅保留各流头尾；省略部分未保存。"
    for stream, output in (("stdout", outcome.stdout), ("stderr", outcome.stderr)):
        if output:
            text += f"\n\n{stream}:\n{output}"
    return tools.ToolResult(
        tool_use_id=call_id, tool_name=name, is_error=code is not None,
        content=[] if code else [TextBlock(text=text)],
        error=tools.ToolErrorInfo(code=code, message=text) if code else None,
        data={
            "mode": outcome.mode.value, "status": status.value, "exit_code": outcome.exit_code,
            "cwd": outcome.cwd, "duration_seconds": outcome.duration_seconds,
            "output_truncated": outcome.output_truncated,
            "output_stats": {**asdict(stats), "truncation_reasons": reasons},
        },
    )
