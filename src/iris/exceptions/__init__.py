"""Iris 领域异常及其运行时来源与错误码。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from ..command.models import CommandOutcome, CommandStopReceipt

class IrisError(Exception):
    """所有 Iris 特定错误的基类。"""
    runtime_error_source: ClassVar[str] = "runtime"
    runtime_error_code: ClassVar[str] = "RUNTIME_ERROR"

    def __init__(self, message: str, **context: Any) -> None:
        super().__init__(message)
        self.message = message
        self.context = context

    @property
    def runtime_source(self) -> str:
        """返回 runtime 错误来源。"""
        return self.runtime_error_source

    @property
    def runtime_code(self) -> str:
        """返回 runtime 稳定错误码。"""
        return self.runtime_error_code

    def __str__(self) -> str:
        if self.context:
            context_str = ", ".join(f"{k}={v!r}" for k, v in self.context.items())
            return f"{self.message} (Context: {context_str})"
        return self.message

class IrisValidationError(IrisError):
    """输入或配置校验失败时抛出。"""

class IrisConfigError(IrisError, ValueError):
    """配置出现问题时抛出，例如缺少必需的参数或值无效。"""
    runtime_error_source = "config"
    runtime_error_code = "CONFIG_ERROR"

class IrisContextError(IrisError, ValueError):
    """Context System 相关错误的基类。"""
    runtime_error_source = "context"
    runtime_error_code = "CONTEXT_ERROR"

class IrisContextCompactionError(IrisContextError):
    """摘要输入不可容纳、生成结果不可接受或整次操作超时。"""

    def __init__(self, message: str, *, code: str, **context: Any) -> None:
        super().__init__(message, **context)
        self.code = code

    @property
    def runtime_code(self) -> str:
        """返回压缩失败的稳定错误分类。"""
        return self.code

class IrisProviderError(IrisError):
    """模型提供者和 LLM 集成错误的基类。"""
    runtime_error_source = "provider"
    runtime_error_code = "PROVIDER_ERROR"

class IrisProviderStreamError(IrisProviderError):
    """Provider 流式调用失败的基类。"""
    runtime_error_code = "PROVIDER_STREAM_ERROR"

class IrisProviderStreamProtocolError(IrisProviderStreamError):
    """Provider 流式响应违反 chunk 或终态协议。"""
    runtime_error_code = "PROVIDER_STREAM_PROTOCOL_ERROR"

class IrisProviderStreamInterruptedError(IrisProviderStreamError):
    """Provider 流在合法终态前意外结束。"""
    runtime_error_code = "PROVIDER_STREAM_INTERRUPTED"

class IrisAPIConnectionError(IrisProviderError):
    """连接到提供者 API 失败时抛出。"""

class IrisRateLimitExceededError(IrisProviderError):
    """超出提供者 API 速率限制时抛出。"""

class IrisAuthenticationError(IrisProviderError):
    """提供者 API 身份认证失败时抛出。"""

class IrisDecisionError(IrisProviderError):
    """判断服务失败；沿用 provider 来源，不接管外层取消。"""
    runtime_error_code = "DECISION_ERROR"

class IrisSpeechError(IrisProviderError):
    """音频输入无效或语音转录未能完成。"""
    runtime_error_code = "SPEECH_ERROR"

class IrisToolError(IrisError):
    """工具相关错误的基类。"""
    runtime_error_source = "tool"
    runtime_error_code = "PROTOCOL_ERROR"

class IrisToolNotFoundError(IrisToolError):
    """请求调用的工具未找到时抛出。"""

class IrisToolExecutionError(IrisToolError):
    """工具执行失败时抛出。"""

class IrisToolValidationError(IrisToolError):
    """工具参数或状态无效时抛出。"""

class IrisToolOutcomeUnknownError(IrisToolError):
    """已 claim 的工具结果不明，必须由 runtime 结算而不能重放。"""
    runtime_error_code = "TOOL_OUTCOME_UNKNOWN"

    def __init__(
        self, message: str, *, stop_receipt: CommandStopReceipt | None = None, **context: Any
    ) -> None:
        """分开保存执行结果未知的诊断与进程内停止事实。"""
        super().__init__(message, **context)
        self.stop_receipt = stop_receipt

class IrisCommandError(IrisToolError):
    """命令执行环境准备或使用失败。"""
    runtime_error_code = "COMMAND_ERROR"

class IrisCommandCleanupError(IrisCommandError):
    """无法确认命令环境停止或必要收尾完成。"""
    runtime_error_code = "COMMAND_CLEANUP_FAILED"

    def __init__(
        self, message: str, *, command_outcome: CommandOutcome | None = None, **context: Any
    ) -> None:
        """保留已知前台事实，不把它混入清理错误的通用诊断。"""
        super().__init__(message, **context)
        self.command_outcome = command_outcome

class IrisSandboxError(IrisError):
    """本地隔离环境资源操作失败，不携带命令或运行结算事实。"""
    runtime_error_code = "SANDBOX_ERROR"

class IrisMCPError(IrisToolError):
    """MCP 准备、发现或资源关闭失败。"""
    runtime_error_code = "MCP_ERROR"

class IrisMCPToolError(IrisMCPError):
    """已知 MCP 工具错误，由 adapter 投影为普通工具结果。"""

    def __init__(self, message: str, *, code: str, **context: Any) -> None:
        super().__init__(message, **context)
        self.code = code

    @property
    def runtime_code(self) -> str:
        """返回本次已知工具错误的稳定分类。"""
        return self.code

class IrisMCPCallError(IrisMCPError):
    """SDK 未提供可确认的调用结果，不推断请求是否已发送。"""
    runtime_error_code = "MCP_CALL_FAILED"

class IrisMemoryError(IrisError):
    """记忆子系统错误的基类。"""
    runtime_error_source = "memory"
    runtime_error_code = "MEMORY_ERROR"

class IrisRunError(IrisError):
    """Logical run 生命周期领域错误的基类。"""
    runtime_error_source = "lifecycle"
    runtime_error_code = "RUN_ERROR"

class IrisRunNotFoundError(IrisRunError):
    """目标 logical run 或其关联记录不存在。"""
    runtime_error_code = "RUN_NOT_FOUND"

class IrisRunConflictError(IrisRunError):
    """Lifecycle identity、lane 或 compare-and-set 发生冲突。"""
    runtime_error_code = "RUN_CONFLICT"

class IrisRunStateError(IrisRunError):
    """Lifecycle command 不适用于当前 run 状态。"""
    runtime_error_code = "RUN_STATE_ERROR"

class IrisRunPersistenceError(IrisRunError):
    """Lifecycle store 无法可靠读取或提交事务。"""
    runtime_error_source = "persistence"
    runtime_error_code = "RUN_PERSISTENCE_ERROR"

class IrisRunRecoveryError(IrisRunError):
    """Durable recovery facts 无法安全解释。"""
    runtime_error_code = "RUN_RECOVERY_ERROR"

class IrisRunObservationTimeoutError(IrisRunError):
    """等待 logical run 可观察状态变化时超时。"""
    runtime_error_code = "RUN_OBSERVATION_TIMEOUT"

class IrisLifecycleSchemaError(IrisRunPersistenceError):
    """Lifecycle 持久化 schema 与当前契约不兼容。"""
    runtime_error_code = "LIFECYCLE_SCHEMA_ERROR"

class IrisCancellationRequestedError(IrisError):
    """Activation 已请求协作式取消时使用的内部控制流异常。"""
    runtime_error_code = "CANCELLATION_REQUESTED"

class IrisHITLError(IrisError):
    """人工交互生命周期和恢复协议错误的基类。"""
    runtime_error_source = "runtime"
    runtime_error_code = "HITL_ERROR"

class HITLResponseMismatchError(IrisHITLError):
    """响应与当前交互请求不匹配。"""
    runtime_error_code = "HITL_RESPONSE_MISMATCH"

class HITLConflictError(IrisHITLError):
    """交互请求发生冲突。"""
    runtime_error_code = "HITL_CONFLICT"

class HITLCheckpointInvalidError(IrisHITLError):
    """恢复交互所需的检查点无效。"""
    runtime_error_code = "HITL_CHECKPOINT_INVALID"

class IrisGoalError(IrisError):
    """目标操作失败的领域基类。"""
    runtime_error_code = "GOAL_ERROR"

class IrisGoalStateError(IrisGoalError):
    """目标状态或操作参数不允许当前转换。"""
    runtime_error_code = "GOAL_STATE_ERROR"

class IrisGoalConflictError(IrisGoalError):
    """目标身份、版本或当前目标归属已发生变化。"""
    runtime_error_code = "GOAL_CONFLICT"

class IrisGoalNotFoundError(IrisGoalError):
    """指定目标记录不存在。"""
    runtime_error_code = "GOAL_NOT_FOUND"

class IrisGoalPersistenceError(IrisGoalError):
    """目标存储无法可靠读取或提交事实。"""
    runtime_error_source = "persistence"
    runtime_error_code = "GOAL_PERSISTENCE_ERROR"

class IrisHookError(IrisError):
    """Hook 的普通执行错误，按当前事件的既定策略处理。"""
    runtime_error_code = "HOOK_ERROR"

class IrisHookProtocolError(IrisHookError):
    """Hook 返回了当前事件不允许的值。"""
    runtime_error_code = "HOOK_PROTOCOL_ERROR"

class IrisImageError(IrisError):
    """图片未能准备为可供模型使用的本地副本。"""
    runtime_error_code = "IMAGE_ERROR"

class IrisEvolutionError(IrisError):
    """自进化后台处理失败，不改变业务 Run 的完成结果。"""
    runtime_error_code = "EVOLUTION_ERROR"

class IrisSkillError(IrisError, ValueError):
    """Skill 子系统错误的基类。"""

class IrisSkillFormatError(IrisSkillError):
    """Skill 文件格式无效。"""

class IrisSkillPathError(IrisSkillError):
    """Skill 路径不满足 workspace 边界。"""

class IrisSkillNotFoundError(IrisSkillError):
    """按名称找不到 Skill。"""

class IrisTemplateError(IrisError):
    """模板相关错误的基类。"""

class IrisTemplateNotFoundError(IrisTemplateError):
    """找不到所需模板时抛出。"""

class IrisTodoError(IrisError):
    """Todo 操作无法完成。"""
    runtime_error_code = "TODO_ERROR"

__all__ = [
    "IrisEvolutionError", "IrisDecisionError", "IrisImageError", "IrisHookError",
    "IrisHookProtocolError", "IrisTodoError", "IrisGoalError", "IrisGoalStateError",
    "IrisGoalConflictError", "IrisGoalNotFoundError", "IrisGoalPersistenceError", "IrisError",
    "IrisCancellationRequestedError", "IrisConfigError", "IrisContextError",
    "IrisContextCompactionError", "IrisSkillError", "IrisSkillFormatError", "IrisSkillPathError",
    "IrisSkillNotFoundError", "IrisValidationError", "IrisHITLError", "HITLResponseMismatchError",
    "HITLConflictError", "HITLCheckpointInvalidError", "IrisProviderError", "IrisSpeechError",
    "IrisProviderStreamError", "IrisProviderStreamInterruptedError",
    "IrisProviderStreamProtocolError", "IrisAPIConnectionError", "IrisRateLimitExceededError",
    "IrisAuthenticationError", "IrisToolError", "IrisToolNotFoundError", "IrisToolExecutionError",
    "IrisToolValidationError", "IrisToolOutcomeUnknownError", "IrisCommandError",
    "IrisCommandCleanupError", "IrisSandboxError", "IrisMCPError", "IrisMCPToolError",
    "IrisMCPCallError", "IrisMemoryError", "IrisLifecycleSchemaError", "IrisRunConflictError",
    "IrisRunNotFoundError", "IrisRunObservationTimeoutError", "IrisRunPersistenceError",
    "IrisRunRecoveryError", "IrisRunError", "IrisRunStateError", "IrisTemplateError",
    "IrisTemplateNotFoundError",
]
