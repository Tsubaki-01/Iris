"""基于 ``SessionManager`` 的标准库交互式 chat CLI。"""
from __future__ import annotations

import asyncio
import builtins
import json
import sys
import threading
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from .. import harness, hitl
from .. import message as msg
from ..agents import load_agent_config
from ..config import get_config, init_config, is_config_initialized
from ..exceptions import HITLCheckpointInvalidError, IrisError
from ..goal.models import GoalChanged, GoalControlResult, GoalView
from ..harness import (
    AgentRunner,
    MaintenanceCoordinator,
    SessionManager,
    build_project_evolution_binding,
)
from ..harness.streaming import CommandCleanupFailed, LiveFact
from ..memory import build_memory_service_from_config
from ..memory.config import resolve_memory_path
from ..observability.service import Observability
from ..prompts import PromptSource
from ..providers import create_provider_client
from ..runtime import RuntimeStreamEvent
from ..todo import TodoStatus
from ..todo.context import TODO_MARKERS

_GOAL_USAGE = (
    "用法：/goal <目标> | status | edit <目标> | edit --max-rounds <正整数> | "
    "pause | resume | complete | clear\n"
    "正文以保留词开头时使用 /goal -- <目标>；编辑选项前缀正文使用 /goal edit -- <目标>。"
)

@dataclass(frozen=True, slots=True)
class _GoalCommand:
    """CLI 已解析的 Goal 操作，正文保持用户原有内部空格与引号。"""
    operation: Literal["create", "status", "edit", "pause", "resume", "complete", "clear"]
    objective: str | None = None
    max_rounds: int | None = None

def _parse_goal_command(text: str) -> _GoalCommand | None:
    match text.split(maxsplit=1):
        case []:
            return None
        case [("status" | "pause" | "resume" | "complete" | "clear") as action, *rest]:
            return None if rest else _GoalCommand(action)
        case ["--", body]:
            return _GoalCommand("create", objective=body)
        case ["edit", body]:
            match body.split(maxsplit=1):
                case ["--", value]:
                    return _GoalCommand("edit", objective=value)
                case ["--max-rounds", n] if n.isdecimal() and int(n) > 0:
                    return _GoalCommand("edit", max_rounds=int(n))
            return None if body.startswith("--") else _GoalCommand("edit", objective=body)
        case ["edit"]:
            return None
        case _:
            return None if text.startswith("--") else _GoalCommand("create", objective=text)

def _format_goal_view(view: GoalView) -> str:
    goal = view.goal
    if goal is None:
        lines = ["Goal: absent（当前没有目标）"]
    else:
        lines = [
            f"Goal: {goal.status.value} | 自动推进: {'开启' if view.armed else '关闭'} | "
            f"轮数: {goal.rounds_started}/{goal.max_rounds}", f"目标: {goal.objective}",
        ]
        if goal.reason is not None:
            lines.append(f"原因 [{goal.reason.code}]: {goal.reason.text}")
    if view.run is not None:
        lines.append(
            f"Run: {view.run.run_id} | 状态: {view.run.phase.value} | "
            f"Activation: {view.run.current_activation_id or '无'} | "
            f"所属 Goal: {view.run_goal_id or '普通用户执行'}"
        )
    if view.interaction is not None:
        lines.append(f"等待交互: {view.interaction.interaction_id}；请回答原问题。")
    if view.settlement_pending:
        lines.append("目标待结算：Run 已结束，目标状态尚未结算。")
    if view.driver_error is not None:
        error = view.driver_error
        lines.append(f"Goal 错误 {error.source}:{error.code}: {error.message}")
    return "\n".join(lines)

@dataclass(slots=True)
class ChatOptions:
    """``iris chat`` 的命令行选项。"""
    config_path: Path
    session_id: str = "cli"
    max_steps: int = 20
    env_file: Path | None = None
    include_tools: bool = True
    def __post_init__(self) -> None:
        """校验 chat 选项。"""
        if not self.session_id.strip():
            raise ValueError("session_id 不能为空")
        if self.max_steps <= 0:
            raise ValueError("max_steps 必须大于 0")

def run_chat(options: ChatOptions, *, input_func: Callable[[str], str] | None = None,
             output_func: Callable[[str], None] | None = None,
             error_func: Callable[[str], None] | None = None) -> int:
    """装配带 live streaming 的 complete-run harness 并启动 chat。"""
    write_error = error_func or (lambda message: print(message, file=sys.stderr))
    observability: Observability | None = None
    try:
        if not is_config_initialized():
            init_config(env_file=str(options.env_file) if options.env_file is not None else None)
        live_output = _ChatLiveOutput(output_func
                                      or (lambda fragment: print(fragment, end="", flush=True)))
        config = load_agent_config(options.config_path)
        workspace = (options.config_path.parent / config.permissions.workspace).resolve()
        prompt_source = PromptSource.initialize(workspace, config.prompts.root)
        observability = (Observability.from_config(config.observability, get_config().observability)
                         if config.observability.enabled else Observability())
        provider = create_provider_client(
            config.to_model_route(), api_style=config.model.api_style,
            base_url=config.model.base_url, timeout=config.model.timeout,
        )
        memory_service = build_memory_service_from_config(
            config.memory, workspace, prompt_source=prompt_source, overview_provider=provider,
            overview_model=config.model.name, observability=observability,
        )
        evolution = build_project_evolution_binding(
            config, workspace_root=workspace, prompt_source=prompt_source, provider=provider,
            config_path=options.config_path, observability=observability,
        )
        runner = AgentRunner.from_config(
            config, config_path=options.config_path, provider=provider,
            memory_service=memory_service, prompt_source=prompt_source,
            live_publisher=live_output, observability=observability,
        )
        maintenance = None
        memory_binding = None
        if memory_service is not None and config.memory.generation.enabled:
            memory_binding = harness.MemoryMaintenanceBinding(
                service=memory_service, namespace=config.memory.write_namespace,
                database_path=resolve_memory_path(config.memory.path, workspace),
            )
        if memory_binding is not None or evolution is not None:
            maintenance = MaintenanceCoordinator(
                idle_seconds=config.maintenance.idle_seconds,
                min_pending_runs=config.maintenance.min_pending_runs, observability=observability,
            )
            runner.bind_maintenance(maintenance, memory=memory_binding, evolution=evolution)
    except BaseException as exc:
        # 同步构造尚未交给 chat loop；保留原错误并关闭刚创建的 SDK。
        if observability is not None:
            observability._shutdown()
        if isinstance(exc, IrisError):
            write_error(_format_iris_error(exc))
            return 1
        raise
    return run_chat_loop(runner=runner, options=options, live_output=live_output,
                         maintenance=maintenance, observability=observability,
                         input_func=input_func, output_func=output_func, error_func=write_error)

def run_chat_loop(
    *, runner: AgentRunner, options: ChatOptions, live_output: _ChatLiveOutput | None = None,
    maintenance: MaintenanceCoordinator | None = None, observability: Observability | None = None,
    input_func: Callable[[str], str] | None = None,
    output_func: Callable[[str], None] | None = None,
    error_func: Callable[[str], None] | None = None,
) -> int:
    """在主线程读取终端输入，并在后台 event loop 推进 session。"""
    read_input = input_func or builtins.input
    write_output = output_func or builtins.print
    write_error = error_func or (lambda message: print(message, file=sys.stderr))
    host: _ChatSessionHost | None = None
    close_reason = "chat 结束"
    exit_code = 0
    try:
        host = _ChatSessionHost(runner=runner, options=options, live_output=live_output,
                                maintenance=maintenance, observability=observability,
                                output_func=write_output, error_func=write_error)
        host.start()
        while True:
            try:
                user_input = read_input("iris> ").strip()
            except KeyboardInterrupt:
                close_reason = "用户中断"
                exit_code = 130
                break
            except EOFError:
                close_reason = "输入已关闭"
                break
            if host.exit_code is not None:
                exit_code = host.exit_code
                break
            if user_input in {"/exit", "/quit"}:
                close_reason = "用户退出 chat"
                break
            command, *_ = user_input.split(maxsplit=1) or [""]
            if user_input == "/help":
                for line in ("可用命令：", "/follow-up <消息>  排入下一轮",
                             "/goal <目标>  创建自动推进目标；/goal 查看目标命令用法",
                             "/todo  查看当前会话待办及文件路径", "/help  显示帮助",
                             "/exit  退出 chat", "/quit  退出 chat"):
                    write_output(line)
            elif command == "/goal":
                host.goal_command(user_input[5:].lstrip())
            elif user_input == "/todo":
                host.todo_command()
            elif command == "/todo":
                write_output("用法：/todo")
            elif user_input == "/follow-up":
                write_output("用法：/follow-up <消息>")
            elif user_input.startswith("/follow-up "):
                host.submit(user_input.removeprefix("/follow-up ").strip(), mode="follow_up")
            elif user_input.startswith("/"):
                write_output("未知命令。输入 /help 查看可用命令。")
            else:
                host.submit(user_input)
    except IrisError as exc:
        write_error(_format_iris_error(exc))
        exit_code = 1
    finally:
        try:
            if host is not None:
                host.close(reason=close_reason)
        except IrisError as exc:
            write_error(_format_iris_error(exc))
            exit_code = 1
        finally:
            # 正常 _serve 已异步关闭；这里覆盖 host/manager 构造等未接手窗口。
            if observability is not None:
                observability._shutdown()
    return exit_code

class _ChatLiveOutput:
    """在 runner 所属 event loop 中同步显示模型文本，保留逐 run 收尾标记。"""
    def __init__(self, write: Callable[[str], None]) -> None:
        self._write = write
        self._open_runs: set[str] = set()
        self._completed_runs: set[str] = set()

    def publish(self, fact: LiveFact) -> None:
        """显示摘要短状态与模型文本；durable 与 submission 由 manager 处理。"""
        if isinstance(fact, GoalChanged):
            self._write(_format_goal_view(fact.view) + "\n")
            return
        if isinstance(fact, CommandCleanupFailed):
            self._finish_text(fact.run_id)
            self._write(f"执行环境清理失败 [{fact.run_id}]: {fact.error.message}\n")
            return
        if not isinstance(fact, RuntimeStreamEvent):
            return
        compaction_status = {"context.compaction.started": "正在压缩上下文",
                             "context.compaction.completed": "上下文压缩完成",
                             "context.compaction.failed": "上下文压缩未完成"}.get(fact.kind)
        if compaction_status is not None:
            self._write(compaction_status + "\n")
            return
        event = fact.model_event
        if isinstance(event, msg.ModelResponseStarted):
            self._completed_runs.discard(fact.run_id)
        elif isinstance(event, msg.ModelBlockDelta) and event.channel == "text":
            self._write(event.delta)
            self._open_runs.add(fact.run_id)
        elif isinstance(event, (msg.ModelResponseCompleted, msg.ModelResponseFailed,
                                msg.ModelResponseCancelled)):
            displayed = fact.run_id in self._open_runs
            self._finish_text(fact.run_id)
            if displayed and isinstance(event, msg.ModelResponseCompleted):
                self._completed_runs.add(fact.run_id)
            else:
                self._completed_runs.discard(fact.run_id)
    def finish_run(self, run_id: str) -> bool:
        """收尾并清理该 run，返回完整模型文本是否已经展示。"""
        self._finish_text(run_id)
        displayed = run_id in self._completed_runs
        self._completed_runs.discard(run_id)
        return displayed
    def close(self) -> None:
        """关闭 host 时收尾尚无模型终态的文本行，并释放完成标记。"""
        for run_id in tuple(self._open_runs):
            self._finish_text(run_id)
        self._completed_runs.clear()
    def _finish_text(self, run_id: str) -> None:
        if run_id in self._open_runs:
            self._write("\n")
            self._open_runs.remove(run_id)

@dataclass
class _ChatSessionHost:
    """把同步终端输入桥接到单 session 的异步 facade。"""
    runner: AgentRunner
    options: ChatOptions
    live_output: _ChatLiveOutput | None
    output_func: Callable[[str], None]
    error_func: Callable[[str], None]
    maintenance: MaintenanceCoordinator | None = None
    observability: Observability | None = None
    def __post_init__(self) -> None:
        self._thread = threading.Thread(target=self._run, name="iris-chat-host")
        self._ready = threading.Event()
        self._loop: asyncio.AbstractEventLoop
        self._stop: asyncio.Event
        self._manager: SessionManager
        self._pending_interaction: hitl.HumanInteraction | None = None
        self._close_reason: str | None = None
        self.exit_code: int | None = None
        self._thread_error: BaseException | None = None
    def start(self) -> None:
        """启动后台 event loop，并等待 manager 可用。"""
        self._thread.start()
        self._ready.wait()
        if self._thread_error is not None:
            self._thread.join()
            raise self._thread_error
    def submit(self, input: str, *, mode: Literal["follow_up"] | None = None) -> None:
        """同步提交一行普通输入或 follow-up 命令。"""
        self._call(self._submit(input, mode=mode))
    def goal_command(self, text: str) -> None:
        """把 Goal 命令交给 manager 所属 event loop，不等待整个目标完成。"""
        self._call(self._goal_command(text))
    def todo_command(self) -> None:
        """在现有后台 event loop 只读查询当前会话清单。"""
        self._call(self._todo_command())
    def close(self, *, reason: str | None = None) -> None:
        """停止 admission 并等待当前 run 结算后结束后台线程。"""
        if not self._thread.is_alive():
            return
        self._close_reason = reason
        self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join()
        if self._thread_error is not None:
            raise self._thread_error
    def _run(self) -> None:
        """在线程内建立并完整关闭 asyncio event loop。"""
        try:
            asyncio.run(self._serve())
        except BaseException as exc:
            self._thread_error = exc
            self._ready.set()

    async def _serve(self) -> None:
        """在后台 loop 消费事件，原调用结束后依次关闭 runner 与输出。"""
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        self._manager = SessionManager(self.runner, self.options.session_id)
        consumer = asyncio.create_task(self._consume_events())
        try:
            if self.maintenance is not None:
                await self.runner.aprepare()
            self._ready.set()
            await self._stop.wait()
        finally:
            failure = sys.exception()
            try:
                # 先收口前台与维护，再关闭 runner 自有资源和事件消费者。
                for operation in (
                    self._manager.close(cancel_run=True, reason=self._close_reason),
                    self.maintenance.aclose() if self.maintenance else None,
                    self.runner.aclose(), consumer,
                    self.observability.aclose() if self.observability else None,
                ):
                    try:
                        if operation is not None:
                            await operation
                    except BaseException as error:
                        if failure is None:
                            failure = error
                        else:
                            self.error_func(_format_iris_error(error)
                                             if isinstance(error, IrisError) else str(error))
            finally:
                if self.live_output is not None:
                    self.live_output.close()
            if failure is not None:
                raise failure
    async def _submit(self, input: str, *, mode: Literal["follow_up"] | None) -> None:
        pending = self._pending_interaction
        if pending and mode is None:
            response = _parse_interaction_response(pending, input, output_func=self.output_func)
            if response is not None:
                self._pending_interaction = None
                await self._manager.admit_resume(
                    interaction_id=pending.interaction_id, response=response,
                )
        elif mode or input.strip():
            await self._manager.submit(input, mode=mode or "auto", options=self._run_options())

    async def _consume_events(self) -> None:
        async for event in self._manager.events():
            if isinstance(event, harness.SubmissionEvent):
                continue
            if isinstance(event, GoalChanged):
                if self.live_output is None:
                    self.output_func(_format_goal_view(event.view))
                else:
                    self.live_output.publish(event)
                continue
            if event.kind is harness.RunEventKind.INTERACTION_SUSPENDED:
                result = self.runner.get_result(event.run_id)
                # 输入控制读取当前事实；历史 suspended 提示可能已被取消或恢复取代。
                pending = result.pending_interaction if result else None
                if pending and pending.interaction_id == event.correlation_id:
                    self._show_interaction(pending)
                continue
            if event.kind is harness.RunEventKind.RUN_TERMINAL:
                result = self.runner.get_result(event.run_id)
                if result is None:
                    raise HITLCheckpointInvalidError("terminal 事件缺少 durable result")
                shown = self.live_output is not None and self.live_output.finish_run(event.run_id)
                _write_result(result, output_func=self.output_func, error_func=self.error_func,
                              include_assistant=not shown)
                if result.run.stop_reason in {harness.RunStopReason.FAILED,
                                               harness.RunStopReason.OUTCOME_UNKNOWN}:
                    self.exit_code = 1
                if (self._pending_interaction is not None
                    and self._pending_interaction.run_id == event.run_id):
                    self._pending_interaction = None

    async def _todo_command(self) -> None:
        """展示当前文件或诊断，查询失败保留聊天与原人工交互。"""
        try:
            snapshot = await self.runner.get_todo(self.options.session_id)
        except IrisError as exc:
            self.error_func(_format_iris_error(exc))
            return
        if snapshot.error is not None:
            lines = [f"文件: {snapshot.path}", f"Todo 格式错误: {snapshot.error}"]
        elif not snapshot.items:
            lines = ["暂无待办", f"文件: {snapshot.path}"]
        else:
            completed = sum(item.status is TodoStatus.COMPLETED for item in snapshot.items)
            lines = [f"Todo: {completed}/{len(snapshot.items)} 已完成", f"文件: {snapshot.path}"]
            lines.extend(f"[{TODO_MARKERS[item.status]}] {item.content}" for item in snapshot.items)
        self.output_func("\n".join(lines))

    async def _goal_command(self, text: str) -> None:
        command = _parse_goal_command(text)
        if command is None:
            self.output_func(_GOAL_USAGE)
            return
        goal = self._manager.goal
        if goal is None:
            self.output_func("Goal 未启用：请在 agent.yaml 设置 goal.enabled: true 后重建 Agent。")
            return
        try:
            if command.operation == "status":
                self.output_func(_format_goal_view(await goal.get()))
                return
            result: GoalControlResult
            if command.operation == "create":
                result = await goal.create(cast(str, command.objective),
                                           run_options=self._run_options())
            elif command.operation == "edit":
                result = await goal.edit(objective=command.objective, max_rounds=command.max_rounds)
            elif command.operation == "pause":
                result = await goal.pause(reason="用户通过 /goal pause 暂停")
            elif command.operation == "resume":
                result = await goal.resume()
            elif command.operation == "complete":
                result = await goal.complete(reason="用户通过 /goal complete 声明完成")
            else:
                result = await goal.clear()
        except IrisError as exc:
            self.error_func(_format_iris_error(exc))
            return
        if result.disposition == "needs_recovery":
            self.output_func(_format_goal_view(result.view))
            run = cast(harness.RunSnapshot, result.view.run)
            self.output_func(
                "需要显式 SDK 恢复：await manager.goal.resume("
                f"expected_activation_id={run.current_activation_id!r})；Run: {run.run_id}。"
            )
        else:
            self.output_func(
                {
                    "scheduled": "Goal 已保存，等待调度。", "admitted": "Goal 本轮已准入。",
                    "running": "Goal 继续使用当前执行。", "waiting": "Goal 等待原有交互回答。",
                    "occupied": "当前会话被其他执行占用，Goal 未接手。",
                    "stopped": "Goal 自动推进已停止。",
                }[result.disposition]
            )
        if command.operation in {"pause", "edit", "complete", "clear"}:
            self.output_func("当前执行可以继续收尾；立即停止请使用 Ctrl-C。")
        if result.disposition == "waiting":
            self._show_interaction(cast(hitl.HumanInteraction, result.view.interaction))
    def _show_interaction(self, interaction: hitl.HumanInteraction) -> None:
        if (self._pending_interaction is not None
            and self._pending_interaction.interaction_id == interaction.interaction_id):
            return
        self._pending_interaction = interaction
        _write_interaction_prompt(interaction, output_func=self.output_func)
    def _call[T](self, coroutine: Coroutine[Any, Any, T]) -> T:
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()
    def _run_options(self) -> harness.AgentRunOptions:
        return harness.AgentRunOptions(
            limits=harness.RunLimits(max_model_steps=self.options.max_steps),
            runtime=harness.RuntimeExecutionOptions(include_tools=self.options.include_tools),
        )

def _write_interaction_prompt(interaction: hitl.HumanInteraction, *,
                              output_func: Callable[[str], None]) -> None:
    prompt = interaction.request.prompt
    if isinstance(prompt, hitl.PermissionPrompt):
        tool_call = interaction.request.tool_call
        output_func(f"工具: {tool_call.tool_name}")
        output_func("参数: " + json.dumps(tool_call.arguments, ensure_ascii=False, sort_keys=True))
        output_func(f"原因: {prompt.reason}")
        output_func("本次批准只适用于该调用。")
        output_func("批准该调用？ [y/N]")
        return
    if isinstance(prompt, hitl.QuestionPrompt):
        output_func(prompt.question)
        for index, option in enumerate(prompt.options, start=1):
            output_func(f"{index}. {option}")
        output_func("请输入回答。")
        return
    raise HITLCheckpointInvalidError("interaction prompt 不受支持")

def _parse_interaction_response(
    interaction: hitl.HumanInteraction, input: str, *, output_func: Callable[[str], None],
) -> hitl.PermissionInteractionResponse | hitl.QuestionInteractionResponse | None:
    """把单行终端输入映射为 typed HITL response。"""
    prompt = interaction.request.prompt
    if isinstance(prompt, hitl.PermissionPrompt):
        token = input.strip().lower()
        if token in {"y", "yes"}:
            return hitl.PermissionInteractionResponse(decision="approve")
        if token in {"", "n", "no"}:
            return hitl.PermissionInteractionResponse(decision="reject")
        output_func("请输入 y/yes/n/no；空输入默认拒绝。")
        return None
    if isinstance(prompt, hitl.QuestionPrompt):
        answer = input.strip()
        if not answer:
            output_func("回答不能为空，请重新输入。")
            return None
        if prompt.options and answer.isdecimal():
            option_index = int(answer) - 1
            if 0 <= option_index < len(prompt.options):
                return hitl.QuestionInteractionResponse(answer=prompt.options[option_index])
            output_func("请输入有效的选项编号，或输入自由文本。")
            return None
        return hitl.QuestionInteractionResponse(answer=answer)
    raise HITLCheckpointInvalidError("interaction prompt 不受支持")

def _write_result(result: harness.RunResult, *, output_func: Callable[[str], None],
                  error_func: Callable[[str], None], include_assistant: bool) -> None:
    if include_assistant and result.assistant_message is not None:
        output_func(result.assistant_message.text)
    if result.error is not None:
        error_func(f"{result.error.source}:{result.error.code}: {result.error.message}")

def _format_iris_error(error: IrisError) -> str:
    return f"{error.runtime_source}:{error.runtime_code}: {error.message}"
__all__ = ["ChatOptions", "run_chat", "run_chat_loop"]
