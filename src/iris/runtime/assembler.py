"""Runtime 消息与请求装配器。"""

from dataclasses import dataclass

from ..agents import AgentConfig
from ..context import ContextBuildOutput
from ..exceptions import IrisConfigError, IrisToolNotFoundError
from ..lifecycle import SessionToolDiscovery
from ..message import Conversation, LLMRequest, Msg, ToolChoice
from ..tools import ToolRegistryView


class RuntimeMessageAssembler:
    """装配单次 provider 请求前的 runtime messages。"""

    def build_turn_messages(
        self, *, before_current_input: Msg | None, current_input: Msg | None,
    ) -> list[Msg]:
        """构建仅属于当前用户 turn 的输入消息。"""
        if current_input is None:
            return []

        return [m for m in (before_current_input, current_input) if m is not None]

    def build_conversation(
        self, *, context_output: ContextBuildOutput, history: list[Msg], current_input: Msg | None,
    ) -> Conversation:
        """按 runtime 固定顺序构造会话消息。"""
        prefix = [m for m in (context_output.system, context_output.memory) if m is not None]
        turn = self.build_turn_messages(
            before_current_input=context_output.before_current_input, current_input=current_input
        )
        return Conversation(messages=[*prefix, *history, *turn])

    def build_request(
        self, *, agent_config: AgentConfig, context_output: ContextBuildOutput, history: list[Msg],
        current_input: Msg | None,
    ) -> LLMRequest:
        """按 runtime 固定顺序构造一次 LLMRequest。"""
        conversation = self.build_conversation(
            context_output=context_output, history=history, current_input=current_input,
        )

        # 配置与消息已在各自入口验证，这里只做可信字段投影。
        return LLMRequest.model_construct(
            model=agent_config.model.name, messages=list(conversation.messages),
            **agent_config.model.to_llm_request_options(),
        )

@dataclass(frozen=True, slots=True)
class ToolContextSelection:
    """注册顺序的工具集合与允许按逆序撤下的候选。"""
    names: tuple[str, ...]
    optional_names: tuple[str, ...]
    tool_choice: ToolChoice | None

def select_tool_context(
    view: ToolRegistryView, discovery: SessionToolDiscovery | None, *, include_tools: bool,
    tool_choice: ToolChoice | None,
) -> ToolContextSelection:
    """保持 base 过滤，按已提交 search/使用顺序选择包含完整参数 schema 的逻辑工具定义。"""
    if not include_tools or tool_choice == "none":
        return ToolContextSelection((), (), None)
    available = {tool.name: tool for tool in view.available_tools}
    required = {tool.name for tool in view.active_tools}
    if isinstance(tool_choice, dict):
        target = tool_choice["name"]
        try:
            canonical = view.get(target).name
        except IrisToolNotFoundError as exc:
            raise IrisConfigError("tool_choice 指定的工具不存在", tool_name=target) from exc
        if canonical not in available:
            raise IrisConfigError("tool_choice 指定的工具被 base view 排除", tool_name=target)
        required.add(canonical)
        tool_choice = {"name": canonical}
    state = discovery or SessionToolDiscovery()
    latest = {name: i for i, name in enumerate(state.latest_search_names)}
    ranked = sorted(
        state.discovered_at.keys() & available.keys() - required,
        key=lambda name: (latest.get(name, len(latest)), -state.used_at.get(name, -1),
                          -state.discovered_at[name], name),
    )
    selected = required.union(ranked)
    return ToolContextSelection(
        tuple(name for name in available if name in selected),
        tuple(name for name in ranked if name not in state.protected_first_names), tool_choice,
    )
