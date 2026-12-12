"""将当前 Todo 文档投影为每个模型步骤的必要上下文。"""
from ..context import ContextContribution
from ..exceptions import IrisTemplateError, IrisTodoError
from ..prompts import PromptSnapshot
from .models import TodoSnapshot, TodoStatus

TODO_MARKERS = {TodoStatus.PENDING: " ", TodoStatus.IN_PROGRESS: "-", TodoStatus.COMPLETED: "x"}

def render_todo_context(snapshot: TodoSnapshot, *, prompt_snapshot: PromptSnapshot,
                        remind: bool = False) -> ContextContribution:
    """用已解析的快照构造 required contribution，不读取或重新校验清单。"""
    variables = {"snapshot": snapshot, "markers": TODO_MARKERS}
    parts: list[str] = []
    for template in ("todo_context", "todo_reminder") if remind else ("todo_context",):
        try:
            parts.append(prompt_snapshot.render(template, variables))
        except IrisTemplateError as exc:
            raise IrisTodoError("Todo 提示模板渲染失败",
                                template=str(prompt_snapshot.root / f"{template}.j2"),
                                error=str(exc)) from exc
    return ContextContribution("iris.todo", "\n\n".join(parts), required=True)
