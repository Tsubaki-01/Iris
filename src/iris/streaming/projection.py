"""按远端字段白名单投影事件，原会话与根会话树分别投递。"""

from dataclasses import dataclass, replace
from typing import cast

from pydantic import JsonValue, TypeAdapter

from ..goal.models import GoalChanged, GoalView
from ..harness import streaming as h
from ..harness.maintenance import MaintenanceChanged, ResourceMaintenanceView
from ..lifecycle import RunEvent
from ..lifecycle.history import RunLineage
from ..message import ModelStreamEvent, TextBlock
from ..runtime import RuntimeStreamEvent
from ..tools import ToolResult
from .models import LiveScope

_GOAL = TypeAdapter(GoalView)
_LINEAGE = TypeAdapter(RunLineage)
_RESOURCE = TypeAdapter(ResourceMaintenanceView)
_USAGE = {"input_tokens", "output_tokens", "total_tokens"}
_ERROR = {"code", "message", "retryable"}
_MODEL_FIELDS = {"response_id", "semantic_output_emitted", "channel", "delta", "snapshot"}

type _Payload = dict[str, JsonValue]
type _PartialKey = tuple[str, ...]

@dataclass(frozen=True, slots=True)
class _ProjectedLiveFact:
    """序号由 broker 分配；仅可合并事件携带合并键。"""
    scope: LiveScope
    scope_id: str
    kind: str
    payload: _Payload
    run_id: str | None = None
    session_id: str | None = None
    activation_id: str | None = None
    durable_sequence: int | None = None
    coalescing_key: _PartialKey | None = None
    lineage: RunLineage | None = None

    @property
    def critical(self) -> bool:
        """关键事件必须交付或显式报告缺口。"""
        return self.coalescing_key is None

def project_live_fact(fact: h.LiveFact) -> tuple[_ProjectedLiveFact, ...]:
    """先投影一次内容，再复制到适用的运行、会话和会话树。"""
    if isinstance(fact, h.LineagedLiveFact):
        item = replace(_project(fact.fact), lineage=fact.lineage)
    else:
        item = _project(fact)
    if item.scope == "resource":
        return (item,)
    session_id = cast(str, item.session_id)
    root = item.lineage.root_session_id if item.lineage else session_id
    tree = replace(item, scope="session_tree", scope_id=root)
    if item.scope == "session":
        return item, tree
    return item, replace(item, scope="session", scope_id=session_id), tree

def _project(fact: h.UnscopedLiveFact) -> _ProjectedLiveFact:
    if isinstance(fact, MaintenanceChanged):
        ref = fact.resource.resource_ref
        return _ProjectedLiveFact("resource", ref, "maintenance.changed", {
            "coordinator_id": fact.coordinator_id, "revision": fact.revision,
            "foreground_count": fact.foreground_count,
            "resource": _RESOURCE.dump_python(fact.resource, mode="json"),
        }, coalescing_key=("maintenance", ref))
    if isinstance(fact, h.SubagentLinked):
        link = fact.lineage
        payload = {"lineage": _LINEAGE.dump_python(link, mode="json")}
        return _ProjectedLiveFact("run", link.child_run_id, "subagent.linked", payload,
                                  link.child_run_id, link.child_session_id)
    session = fact.session_id
    if isinstance(fact, h.SessionSubmissionEvent):
        event = fact.event
        payload = event.model_dump(
            include={"submission_id", "mode", "state", "reason"}, exclude_none=True
        )
        key = ("submission", event.submission_id) if event.state == "pending" else None
        return _ProjectedLiveFact("session", session, f"submission.{event.state}", payload,
                                  event.run_id, session, coalescing_key=key)
    if isinstance(fact, GoalChanged):
        payload = {"view": _GOAL.dump_python(fact.view, mode="json")}
        return _ProjectedLiveFact("session", session, "goal.changed", payload,
                                  session_id=session, coalescing_key=("goal", session))
    run = fact.run_id
    if isinstance(fact, h.CommandCleanupFailed):
        error = fact.error.model_dump(include={"code", "message", "source"})
        return _ProjectedLiveFact("run", run, "command.cleanup.failed", {"error": error},
                                  run, session)
    if isinstance(fact, RunEvent):
        payload = fact.model_dump(include={"step_index", "correlation_id"}, exclude_none=True)
        payload["occurred_at"] = fact.occurred_at.isoformat()
        payload.update({k: fact.payload[k] for k in ("reason", "stop_reason") if k in fact.payload})
        return _ProjectedLiveFact("run", run, fact.kind.value, payload, run, session,
                                  fact.activation_id, fact.sequence)
    return _runtime(fact)

def _runtime(event: RuntimeStreamEvent) -> _ProjectedLiveFact:
    kind: str = event.kind
    key: _PartialKey | None = None
    payload: _Payload
    if event.kind == "model.event":
        model = cast(ModelStreamEvent, event.model_event)
        kind = f"model.{model.kind}"
        payload = _model_payload(model)
        if model.kind == "block.delta":
            key = (model.block.block_id, model.channel)
        elif model.kind == "usage.updated":
            key = ()
    elif kind.startswith("tool."):
        payload = {"tool_call_id": event.tool_call_id, "tool_name": event.tool_name,
                   "tool_ordinal": event.tool_ordinal}
        if kind == "tool.preparing":
            key = (cast(str, event.tool_call_id),)
        elif kind == "tool.completed":
            payload.update(_tool_payload(cast(ToolResult, event.tool_result)))
    else:
        payload = {"step_index": event.step_index}
    if key is not None:
        key = (event.run_id, event.activation_id, str(event.step_index), kind, *key)
    return _ProjectedLiveFact("run", event.run_id, kind, payload, event.run_id,
                              event.session_id, event.activation_id, coalescing_key=key)

def _model_payload(event: ModelStreamEvent) -> _Payload:
    payload = event.model_dump(include=_MODEL_FIELDS)
    payload.update(model_stream_id=event.scope.model_stream_id, provider_sequence=event.sequence,
                   occurred_at=event.occurred_at.isoformat())
    match event.kind:
        case "block.started" | "block.completed" | "block.delta":
            block = event.block
            payload.update(block_index=block.index, block_id=block.block_id, block_kind=block.kind)
            if block.tool_call_id is not None:
                payload["tool_call_id"] = block.tool_call_id
        case "usage.updated":
            payload["usage"] = event.usage.model_dump(include=_USAGE | {"complete"})
        case "response.completed":
            response = event.response
            payload.update(
                provider=response.provider, model=response.model, response_id=response.id,
                finish_reason=response.finish_reason, usage=response.model_dump(include=_USAGE),
            )
        case "response.failed" | "response.cancelled" if event.error is not None:
            payload["error"] = event.error.model_dump(include=_ERROR)
    return payload

def _tool_payload(result: ToolResult) -> _Payload:
    content = [
        b.text if isinstance(b, TextBlock) else f"[image: {b.name}]" if b.name else "[image]"
        for b in result.content
    ]
    payload: _Payload = {"content": content, "is_error": result.is_error}
    if result.error is not None:
        payload["error"] = result.error.model_dump(include=_ERROR)
    if result.artifact is not None:
        payload["artifact"] = result.artifact.model_dump(
            include={"mime_type", "size_bytes", "preview"}
        )
    if result.tool_name == "edit_file" and not result.is_error and "file_change" in result.data:
        change = result.data["file_change"]
        payload["file_change"] = {k: change[k] for k in ("file_path", "patch")}
    return payload

__all__ = ["project_live_fact"]
