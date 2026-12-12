"""查询已保留的执行树，导出不依赖评测框架的轨迹与引用产物。"""

from __future__ import annotations

import json
import shutil
from collections import deque
from collections.abc import Iterable, Iterator
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..lifecycle import RunPhase
from ..message import ContentBlock, ImageBlock, ToolResultBlock
from .session_history import _iter_items

if TYPE_CHECKING:
    from .runner import AgentRunner

def _referenced_paths(blocks: Iterable[ContentBlock]) -> Iterator[Path]:
    """读取内容块中的图片和标准 artifact 引用，不扫描正文路径。"""
    for block in blocks:
        if isinstance(block, ImageBlock):
            yield block.original.path
            yield block.model.path
        elif isinstance(block, ToolResultBlock):
            yield from _referenced_paths(block.content)
            artifact = block.metadata.get("artifact")
            if artifact is not None:
                yield Path(artifact["path"])
                if artifact.get("text_path") is not None:
                    yield Path(artifact["text_path"])

def collect_trajectory(runner: AgentRunner, session_id: str) -> dict[str, Any]:
    """读取根 session 的全部 run 及递归 child，不修改运行状态。"""
    root_runs = list(_iter_items(partial(runner.list_runs, session_id)))
    sessions: dict[str, Any] = {}
    runs: dict[str, Any] = {}
    assets: dict[str, None] = {}
    errors: list[dict[str, str]] = []

    def add_session(identifier: str) -> None:
        if identifier in sessions:
            return
        snapshot = runner.get_session(identifier)
        sessions[identifier] = snapshot.model_dump(mode="json")
        for message in snapshot.messages:
            assets.update(dict.fromkeys(map(str, _referenced_paths(message.blocks))))

    add_session(session_id)
    pending = deque((run, None) for run in root_runs)
    while pending:
        run, parent = pending.popleft()
        add_session(run.session_id)
        result = runner.get_result(run.run_id)
        tool_calls = runner.list_tool_calls(run.run_id)
        runs[run.run_id] = {
            "run": run.model_dump(mode="json"),
            "parent": parent,
            "result": result.model_dump(mode="json") if result is not None else None,
            "tool_calls": [call.model_dump(mode="json") for call in tool_calls],
            "events": [event.model_dump(mode="json") for event in runner.list_events(run.run_id)],
        }
        if run.phase is RunPhase.ACTIVE:
            errors.append({"stage": "collect", "run_id": run.run_id, "message": "运行仍在推进"})
        for call in tool_calls:
            if call.result is None:
                continue
            assets.update(dict.fromkeys(map(str, _referenced_paths(call.result.content))))
            artifact = call.result.artifact
            if artifact is not None:
                assets[str(artifact.path)] = None
                if artifact.text_path is not None:
                    assets[str(artifact.text_path)] = None
        children = _iter_items(partial(runner.list_child_runs, run.run_id))
        for child in children:
            pending.append((child.run, {
                "parent_run_id": child.parent_run_id,
                "parent_tool_call_id": child.parent_tool_call_id,
                "agent_selector": child.agent_selector,
            }))

    environment = runner.runtime.environment
    config = environment.agent_config
    return {
        "schema_version": 1,
        "root_session_id": session_id,
        "root_run_ids": [run.run_id for run in root_runs],
        "configuration": {
            "agent_name": config.name,
            "model": config.model.model_dump(
                mode="json", exclude={"metadata", "provider_options"}
            ),
            "context_policy": config.context_policy.model_dump(mode="json"),
            "compaction": config.compaction.model_dump(mode="json"),
            "workspace": str(environment.workspace_root),
        },
        "sessions": sessions,
        "runs": runs,
        "assets": [{"source_path": path, "path": None, "error": None} for path in assets],
        "export": {"status": "partial" if errors else "complete", "errors": errors},
    }

def write_trajectory(document: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    """复制明确引用的文件并写出 trace.json，返回带相对索引的独立投影。"""
    exported = deepcopy(document)
    destination = Path(output_dir)
    status = exported["export"]
    try:
        destination.mkdir(parents=True, exist_ok=True)
        if exported["assets"]:
            (destination / "assets").mkdir(exist_ok=True)
        for index, asset in enumerate(exported["assets"], start=1):
            source = Path(asset["source_path"])
            relative = Path("assets") / f"{index:06d}{source.suffix}"
            try:
                shutil.copyfile(source, destination / relative)
            except OSError as error:
                asset["error"] = str(error)
                status["status"] = "partial"
                status["errors"].append({
                    "stage": "asset", "source_path": str(source), "message": str(error),
                })
            else:
                asset["path"] = relative.as_posix()
        (destination / "trace.json").write_text(
            json.dumps(exported, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
    except OSError as error:
        status["status"] = "failed"
        status["errors"].append({"stage": "write", "message": str(error)})
    return exported

__all__ = ["collect_trajectory", "write_trajectory"]
