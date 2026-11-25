"""工作记忆工具通过真实 executor 更新会话文件。"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from iris.message import ToolUseBlock
from iris.tools import ToolExecutionContext, ToolExecutor, ToolRegistry, ToolResult
from iris.tools.permissions import DefaultPermissionPolicy
from iris.tools.working_memory import UpdateWorkingMemoryTool


def _path(root: Path, session: str = "s42") -> Path:
    return root / ".iris" / "working-memory" / f"{session.encode().hex()}.json"


async def _call(root: Path, changes: list[dict[str, str]], session: str = "s42") -> ToolResult:
    registry = ToolRegistry()
    registry.register(UpdateWorkingMemoryTool())
    return await ToolExecutor(
        registry, permission_policy=DefaultPermissionPolicy(write_mode="allow")
    ).execute_one(
        ToolUseBlock(id="call", name="update_working_memory", input={"changes": changes}),
        ToolExecutionContext(workspace_root=root, session_id=session),
    )


@pytest.mark.asyncio
async def test_add_replace_remove_and_session_isolation(tmp_path: Path) -> None:
    result = await _call(tmp_path, [{"op": "add", "text": "用户要求暂不做实验"}])
    assert not result.is_error
    assert result.content[0].text == "工作记忆已更新。"
    assert not result.data
    item = json.loads(_path(tmp_path).read_text("utf-8"))["items"][0]
    assert item["id"] and item["text"] == "用户要求暂不做实验"
    result = await _call(tmp_path, [{"op": "replace", "id": item["id"], "text": "允许本地实验"}])
    assert not result.is_error
    assert json.loads(_path(tmp_path).read_text("utf-8"))["items"] == [
        {"id": item["id"], "text": "允许本地实验"}
    ]
    await _call(tmp_path, [{"op": "add", "text": "另一会话"}], "other")
    result = await _call(tmp_path, [{"op": "remove", "id": item["id"]}])
    assert not result.is_error
    assert json.loads(_path(tmp_path).read_text("utf-8")) == {"items": []}
    assert json.loads(_path(tmp_path, "other").read_text("utf-8"))["items"]


@pytest.mark.asyncio
async def test_failed_batch_and_failed_publish_preserve_file(tmp_path: Path) -> None:
    await _call(tmp_path, [{"op": "add", "text": "已定方案"}])
    before = _path(tmp_path).read_bytes()
    result = await _call(
        tmp_path, [{"op": "add", "text": "新事实"}, {"op": "remove", "id": "missing"}]
    )
    assert result.is_error and "missing" in result.error.message
    assert _path(tmp_path).read_bytes() == before
    with patch("iris.context.working_memory.os.replace", side_effect=OSError("disk error")):
        result = await _call(tmp_path, [{"op": "add", "text": "新事实"}])
    assert result.is_error and "disk error" in str(result.error)
    assert _path(tmp_path).read_bytes() == before
    assert list(_path(tmp_path).parent.iterdir()) == [_path(tmp_path)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"op": "add", "text": " "},
        {"op": "replace", "text": "缺少 ID"},
        {"op": "remove", "id": "x", "text": "多余参数"},
    ],
)
async def test_invalid_tool_input_does_not_create_file(
    tmp_path: Path, change: dict[str, str]
) -> None:
    result = await _call(tmp_path, [change])
    assert result.is_error
    assert not _path(tmp_path).exists()


@pytest.mark.asyncio
async def test_corrupt_file_returns_error(tmp_path: Path) -> None:
    path = _path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{broken", encoding="utf-8")
    result = await _call(tmp_path, [{"op": "add", "text": "新事实"}])
    assert result.is_error
    assert path.read_text("utf-8") == "{broken"
