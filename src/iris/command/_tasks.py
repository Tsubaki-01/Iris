"""命令后端共享的后台任务观察和关闭等待。"""

import asyncio
from typing import Any


def observe_completion(task: asyncio.Task[Any]) -> None:
    """读取后台任务异常，后续等待者仍能取得原始结果。"""
    if not task.cancelled():
        task.exception()


async def wait_for_close(task: asyncio.Task[None]) -> None:
    """等待本次关闭完成，外层取消不打断后端清理。"""
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    task.result()
