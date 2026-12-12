"""调用方已被取消时，等待独立清理任务交回结果。"""

import asyncio


async def wait_for_cleanup(task: asyncio.Task[object]) -> None:
    """屏蔽调用方的重复取消，保留清理任务自身的失败。"""
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    task.result()
