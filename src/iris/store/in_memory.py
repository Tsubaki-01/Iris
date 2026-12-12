"""进程内独立的 SQLite 生命周期存储。"""

from .sqlite import _SQLiteLifecycleStore


class InMemoryLifecycleStore(_SQLiteLifecycleStore):
    """使用单个内存数据库，随实例释放，不创建磁盘文件。"""

    def __init__(self) -> None:
        super().__init__(":memory:")
