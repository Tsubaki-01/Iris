"""文件读后写入的乐观锁状态。"""

from os import stat_result
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..exceptions import IrisToolValidationError


class ReadFileRecord(BaseModel):
    """已读取文件的乐观锁记录。"""
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: Path
    mtime_ns: int
    size_bytes: int

def file_record(path: Path, stat: stat_result) -> ReadFileRecord:
    """从已打开文件或刚写入路径的 stat 生成读取记录。"""
    return ReadFileRecord(path=path, mtime_ns=stat.st_mtime_ns, size_bytes=stat.st_size)

class ReadFileState(BaseModel):
    """当前上下文中已读取文件状态。"""
    files: dict[str, ReadFileRecord] = Field(default_factory=dict)

    def merge(self, record: ReadFileRecord) -> None:
        """合并已完成的文件读取观测，不再次访问文件系统。"""
        if not record.path.is_absolute():
            raise IrisToolValidationError("read observation 必须使用绝对路径")
        self.files[str(record.path)] = record

    def update(self, path: Path) -> None:
        """用当前文件 stat 刷新记录。"""
        stat = path.stat()
        self.merge(file_record(path.resolve(), stat))

    def get(self, path: Path) -> ReadFileRecord | None:
        """按 resolve 后路径获取读取记录。"""
        return self.files.get(str(path.resolve()))
