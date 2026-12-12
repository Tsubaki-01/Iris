"""本地 SQLite 文件的短事务和在线备份。"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from ..exceptions import IrisError


class SQLiteFile:
    """按操作开关连接，业务表、版本与提交内容由各领域定义。"""

    def __init__(self, path: Path, error: type[IrisError]) -> None:
        self.path, self._error = path, error
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise error("SQLite 目录创建失败", path=str(path.parent)) from exc

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            with closing(self._connect()) as db, db:
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        except (sqlite3.Error, ValueError, TypeError) as exc:
            raise self._error("SQLite 数据库操作失败", path=str(self.path), error=str(exc)) from exc

    def backup(self, destination: Path) -> None:
        """将一致快照写到目标文件。"""
        if destination.resolve() == self.path.resolve():
            raise self._error("备份目标不能是当前数据库", path=str(destination))
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as source:
                with closing(sqlite3.connect(destination)) as target:
                    source.backup(target)
        except (OSError, sqlite3.Error) as exc:
            raise self._error("SQLite 备份失败", path=str(destination)) from exc
