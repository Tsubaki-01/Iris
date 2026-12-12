"""共享的单文件完整文本发布，不拥有路径策略或跨进程调度。"""
import stat
import tempfile
from pathlib import Path


def atomic_write_text(path: Path, content: str, *, temporary_directory: Path | None = None) -> None:
    """通过同文件系统的完整临时文件原子替换目标，并保留既有文件的 mode。"""
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        mode = None
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False,
                                         dir=temporary_directory or path.parent)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(content)
        if mode is not None:
            temporary.chmod(mode)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
