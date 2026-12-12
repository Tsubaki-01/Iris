"""命令输出分流限额，继续排空超出预算的数据。"""
from .models import CommandOutputStats, OutputTruncationReason


class OutputBuffer:
    """stdout/stderr 各自按字节保留固定头尾，缺口两侧独立解码。"""
    def __init__(self, limit: int = 1024 * 1024) -> None:
        self._limit, self._head = limit // 2, limit // 4
        self._data = (bytearray(), bytearray())
        self._total = [0, 0]
        self._reasons: set[OutputTruncationReason] = set()

    def append(self, stream: int, data: bytes) -> None:
        """仅拷贝头部缺额和一个尾部窗口，大块输入不扩大保留预算。"""
        index = 0 if stream == 1 else 1
        self._total[index] += len(data)
        buf = self._data[index]
        needed = max(0, self._head - len(buf))
        buf.extend(data[:needed])
        buf.extend(data[max(needed, len(data) - (self._limit - self._head)):])
        if (excess := len(buf) - self._limit) > 0:
            del buf[self._head:self._head + excess]
        if self._total[index] > self._limit:
            self._reasons.add("byte_limit")

    def mark_truncated(self, reason: OutputTruncationReason) -> None:
        """记录后端观察到的输出中断。"""
        self._reasons.add(reason)

    @property
    def stats(self) -> CommandOutputStats:
        """返回两个流的原始字节数与保留量。"""
        out, err = self._data
        sent, errors = self._total
        return CommandOutputStats(sent, errors, len(out), len(err), frozenset(self._reasons))

    @property
    def truncated(self) -> bool:
        """是否发生截断。"""
        return bool(self._reasons)

    def _text(self, index: int) -> str:
        buf = self._data[index]
        if self._total[index] == len(buf):
            return buf.decode(errors="replace")
        return "\n\n[中间输出已省略]\n\n".join(
            part.decode(errors="replace") for part in (buf[:self._head], buf[self._head:])
        )

    @property
    def stdout(self) -> str:
        """解码保留的标准输出。"""
        return self._text(0)

    @property
    def stderr(self) -> str:
        """解码保留的标准错误。"""
        return self._text(1)
