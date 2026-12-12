"""在 Linux 容器内直接执行的命令助手，只依赖标准库。"""
import json
import logging
import os
import signal
import subprocess
import sys
import time
from contextlib import nullcontext, suppress
from pathlib import Path


def main() -> None:
    """读取固定 argv，结束时回收临时输入。"""
    loader, kind, payload, timeout, stdin, dest = sys.argv[1:]
    try:
        args = ([sys.executable, "-X", "utf8", "-u", "-c", loader, payload]
                if kind == "python" else ["/bin/sh", "-c", payload])
        source = Path(stdin).open("rb") if stdin else nullcontext(subprocess.DEVNULL)
        with source as input_file:
            process = subprocess.Popen(args, stdin=input_file, start_new_session=True)
        try:
            code, reason = process.wait(timeout=float(timeout)), "exited"
        except subprocess.TimeoutExpired:
            deadline = time.monotonic() + 0.5
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=0.5)
            # 前台提前退出后，仍需回收同组忽略 TERM 的进程。
            with suppress(ProcessLookupError):
                os.killpg(process.pid, 0)
                time.sleep(max(0, deadline - time.monotonic()))
                os.killpg(process.pid, signal.SIGKILL)
            code, reason = process.wait(), "timed_out"
        Path(dest).write_text(json.dumps({"reason": reason, "returncode": code}), encoding="utf-8")
    finally:
        for path in filter(None, (payload if kind == "python" else "", stdin)):
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                logging.getLogger(__name__).debug("容器临时文件删除失败 %s", path, exc_info=True)

if __name__ == "__main__":
    main()
