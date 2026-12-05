"""Coordinate processes using the same Xiaomi grant on a POSIX host."""
from contextlib import contextmanager
from pathlib import Path
import os
import stat

from .errors import ConfigurationError


@contextmanager
def exclusive_voice(token_path: Path):
    """Use an advisory lock held until exit, including abnormal process exit."""
    try:
        import fcntl
    except ImportError:
        raise ConfigurationError("语音服务需要 Linux、macOS 或 Linux 容器提供进程锁。") from None
    path = token_path.with_name(token_path.name + '.voice.lock')
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR | os.O_NONBLOCK, 0o600)
    except OSError:
        raise ConfigurationError("无法在本机授权目录保护语音任务，请检查运行用户和目录权限。") from None
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise ConfigurationError("语音任务锁文件无效，请核对本机授权目录。")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ConfigurationError("已有语音问答任务在运行，请先暂停原任务。") from None
        yield
    finally:
        os.close(descriptor)
