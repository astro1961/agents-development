"""Bounded private Markdown storage shared by profile components."""

import fcntl
import os
import re
import stat
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

SECRET = re.compile(
    r"(?im)"
    r"(?:\b|_)(?:bearer|password|пароль|secret|token|токен|api[_ -]?key|ключ api)"
    r"""['"]?[ \t]*(?:=[ \t]*['"]?[^\s'"]|:[ \t]*['"][^\s'"])"""
    r"|(?:\b|_)(?:password|пароль|secret|api[_ -]?key|ключ api)"
    r"[ \t]*:[ \t]*(?:[^\s]+(?=[ \t]*$)"
    r"|[^\s]*(?:[a-zA-Zа-яА-ЯёЁ][\d_+/=.-]|[\d_+/=.-][a-zA-Zа-яА-ЯёЁ])[^\s]*|\d{8,})"
    r"|(?:\b|_)(?:token|токен)"
    r"[ \t]*:[ \t]*(?:[a-zA-Z0-9_+/=.-]{4,}(?=[ \t]*$)"
    r"|[^\s]*(?:[a-zA-Zа-яА-ЯёЁ][\d_+/=.-]|[\d_+/=.-][a-zA-Zа-яА-ЯёЁ])[^\s]*|\d{8,})"
    r"|\bauthorization[ \t]*:[ \t]*bearer[ \t]+\S+"
    r"|\bbearer[ \t]+(?!(?:authentication|authorization|tokens?|auth|scheme)\b)"
    r"(?:[a-z0-9._~+/-]*[\d._~+/-][a-z0-9._~+/-]*|[a-z0-9]{12,}|[a-z0-9]{5,}(?=[ \t]*$))"
    r"|(?:sk-|nvapi-|tvly-)[a-z0-9_-]{8,}|-----BEGIN [^\n]*PRIVATE KEY"
)


class MemoryErrorLocal(ValueError):
    """A safe, user-facing error without file contents."""


def read_md(path: Path, limit: int) -> str:
    if path.is_symlink():
        raise MemoryErrorLocal("Ссылки в каталоге профиля запрещены.")
    if not path.exists():
        return ""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise MemoryErrorLocal("Нужен обычный файл Markdown.")
        data = handle.read(limit + 1)
        if len(data) > limit or SECRET.search(data):
            raise MemoryErrorLocal("Проверьте размер и содержимое файла профиля.")
        return data


def write_md(path: Path, content: str) -> None:
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def private_dir(path: Path) -> Path:
    if path.is_symlink():
        raise MemoryErrorLocal("Каталог профиля не должен быть ссылкой.")
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if stat.S_IMODE(path.stat().st_mode) != 0o700:
        path.chmod(0o700)
    return path


_home: ContextVar[Path | None] = ContextVar("agent_home", default=None)


@contextmanager
def isolated_home(path: Path) -> Iterator[None]:
    token = _home.set(path)
    try:
        yield
    finally:
        _home.reset(token)


def profile_path(profile_id: str) -> Path:
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    root = _home.get() or Path(os.environ.get("AGENT_HOME") or state / "agents-development")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", profile_id):
        raise MemoryErrorLocal("Неверное имя профиля.")
    if root.is_symlink() or (root / "profiles").is_symlink():
        raise MemoryErrorLocal("Каталог профиля не должен быть ссылкой.")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    (root / "profiles").mkdir(exist_ok=True, mode=0o700)
    return private_dir(root / "profiles" / profile_id)


@contextmanager
def locked(path: Path) -> Iterator[None]:
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for attempt in range(3):
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if attempt == 2:
                    raise
                time.sleep(0.01)
        yield
    finally:
        os.close(fd)
