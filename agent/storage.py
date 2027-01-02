"""Bounded private Markdown storage shared by profile components."""

import errno
import fcntl
import json
import os
import re
import stat
import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_SECRET_NEEDLES = (
    "_agent_key",
    "bearer",
    "password",
    "пароль",
    "secret",
    "token",
    "токен",
    "api",
    "sk-",
    "nvapi-",
    "tvly-",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "akia",
    "asia",
    "aiza",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxr-",
    "xoxs-",
    "xapp-",
    "eyj",
    "://",
    "-----begin ",
)
_TELEGRAM_TOKEN_PATTERN = r"(?-i:(?<![\w:])\d{8,12}:[A-Za-z0-9_-]{30,}(?![A-Za-z0-9_-]))"
_TELEGRAM_TOKEN = re.compile(_TELEGRAM_TOKEN_PATTERN)
SECRET = re.compile(
    r"(?im)"
    r"""\b\w+_agent_key['"]?[ \t]*[=:][ \t]*\S+|"""
    r"(?:(?<!\w)|_)(?:"
    r"(?:bearer|password|пароль|secret|token|токен|api[_ -]?key|ключ api)"
    r"""['"]?[ \t]*(?:=(?!=)[ \t]*(?:['"][^\s'"]|"""
    r"""(?!None\b|True\b|False\b|null\b|undefined\b)(?![a-zA-Z_][\w.]*[\[(])[^\s'"=])"""
    r"""|:[ \t]*['"][^\s'"])"""
    r"|(?:password|пароль|secret|api[_ -]?key|ключ api)"
    r"[ \t]*:[ \t]*(?:\S{64}|\S{1,64}(?=[ \t]*$)"
    r"|\S{0,64}(?:[a-zA-Zа-яА-ЯёЁ][\d_+/=.-]|[\d_+/=.-][a-zA-Zа-яА-ЯёЁ])|\d{8})"
    r"|(?:token|токен)"
    r"[ \t]*:[ \t]*(?:\S{64}|[a-zA-Z0-9_+/=.-]{4,64}(?=[ \t]*$)"
    r"|\S{0,64}(?:[a-zA-Zа-яА-ЯёЁ][\d_+/=.-]|[\d_+/=.-][a-zA-Zа-яА-ЯёЁ])|\d{8})"
    r"|authorization[ \t]*:[ \t]*bearer[ \t]+\S+"
    r"|bearer[ \t]+(?!(?:authentication|authorization|tokens?|auth|scheme)\b)"
    r"(?:[a-z0-9._~+/-]{0,64}[\d._~+/-]|[a-z0-9]{12}|[a-z0-9]{5,64}(?=[ \t]*$))"
    r")"
    r"|(?<!\w)(?:sk-|nvapi-|tvly-)[a-z0-9_-]{8}"
    r"|(?-i:(?<!\w)(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}))"
    r"|(?-i:\b(?:AKIA|ASIA)[0-9A-Z]{16}\b)"
    r"|(?-i:(?<!\w)AIza[0-9A-Za-z_-]{25,})"
    r"|(?-i:(?<!\w)(?:xox[baprs]-[0-9A-Za-z-]{10,}|xapp-[0-9A-Za-z-]{15,}))"
    r"|(?-i:(?<!\w)eyJ[A-Za-z0-9_-]{6,}\.eyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}(?![A-Za-z0-9_-]))"
    r"|" + _TELEGRAM_TOKEN_PATTERN + r""
    r"|(?:https?|ftps?|postgres(?:ql)?|mysql|mariadb|redis|rediss|mongodb(?:\+srv)?|"
    r"amqps?|smtps?|ssh|ldaps?|sftp)://[^/\s:@?#]+:[^/\s@?#]+@"
    r"|-----BEGIN [A-Z0-9 -]{0,40}PRIVATE KEY"
)


def has_secret(text: str) -> bool:
    folded = text.casefold()
    if not any(needle in folded for needle in _SECRET_NEEDLES):
        return bool(":" in text and _TELEGRAM_TOKEN.search(text))
    return SECRET.search(text) is not None


_PEM_START = re.compile(r"-----BEGIN [A-Z0-9 -]{0,40}PRIVATE KEY", re.I)
_PEM_END = re.compile(r"-----END [A-Z0-9 -]{0,40}PRIVATE KEY-----", re.I)


def mask_secrets(text: str) -> str:
    """Keep line numbers stable. SECRET matches prefixes, so hide the whole line."""
    if not has_secret(text):
        return text
    lines = text.splitlines(keepends=True)
    in_key = False
    for index, line in enumerate(lines):
        if not in_key and not has_secret(line):
            continue
        in_key = (in_key or bool(_PEM_START.search(line))) and not _PEM_END.search(line)
        lines[index] = "[скрыто]" + line[len(line.rstrip("\r\n")) :]
    return "".join(lines)


class MemoryErrorLocal(ValueError):
    """A safe, user-facing error without file contents."""


def read_builtin_text(path: Path, limit: int) -> str:
    """Read packaged read-only files (allows uv hardlinks while still refusing symlinks)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return ""
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MemoryErrorLocal("Ссылки в системных ресурсах запрещены.") from None
        raise
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise MemoryErrorLocal("Нужен обычный файл.")
        data = handle.read(limit + 1)
        if len(data) > limit or has_secret(data):
            raise MemoryErrorLocal("Проверьте размер и содержимое ресурса.")
        return data


def read_md(path: Path, limit: int) -> str:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return ""
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MemoryErrorLocal("Ссылки в каталоге профиля запрещены.") from None
        raise
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise MemoryErrorLocal("Нужен обычный файл Markdown.")
        data = handle.read(limit + 1)
        if len(data) > limit or has_secret(data):
            raise MemoryErrorLocal("Проверьте размер и содержимое файла профиля.")
        return data


def write_md(path: Path, content: str) -> None:
    if path.parent.is_symlink():
        raise MemoryErrorLocal("Каталог профиля не должен быть ссылкой.")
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
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise MemoryErrorLocal("Каталог профиля не должен быть ссылкой.") from None
        raise
    try:
        info = os.fstat(fd)
        if stat.S_IMODE(info.st_mode) != 0o700:
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)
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
    private_dir(root)
    private_dir(root / "profiles")
    return private_dir(root / "profiles" / profile_id)


_SETTINGS_MODEL_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_LOCAL_TAG = re.compile(
    r"(?:[a-zA-Z0-9][a-zA-Z0-9_.-]*/)*[a-zA-Z0-9][a-zA-Z0-9_.-]*(?::[a-zA-Z0-9][a-zA-Z0-9_.-]*)?"
)


def valid_local_tag(tag: str) -> bool:
    return (
        0 < len(tag) <= 160
        and bool(_LOCAL_TAG.fullmatch(tag))
        and not re.search(r"[:_-]cloud(?:$|[:_-])", tag, re.I)
        and not has_secret(tag)
    )


def _valid_model_setting(model: str) -> bool:
    return bool(_SETTINGS_MODEL_RE.fullmatch(model)) or (
        model.startswith("local:") and valid_local_tag(model[6:])
    )


_MAX_SETTINGS_BYTES = 4096


def load_settings(profile_id: str) -> dict[str, object]:
    """Read validated per-profile UI/runtime preferences (model, show_thinking)."""
    try:
        path = profile_path(profile_id) / "settings.json"
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (FileNotFoundError, OSError, MemoryErrorLocal):
        return {}
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return {}
            raw = handle.read(_MAX_SETTINGS_BYTES + 1)
    except (OSError, UnicodeError):
        return {}
    if len(raw) > _MAX_SETTINGS_BYTES:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    clean: dict[str, object] = {}
    model = parsed.get("model")
    if isinstance(model, str) and model.casefold() != "demo" and _valid_model_setting(model):
        clean["model"] = model
    image_model = parsed.get("image_model")
    if isinstance(image_model, str) and _SETTINGS_MODEL_RE.fullmatch(image_model):
        clean["image_model"] = image_model
    show_thinking = parsed.get("show_thinking")
    if type(show_thinking) is bool:
        clean["show_thinking"] = show_thinking
    return clean


def save_settings(profile_id: str, updates: Mapping[str, object]) -> dict[str, object]:
    """Atomically merge and persist validated per-profile settings (mode 0600)."""
    folder = profile_path(profile_id)
    path = folder / "settings.json"
    with locked(folder):
        if path.is_symlink():
            raise MemoryErrorLocal("Файл настроек не должен быть ссылкой.")
        current = load_settings(profile_id)
        if "model" in updates:
            model = updates["model"]
            if (
                isinstance(model, str)
                and model.casefold() != "demo"
                and _valid_model_setting(model)
            ):
                current["model"] = model
            elif model is None:
                current.pop("model", None)
        if "image_model" in updates:
            image_model = updates["image_model"]
            if isinstance(image_model, str) and _SETTINGS_MODEL_RE.fullmatch(image_model):
                current["image_model"] = image_model
            elif image_model is None:
                current.pop("image_model", None)
        if "show_thinking" in updates and type(updates["show_thinking"]) is bool:
            current["show_thinking"] = updates["show_thinking"]
        write_md(path, json.dumps(current, ensure_ascii=False, indent=2) + "\n")
    return current


@contextmanager
def locked(path: Path, *, timeout: float = 2.0) -> Iterator[None]:
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        deadline = time.monotonic() + max(0.0, timeout)
        delay = 0.005
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.05)
        yield
    finally:
        os.close(fd)
