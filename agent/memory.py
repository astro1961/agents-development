"""Private Markdown per profile. Only the local command handler can persist changes."""

import fcntl
import os
import re
import stat
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from .observability import LOG
from .tools import InvalidArguments, Tool, ToolSpec

_FILES = {"U": "USER.md", "M": "MEMORY.md"}
_HEADERS = {"U": "# Предпочтения пользователя", "M": "# Факты и решения"}
_SECRET = re.compile(
    r"(?i)\b(?:bearer|password|пароль|secret|token|токен|api[_ -]?key|ключ api)\b"
    r"|(?:sk-|nvapi-|tvly-)[a-zA-Z0-9_-]{8,}|-----BEGIN .*PRIVATE KEY"
)


class MemoryErrorLocal(ValueError):
    """A safe, user-facing error without file contents."""


def _check(text: str) -> str:
    text = text.strip()
    if not text or len(text) > 500 or not text.isprintable():
        raise MemoryErrorLocal("Нужна одна строка длиной до 500 символов.")
    if _SECRET.search(text):
        raise MemoryErrorLocal("Не сохраняю возможный секрет.")
    return text


def _read(path: Path, limit: int) -> str:
    if path.is_symlink():
        raise MemoryErrorLocal("Ссылки в каталоге памяти запрещены.")
    if not path.exists():
        return ""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise MemoryErrorLocal("Нужен обычный файл Markdown.")
        data = handle.read(limit + 1)
        if len(data) > limit or _SECRET.search(data):
            raise MemoryErrorLocal("Проверьте размер и содержимое файла памяти.")
        return data


def _write(path: Path, content: str) -> None:
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


class Memory:
    def __init__(self, profile_id: str) -> None:
        state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
        root = Path(os.environ.get("AGENT_HOME") or state / "agents-development")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", profile_id):
            raise MemoryErrorLocal("Неверное имя профиля.")
        self.path = root / "profiles" / profile_id
        self.notes = self.path / "memory"
        for directory in (root, root / "profiles", self.path, self.notes):
            if directory.is_symlink():
                raise MemoryErrorLocal("Каталог памяти не должен быть ссылкой.")
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        for directory in (self.path, self.notes):
            if stat.S_IMODE(directory.stat().st_mode) != 0o700:
                directory.chmod(0o700)
        self.pending: tuple[str, str] | None = None
        self.question = ""
        with self._lock():
            for filename, header in [
                ("SOUL.md", "# Стиль общения"),
                *[(_FILES[k], v) for k, v in _HEADERS.items()],
            ]:
                path = self.path / filename
                if not path.exists() and not path.is_symlink():
                    _write(path, header + "\n")
            self.reload()
        LOG.info("memory_opened")

    @contextmanager
    def _lock(self) -> Iterator[None]:
        fd = os.open(self.path, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
        finally:
            os.close(fd)

    def reload(self) -> None:
        soul = _read(self.path / "SOUL.md", 1500)
        files = {key: _read(self.path / name, 4000) for key, name in _FILES.items()}
        self.soul, self.files = soul, files

    def context(self) -> str:
        return "\n".join([self.soul, *self.files.values()])

    def entries(self) -> dict[str, tuple[str, int, str]]:
        result = {}
        for key, content in self.files.items():
            n = 0
            for index, line in enumerate(content.splitlines()):
                if line.strip() and not line.startswith("#"):
                    n += 1
                    result[f"{key}{n}"] = (key, index, line.removeprefix("- "))
        return result

    def listing(self) -> str:
        lines = [f"{i}  {text}" for i, (_, _, text) in self.entries().items()]
        return f"Память · {self.path}\n" + ("\n".join(lines) or "Пока нет записей.")

    def _change(self, key: str, text: str, index: int | None = None) -> str:
        if text or index is None:
            text = _check(text)
        with self._lock():
            path = self.path / _FILES[key]
            if _read(path, 4000) != self.files[key]:
                raise MemoryErrorLocal("Файл изменён. Введите /memory и повторите команду.")
            lines = self.files[key].splitlines()
            if text and any(t == text and k == key for k, _, t in self.entries().values()):
                return "Такая запись уже есть."
            if index is None:
                lines.append("- " + text)
            elif text:
                lines[index] = "- " + text
            else:
                del lines[index]
            content = "\n".join(lines) + "\n"
            if len(content) > 4000:
                raise MemoryErrorLocal(
                    "Память заполнена. Сократите записи через /edit или /forget."
                )
            _write(path, content)
            self.files[key] = content
        LOG.info("memory_updated", extra={"rows": len(self.entries())})
        return "Сохранено в " + _FILES[key] if text else "Запись удалена."

    def command(self, line: str) -> str | None:
        """Called for user input only, never for model replies or tool observations."""
        cmd, _, rest = line.strip().partition(" ")
        cmd = cmd.casefold().rstrip(":,")
        if cmd == "/memory":
            self.reload()
            return self.listing()
        if cmd in ("/remember", "запомни"):
            self.pending = None
            area, _, message = rest.strip().partition(" ")
            key = {"user": "U", "fact": "M"}.get(area.casefold())
            return self._change(key or "M", message if key else rest)
        if cmd in ("/edit", "/forget"):
            ident, _, text = rest.strip().partition(" ")
            entry = self.entries().get(ident.upper())
            if not entry or (cmd == "/forget" and text):
                raise MemoryErrorLocal("Укажите номер записи из /memory, например M1.")
            key, index, _ = entry
            self.pending = None
            return self._change(key, _check(text) if cmd == "/edit" else "", index)
        if cmd in ("/accept", "/reject"):
            if rest:
                raise MemoryErrorLocal("Введите /accept или /reject без аргументов.")
            if not self.pending:
                return "Нет предложения для подтверждения."
            key, proposal = self.pending
            self.pending = None
            if cmd == "/reject":
                return "Предложение отклонено."
            return self._change(key, proposal)
        return None

    def propose(self, args: Mapping[str, str], timeout: float) -> str:
        key = {"user": "U", "fact": "M"}.get(args["target"])
        quote = args["quote"].strip()
        if not key or quote not in self.question:
            return "Пропущено. Нужна точная цитата текущего сообщения пользователя."
        try:
            quote = _check(quote)
        except MemoryErrorLocal:
            return "Нельзя предлагать эту запись."
        if any(t == quote for _, _, t in self.entries().values()):
            return "Запись уже есть."
        self.pending = (key, quote)
        return "Отложено до подтверждения пользователем. Продолжай отвечать на вопрос."

    def suggestion(self) -> str:
        if not self.pending:
            return ""
        key, text = self.pending
        return f"Запомнить в {_FILES[key]} «{text}»?   /accept или /reject"

    def search(self, args: Mapping[str, str], timeout: float) -> str:
        term = args["query"].strip().casefold()
        if not term or len(term) > 100 or self.notes.is_symlink():
            raise InvalidArguments
        results = []
        for path in sorted(self.notes.glob("*.md"))[:64]:
            for line in _read(path, 32000).splitlines():
                if term in line.casefold():
                    results.append(f"{path.name} · {line[:350]}")
                    if len(results) == 5:
                        return "\n".join(results)
        return "\n".join(results) or "В тематических заметках совпадений нет."

    def tools(self) -> tuple[Tool, ...]:
        return (
            Tool(
                ToolSpec(
                    "memory_propose",
                    "Предложи сохранить точную цитату из текущего "
                    "вопроса. target: user (предпочтение) или fact (факт).",
                    ("target", "quote"),
                ),
                self.propose,
            ),
            Tool(
                ToolSpec("memory_search", "Поиск фразы в личных заметках Markdown.", ("query",)),
                self.search,
            ),
        )
