"""Complete only local commands and permitted Workspace metadata."""

import re
import time
from collections.abc import Iterable, Mapping

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document

from ..files import Workspace, normalize_rel
from ..tools import RejectedArguments

_SUBCOMMANDS = {
    "/think": {"on": "показывать мысли", "off": "скрывать мысли"},
    "/tasks": {
        "overdue": "просрочены",
        "today": "сегодня",
        "week": "следующие 7 дней",
        "open": "открытые задачи",
        "all": "все задачи",
        "done": "закрытые задачи",
    },
    "/task": {
        "due": "перенести срок",
        "repeat": "daily, weekly, monthly или off",
        "remind": "ЧЧ:ММ или off",
        "add": "добавить",
        "done": "закрыть",
        "reopen": "открыть снова",
        "del": "удалить",
    },
    "/agenda": {"on": "включить сводку", "off": "выключить сводку"},
    "/plan": {"clear": "очистить чеклист выполнения"},
    "/skill": {"auto": "выбирать автоматически", "off": "отключить навыки"},
    "/remember": {"user": "сохранить предпочтение"},
}


def _usable_path(path: str) -> bool:
    """An inserted @path must resolve to the same workspace entry."""
    try:
        return "/".join(normalize_rel(path)) == path
    except RejectedArguments:
        return False


def dir_entries(
    workspace: Workspace | None, folder: str = "", *, limit: int = 80
) -> list[tuple[str, bool]]:
    """Return sorted direct children of a permitted Workspace directory (folders first)."""
    if not workspace or folder.startswith(("/", "~")) or ".." in folder.split("/"):
        return []
    try:
        parts = normalize_rel(folder, allow_root=True)
        rows, _ = workspace.list_entries(
            parts,
            pattern="*",
            max_entries=limit,
            max_depth=0,
            deadline=time.monotonic() + 0.15,
        )
    except (OSError, TimeoutError, RejectedArguments):
        return []
    items = [(path, is_dir) for path, is_dir, _ in rows if _usable_path(path)]
    items.sort(key=lambda item: (not item[1], item[0].rsplit("/", 1)[-1].casefold(), item[0]))
    return items


def entries(
    workspace: Workspace | None, prefix: str = "", *, limit: int = 80
) -> list[tuple[str, bool, int]]:
    if not workspace or prefix.startswith(("/", "~")) or ".." in prefix.split("/"):
        return []
    parent, _, name = prefix.rpartition("/")
    try:
        parts = normalize_rel(parent, allow_root=True)
        if name:
            normalize_rel(name)
        rows, _ = workspace.list_entries(
            parts,
            pattern=name or "*",
            max_entries=limit,
            max_depth=2,
            deadline=time.monotonic() + 0.15,
        )
        return [
            (path, folder, size)
            for path, folder, size in rows
            if _usable_path(path) and path.casefold().startswith(prefix.casefold())
        ]
    except (OSError, TimeoutError, RejectedArguments):
        return []


class SmithCompleter(Completer):
    def __init__(
        self,
        commands: Mapping[str, str],
        workspace: Workspace | None = None,
        models: Mapping[str, str] | None = None,
    ) -> None:
        self.commands = commands
        self.workspace = workspace
        self.subcommands = {**_SUBCOMMANDS, "/model": dict(models or {})}

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        before = document.current_line_before_cursor
        match = re.search(r"@([^\s@]*)$", before)
        if match:
            prefix = match[1]
            for path, folder, size in entries(self.workspace, prefix):
                value = path + ("/" if folder else "")
                meta = (
                    "папка" if folder else f"{size / 1024:.1f} КБ" if size >= 1024 else f"{size} Б"
                )
                yield Completion(value, -len(prefix), display_meta=meta)
        elif before.startswith("/"):
            cmd, space, part = before.casefold().partition(" ")
            if space and cmd not in self.commands:
                return
            values = self.subcommands.get(cmd, {}) if space else self.commands
            prefix = part if space else cmd
            for value, desc in values.items():
                if value.startswith(prefix) and value != prefix:
                    yield Completion(value, -len(prefix), display_meta=desc)
