"""Session-local capabilities. A factory owns its resources through the supplied ExitStack."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from typing import TYPE_CHECKING, Protocol

from .config import Profile
from .files import Workspace, resolve_workspace
from .hooks import Hook
from .memory import Memory, MemoryErrorLocal
from .policies import FilesHook, MemoryHook, SkillHook, TasksHook, WebPolicy
from .providers import Answer
from .skills import Skills
from .tables import Tables
from .tasks import Tasks
from .tools import Tool, ToolCall
from .web import Web, public_url

if TYPE_CHECKING:
    from .harness import Session


class Capability(Protocol):
    commands: Mapping[str, str] = {}
    task_commands: tuple[str, ...] = ()
    hints: tuple[str, ...] = ()
    walkthrough: tuple[tuple[str, str], ...] = ()
    title: str = ""
    demo_query: Callable[[str], Answer | ToolCall] | None = None

    def tools(self) -> tuple[Tool, ...]:
        return ()

    def hooks(self) -> tuple[Hook, ...]:
        return ()

    def local(self, session: "Session", line: str) -> str | None:
        return None

    def reset(self) -> None:
        return None

    def context(self) -> str:
        return ""

    def notice(self) -> str:
        return ""


Factory = Callable[[Profile, ExitStack], Capability]


class WebCapability(Capability):
    commands = {
        "/search": "принудительный поиск по запросу",
        "/sources": "источники последнего запроса",
    }
    task_commands = ("/search",)
    hints = (
        "Поиск · /search запрос   /sources   /context",
        "Поисковые запросы и адреса страниц получает Tavily.",
    )

    def __init__(self, profile: Profile, stack: ExitStack) -> None:
        self.web = Web(profile.limits.max_result_chars)
        self.limits = profile.limits

    def tools(self) -> tuple[Tool, ...]:
        return self.web.tools()

    def hooks(self) -> tuple[Hook, ...]:
        return (WebPolicy(self.web, self.limits),)

    def reset(self) -> None:
        self.web.reset()

    def local(self, session: "Session", line: str) -> str | None:
        if line.casefold() == "/sources":
            return self.web.links() or "В последнем ответе нет веб-источников."
        return None


class MemoryCapability(Capability):
    commands = {
        "/memory": "показать записи и перечитать файлы",
        "/remember": "сохранить факт или /remember user предпочтение",
        "/edit": "заменить запись, например /edit M1 новый текст",
        "/forget": "удалить запись по номеру",
        "/accept": "подтвердить предложенную запись",
        "/reject": "отклонить предложение",
    }
    hints: tuple[str, ...] = ("Память · /memory   /remember   /forget   /accept   /reject",)

    def __init__(self, profile: Profile, stack: ExitStack) -> None:
        self.memory = Memory(profile.profile_id)
        if "web" in profile.toolsets:
            self.commands = {**self.commands, "/cite": "сохранить факт со ссылкой · /cite 1 текст"}
        if profile.provider != "demo":
            self.hints += ("Профиль и загруженные заметки входят в запрос к модели.",)

    def tools(self) -> tuple[Tool, ...]:
        return self.memory.tools()

    def hooks(self) -> tuple[Hook, ...]:
        return (MemoryHook(self.memory),)

    def reset(self) -> None:
        self.memory.reload()

    def local(self, session: "Session", line: str) -> str | None:
        parts = line.strip().split(None, 1)
        command = parts[0] if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        sub = rest.split(None, 1)
        ident = sub[0] if sub else ""
        text = sub[1].strip() if len(sub) > 1 else ""
        if command.casefold() == "/cite" and session.web:
            source = session.web.sources.get(ident)
            if not source or not text.strip() or not (url := public_url(source.url)):
                raise MemoryErrorLocal("Укажите номер из /sources и текст факта.")
            return self.memory.command(f"/remember fact {text.strip()} · {url}")
        if command.casefold().rstrip(":,") not in {"/edit", "/forget"}:
            return self.memory.command(line)
        old = self.memory.entries().get(ident.upper())
        before = self.memory.files.copy()
        result = self.memory.command(line)
        if old and before != self.memory.files:
            session.forget_context(old[2].split(" · http")[0])
        return result

    def context(self) -> str:
        return f"Память: {len(self.memory.context())} симв."

    def notice(self) -> str:
        return self.memory.suggestion() if self.memory.pending else ""


class SkillCapability(Capability):
    commands = {
        "/skills": "перечитать SKILL.md и показать доступные навыки",
        "/skill": "закрепить навык по имени или выбрать auto либо off",
    }
    hints = ("Навыки · /skills   /skill имя   /skill off",)

    def __init__(self, profile: Profile, stack: ExitStack) -> None:
        self.skills = Skills(profile.profile_id)

    def tools(self) -> tuple[Tool, ...]:
        return self.skills.tools()

    def hooks(self) -> tuple[Hook, ...]:
        return (SkillHook(self.skills),)

    def local(self, session: "Session", line: str) -> str | None:
        parts = line.strip().split(None, 1)
        cmd = parts[0] if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd.casefold() in self.commands:
            return self.skills.command(cmd.casefold(), arg)
        return None

    def context(self) -> str:
        info = "Навыки: " + self.skills.mode
        if self.skills.selected and self.skills.mode == "auto":
            info += " · последний выбор: " + self.skills.selected.name
        return info


class FilesCapability(Capability):
    commands = {"/files": "список файлов в рабочей папке или /files подпапка"}
    hints: tuple[str, ...] = ()

    def __init__(self, profile: Profile, stack: ExitStack) -> None:
        self.workspace = Workspace(
            resolve_workspace(profile.workspace), profile.limits.max_result_chars
        )
        self.tables = Tables(self.workspace)
        self.hints = (f"Файлы и таблицы · /files  ({self.workspace.root.name})",)

    def tools(self) -> tuple[Tool, ...]:
        return (*self.workspace.tools(), *self.tables.tools())

    def hooks(self) -> tuple[Hook, ...]:
        return (FilesHook(self.workspace),)

    def local(self, session: "Session", line: str) -> str | None:
        parts = line.strip().split(None, 1)
        cmd = parts[0] if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd.casefold() == "/files":
            return self.workspace.list_local(arg or ".")
        return None

    def context(self) -> str:
        return f"Рабочая папка: {self.workspace.root}"


class TasksCapability(Capability):
    commands = {
        "/tasks": "показать задачи (/tasks all, /tasks done, /tasks #тег)",
        "/task": "добавить/закрыть/удалить задачу (/task add|done|reopen|del)",
    }
    hints = ("Задачи · /tasks   /task add текст   /task done T1",)

    def __init__(self, profile: Profile, stack: ExitStack) -> None:
        self.tasks = Tasks(profile.profile_id, profile.limits.max_result_chars)

    def tools(self) -> tuple[Tool, ...]:
        return self.tasks.tools()

    def hooks(self) -> tuple[Hook, ...]:
        return (TasksHook(),)

    def local(self, session: "Session", line: str) -> str | None:
        return self.tasks.command(line)

    def context(self) -> str:
        open_count, total = self.tasks.count_open()
        return f"Задачи: открыто {open_count} из {total}"


class Basic(Capability):
    title = "◆ Agent · локальные инструменты"
    walkthrough = (
        ("Вычисление", "12 × 7"),
        ("Дробный результат", "5 / 4"),
        ("Поиск в учебных вакансиях", "вакансии Python"),
        ("Поиск без совпадений", "вакансии Rust"),
    )

    def tools(self) -> tuple[Tool, ...]:
        from .demo import basic_tools

        return basic_tools()


BUILTINS: dict[str, Factory] = {
    "basic": lambda profile, stack: Basic(),
    "web": WebCapability,
    "memory": MemoryCapability,
    "skills": SkillCapability,
    "files": FilesCapability,
    "tasks": TasksCapability,
}
