"""Session-local capabilities. A factory owns its resources through the supplied ExitStack."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from typing import TYPE_CHECKING, Protocol

from .config import Profile
from .files import Workspace, resolve_workspace
from .graphics import Graphics, has_magick
from .image_generation import available_image_models, resolve_for_profile
from .memory import Memory, MemoryErrorLocal
from .plan import WorkPlan
from .providers import Answer
from .skills import Skills
from .tables import Tables
from .tasks import Tasks
from .tools import Tool, ToolCall
from .web import Web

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
        "/sources": "источники текущей сессии",
    }
    task_commands = ("/search",)
    hints = ("Поиск · /search запрос   /sources",)

    def __init__(self, profile: Profile, stack: ExitStack) -> None:
        self.web = Web(profile.limits.max_result_chars)

    def tools(self) -> tuple[Tool, ...]:
        return self.web.tools()

    def reset(self) -> None:
        self.web.reset()

    def local(self, session: "Session", line: str) -> str | None:
        if line.casefold() == "/sources":
            return self.web.links() or "В текущей сессии нет веб-источников."
        return None


class MemoryCapability(Capability):
    commands = {
        "/memory": "показать записи, источники и даты проверки",
        "/verify": "отметить личную проверку, например /verify M1",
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
            self.commands = {
                **self.commands,
                "/cite": "сохранить факт со ссылкой · /cite 1 текст",
                "/verify": "личная проверка · /verify M1 или /verify M1 2 с номером из /sources",
            }

    def tools(self) -> tuple[Tool, ...]:
        return self.memory.tools()

    def reset(self) -> None:
        self.memory.reload()
        self.memory.question = ""
        self.memory.pending = None

    def local(self, session: "Session", line: str) -> str | None:
        parts = line.strip().split(None, 1)
        command = parts[0] if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        sub = rest.split(None, 1)
        ident = sub[0] if sub else ""
        text = sub[1].strip() if len(sub) > 1 else ""
        cmd = command.casefold().rstrip(":,")
        if session.web and (cmd == "/cite" or (cmd == "/verify" and text)):
            source = session.web.sources.get(ident if cmd == "/cite" else text)
            if not source or not text:
                raise MemoryErrorLocal("Укажите номер из /sources и текст факта или ID заметки.")
            if cmd == "/cite":
                return self.memory.cite(text, source.url)
            return self.memory.verify(ident, source.url)
        if cmd not in {"/edit", "/forget", "/accept"}:
            return self.memory.command(line)
        before = {(key, note.text) for key, _, note in self.memory.entries().values()}
        result = self.memory.command(line)
        after = {(key, note.text) for key, _, note in self.memory.entries().values()}
        for _, removed in before - after:
            if removed.strip():
                session.forget_context(removed)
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
    commands = {
        "/files": "список файлов в рабочей папке или /files подпапка",
        "/find": "локальный поиск · /find docs;reports -- текст",
    }
    hints: tuple[str, ...] = ()

    def __init__(self, profile: Profile, stack: ExitStack) -> None:
        self.workspace = Workspace(
            resolve_workspace(profile.workspace), profile.limits.max_result_chars
        )
        self.tables = Tables(self.workspace)
        self.hints = (f"Файлы и таблицы · /files  ({self.workspace.root.name})",)

    def tools(self) -> tuple[Tool, ...]:
        return (*self.workspace.tools(), *self.tables.tools())

    def local(self, session: "Session", line: str) -> str | None:
        parts = line.strip().split(None, 1)
        cmd = parts[0] if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd.casefold() == "/find":
            return self.workspace.find_local(arg)
        if cmd.casefold() == "/files":
            return self.workspace.list_local(arg or ".")
        return None

    def context(self) -> str:
        return f"Рабочая папка: {self.workspace.root}"


class GraphicsCapability(Capability):
    def __init__(self, workspace: Workspace, profile: Profile | None = None) -> None:
        if profile is not None:
            selected = resolve_for_profile(profile.profile_id, profile.model_key)
        else:
            avail = available_image_models()
            selected = avail[0] if avail else None
        enabled = has_magick() and selected is not None
        self.graphics = Graphics(
            workspace, image_model=selected if enabled else None, image_enabled=enabled
        )

    def tools(self) -> tuple[Tool, ...]:
        return self.graphics.tools()


class TasksCapability(Capability):
    commands = {
        "/agenda": "сводка по срокам · /agenda on ЧЧ:ММ · /agenda off",
        "/tasks": "показать задачи (/tasks all|done, /tasks overdue|today|week, /tasks #тег)",
        "/task": "задачи · /task add|done|reopen|del|due|repeat|remind",
    }
    hints = ("Задачи · /tasks   /agenda   /task add текст   /task done T1",)

    def __init__(self, profile: Profile, stack: ExitStack) -> None:
        self.tasks = Tasks(profile.profile_id, profile.limits.max_result_chars)

    def tools(self) -> tuple[Tool, ...]:
        return self.tasks.tools()

    def local(self, session: "Session", line: str) -> str | None:
        return self.tasks.command(line)

    def context(self) -> str:
        open_count, total = self.tasks.count_open()
        return f"Задачи: открыто {open_count} из {total}"


class PlanCapability(Capability):
    commands = {
        "/plan": "показать текущий чеклист выполнения или /plan clear",
    }
    hints: tuple[str, ...] = ()

    def __init__(self, profile: Profile, stack: ExitStack) -> None:
        self.plan = WorkPlan()

    def tools(self) -> tuple[Tool, ...]:
        return self.plan.tools()

    def local(self, session: "Session", line: str) -> str | None:
        return self.plan.command(line)

    def reset(self) -> None:
        self.plan.reset()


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
    "plan": PlanCapability,
}
