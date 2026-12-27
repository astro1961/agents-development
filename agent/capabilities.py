"""Session-local capabilities. A factory owns its resources through the supplied ExitStack."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from .config import Profile
from .hooks import Hook
from .memory import Memory, MemoryErrorLocal
from .policies import Isolation, MemoryHook, SkillHook, WebPolicy
from .providers import Answer
from .skills import Skills
from .tools import Tool, ToolCall
from .web import Web, public_url

if TYPE_CHECKING:
    from .harness import Session

DEMO_PROFILE = Path(__file__).with_name("marketplace.toml")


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
        return (Isolation(), WebPolicy(self.web, self.limits))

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
        self.memory = Memory(profile.profile_id, profile.folder("memory"))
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
        command, _, rest = line.partition(" ")
        ident, _, text = rest.strip().partition(" ")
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
        self.skills = Skills(profile.profile_id, profile.folder("skills"))

    def tools(self) -> tuple[Tool, ...]:
        return self.skills.tools()

    def hooks(self) -> tuple[Hook, ...]:
        return (SkillHook(self.skills),)

    def local(self, session: "Session", line: str) -> str | None:
        cmd, _, arg = line.partition(" ")
        if cmd.casefold() in self.commands:
            return self.skills.command(cmd.casefold(), arg.strip())
        return None

    def context(self) -> str:
        info = "Навыки: " + self.skills.mode
        if self.skills.selected and self.skills.mode == "auto":
            info += " · последний выбор: " + self.skills.selected.name
        return info


class Basic(Capability):
    def tools(self) -> tuple[Tool, ...]:
        from .demo import basic_tools

        return basic_tools()


class Marketplace(Capability):
    title = "◆ ЛЮМЕН    /    Аналитик директора    ·    WB + Ozon"
    walkthrough = (
        ("Сколько магазин заработал за неделю?", "прибыль за 7 дней"),
        ("Какие товары продаются в убыток?", "убытки за 7 дней"),
        ("Что съело маржу подсветки на Ozon?", "экономика B02 Ozon"),
        ("Как тот же товар продаётся на Wildberries?", "экономика B02 WB"),
    )

    def __init__(self, profile: Profile, stack: ExitStack) -> None:
        from .marketplace.tools import HINT, local_query, sample_tools

        self._tools = stack.enter_context(sample_tools())
        self.demo_query = local_query
        self.hints = (HINT,)
        if (
            profile.provider != "demo"
            and {"get_loss_makers", "get_unit_economics"} <= profile.tools
        ):
            self.hints += ("Спросите «Какой товар убыточен на Ozon за неделю? Разбери расходы».",)

    def tools(self) -> tuple[Tool, ...]:
        return self._tools


def _subagents(profile: Profile, stack: ExitStack) -> Capability:
    from .subagents import Subagents

    return Subagents(profile)


def _learning(profile: Profile, stack: ExitStack) -> Capability:
    from .learning import Learning

    return Learning(profile)


BUILTINS: dict[str, Factory] = {
    "learning": _learning,
    "subagents": _subagents,
    "basic": lambda profile, stack: Basic(),
    "web": WebCapability,
    "memory": MemoryCapability,
    "skills": SkillCapability,
    "marketplace": Marketplace,
}


def implicit(profile: Profile) -> set[str]:
    from .marketplace.tools import REPORTS

    names = {"basic"}
    if profile.tools.intersection(REPORTS):
        names.add("marketplace")
    return names
