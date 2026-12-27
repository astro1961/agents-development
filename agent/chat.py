"""Interactive terminal session with optional profile-scoped archives."""

import argparse
import json
import os
import re
import shlex
import shutil
import sys
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from prompt_toolkit import PromptSession, print_formatted_text
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.filters import is_done
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.layout import ConditionalContainer, FormattedTextControl, HSplit, Window
from prompt_toolkit.shortcuts import clear
from prompt_toolkit.styles import Style

from .config import load_profile
from .core import Result, run_task
from .demo import DemoProvider
from .harness import Session
from .hooks import Deny, Hook, TaskContext
from .marketplace.tools import HINT, REPORTS
from .memory import MemoryErrorLocal
from .nvidia import NVIDIAProvider
from .observability import LOG
from .providers import Observation, Provider, Request
from .runtime import open_session
from .tools import ToolCall

COMMANDS = {
    "/new": "новая сессия",
    "/clear": "очистить экран",
    "/stats": "статистика",
    "/tools": "инструменты",
    "/hooks": "активные хуки профиля",
    "/profile": "текущий профиль и наборы инструментов",
    "/context": "история, объём памяти и инструменты",
    "/model": "модель",
    "/help": "справка",
    "/exit": "выход",
}
WEB_COMMANDS = {
    "/search": "принудительный поиск по запросу",
    "/sources": "источники последнего запроса",
}
SESSION_COMMANDS = {
    "/sessions": "последние диалоги профиля",
    "/resume": "продолжить последний диалог или /resume ID",
    "/private": "новый диалог без записи истории на диск",
}
SKILL_COMMANDS = {
    "/skills": "перечитать SKILL.md и показать доступные навыки",
    "/skill": "закрепить навык по имени или выбрать auto либо off",
}
MEMORY_COMMANDS = {
    "/memory": "показать записи и перечитать файлы",
    "/remember": "сохранить факт или /remember user предпочтение",
    "/edit": "заменить запись, например /edit M1 новый текст",
    "/forget": "удалить запись по номеру",
    "/accept": "подтвердить предложенную запись",
    "/reject": "отклонить предложение",
}
DEMO_STEPS = (
    ("Сколько магазин заработал за неделю?", "прибыль за 7 дней"),
    ("Какие товары продаются в убыток?", "убытки за 7 дней"),
    ("Что съело маржу подсветки на Ozon?", "экономика B02 Ozon"),
    ("Как тот же товар продаётся на Wildberries?", "экономика B02 WB"),
)


STYLE = Style.from_dict({"bottom-toolbar": "bg:#203039 #b1d6d4", "prompt": "bold #58cfc0"})


def api_key() -> str:
    if key := os.environ.get("NVIDIA_API_KEY", "").strip():
        return key
    try:
        with (Path.home() / ".hermes" / ".env").open() as file:
            for line in file:
                match = re.match(r"^\s*(?:export\s+)?NVIDIA_API_KEY\s*=\s*(.*)$", line)
                if match:
                    values = shlex.split(match[1], comments=True)
                    return values[0] if len(values) == 1 else ""
    except (OSError, ValueError):
        LOG.warning("key_file_unavailable")
    return ""


@dataclass
class Stats:
    start: float = field(default_factory=time.monotonic)
    incoming: int = 0
    outgoing: int = 0
    context: int | None = None
    last: int = 0
    requests: int = 0
    measured: int = 0
    tools: int = 0
    reasoning_chars: int = 0
    reasoning_tokens: int = 0

    def record(self, counts: dict[str, int]) -> None:
        self.reasoning_tokens += counts.get("reasoning_tokens", 0)
        self.context = counts.get("prompt_tokens")
        if self.context is not None and "completion_tokens" in counts:
            self.measured += 1
            self.incoming += self.context
            self.outgoing += counts["completion_tokens"]

    def line(self) -> str:
        m, s = divmod(int(time.monotonic() - self.start), 60)
        ctx = self.context if self.context is not None else "—"
        total = str(self.incoming + self.outgoing) if self.measured else "—"
        partial = "*" if self.measured < self.requests else ""
        base = f" {m:02}:{s:02}   ctx {ctx}   Σ {total}{partial}   {self.last / 1000:.2f}s"
        detail = f"   ↑{self.incoming} ↓{self.outgoing}" if self.measured else ""
        return base + detail if len(base + detail) < shutil.get_terminal_size().columns else base


def safe(text: str) -> str:
    return "".join(c for c in text if c.isprintable() or c in "\n\t")


def chat_main(argv: Sequence[str], errors: dict[str, str]) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m agent chat")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", type=Path, default=Path(__file__).with_name("nvidia.toml"))
    mode.add_argument("--demo", action="store_true", help="локальный показ магазина «Люмен»")
    args = parser.parse_args(argv)
    if args.demo:
        args.profile = Path(__file__).with_name("marketplace.toml")
    with ExitStack() as stack:
        try:
            session = stack.enter_context(open_session(load_profile(args.profile), chat=True))
        except MemoryErrorLocal:
            LOG.error("memory_open_failed")
            print(errors["memory_error"], file=sys.stderr)
            return 1
        except (OSError, ValueError):
            LOG.error("profile_failed")
            print(errors["config_error"], file=sys.stderr)
            return 1
        return chat_loop(session, errors, demo=args.demo)


def chat_loop(session: Session, errors: dict[str, str], *, demo: bool = False) -> int:
    profile = session.profile
    cloud = profile.provider == "nvidia"
    model = profile.model.name if cloud else "DemoProvider"
    commands = COMMANDS.copy()
    if session.memory:
        commands.update(MEMORY_COMMANDS)
    if session.web:
        commands.update(WEB_COMMANDS)
    if session.archive:
        commands.update(SESSION_COMMANDS)
    if session.skills:
        commands.update(SKILL_COMMANDS)
    if profile.limits.history_chars:
        commands["/compact"] = "сжать историю, оставив последнюю пару реплик"
    stats = Stats()
    writing = False

    waiting = False

    def clear_wait() -> None:
        nonlocal waiting
        if waiting:
            print("\r\033[2K", end="", flush=True)
            waiting = False

    def show_warning() -> None:
        if session.archive and session.archive.warning:
            print(session.archive.warning)
            session.archive.warning = ""

    def emit(text: str) -> None:
        nonlocal writing
        if tty and waiting:
            print("\r\033[2K  … отвечает", flush=True)
        clear_wait()
        print(safe(text), end="", flush=True)
        writing = True

    class Display(Hook):
        def before_model(self, ctx: TaskContext, request: Request) -> Request:
            nonlocal waiting
            if tty and cloud:
                waiting = True
                print("\r\033[2K  … думает", end="", flush=True)
            return request

        def on_task_end(self, ctx: TaskContext, result: Result) -> None:
            for response in ctx.responses:
                stats.record(response.usage)
            stats.reasoning_chars += result.reasoning_chars

        def after_tool(self, ctx: TaskContext, observation: Observation) -> str:
            if not ctx.cached:
                show_tool(observation.call, ctx.tool_ms)
            return observation.result

    session.hooks.entries += (Display(),)

    def show_tool(call: ToolCall, millis: float) -> None:
        nonlocal writing
        clear_wait()
        if writing:
            print()
            writing = False
        name = call.name
        if name == "skill_load" and session.skills and session.skills.selected:
            name += " " + session.skills.selected.name
        print(f"  ✓ {name}  {millis:.1f} ms", flush=True)

    def approve(call: ToolCall) -> bool | Deny:
        nonlocal writing
        clear_wait()
        if writing:
            print()
            writing = False
        arguments = json.dumps(dict(call.arguments), ensure_ascii=False)
        print(safe(f"  Подтверждение · {call.name} {arguments}"))
        try:
            answer = input("  Разрешить этот вызов? [да/Нет] ")
        except EOFError:
            return False
        if answer.strip().casefold() in {"да", "yes"}:
            return True
        return Deny("Пользователь отклонил действие. Продолжи без него.", terminal=False)

    provider: Provider = DemoProvider()
    if cloud:
        key = api_key()
        if not key:
            print(errors["missing_key"], file=sys.stderr)
            return 1
        transforms = any(type(h).after_model is not Hook.after_model for h in session.hooks.entries)
        provider = NVIDIAProvider(key, emit=None if transforms else emit)
    tty = sys.stdin.isatty() and sys.stdout.isatty()

    def editor() -> PromptSession[str] | None:
        if not tty:
            return None
        ui: PromptSession[str] = PromptSession(
            [("class:prompt", " › ")],
            style=STYLE,
            completer=WordCompleter(list(commands), sentence=True),
            complete_while_typing=False,
            refresh_interval=1,
        )

        # The built-in toolbar is hidden on terminals without cursor position reports.
        bar = Window(
            FormattedTextControl(lambda: stats.line()), height=1, style="class:bottom-toolbar"
        )
        ui.layout.container = HSplit([ui.layout.container, ConditionalContainer(bar, ~is_done)])
        return ui

    prompt = editor()
    LOG.info("chat_started")
    steps = DEMO_STEPS if demo else ()
    step = 0

    def heading(title: str) -> None:
        if tty:
            print_formatted_text(FormattedText([("bold #58cfc0", title)]))
        else:
            print(title)

    if demo:
        LOG.info("market_walkthrough_started")
        heading("◆ ЛЮМЕН    /    Аналитик директора    ·    WB + Ozon")
        print("  Учебный магазин освещения  ·  локальный показ без сети и LLM")
    else:
        print(f"◆ Agent  ·  {model}  ·  /help")
        if profile.tools.intersection(REPORTS):
            print("  " + HINT)
            if cloud and {"get_loss_makers", "get_unit_economics"} <= profile.tools:
                print("  Спросите «Какой товар убыточен на Ozon за неделю? Разбери расходы».")
    if session.web:
        heading("  Поиск · /search запрос   /sources   /context")
        print("  Поисковые запросы и адреса страниц получает Tavily.")
    if session.memory:
        print("  Память · /memory   /remember   /forget   /accept   /reject")
        if cloud:
            print("  Профиль и загруженные заметки входят в запрос к NVIDIA.")
    if session.archive:
        print("  Диалоги сохраняются локально в Markdown · /sessions   /resume   /private")
    if session.skills:
        print("  Навыки · /skills   /skill имя   /skill off")
    if profile.limits.history_chars:
        print("  Контекст · /context   /compact")
    if cloud:
        print("  Сообщения и результаты инструментов отправляются NVIDIA.")
    while True:
        try:
            if demo and (not tty or step == 0):
                line = ""
            else:
                line = (prompt.prompt() if prompt else input()).strip()
        except EOFError:
            break
        except KeyboardInterrupt:
            continue
        if not line and step < len(steps):
            question, line = steps[step]
            step += 1
            heading(f"\n{step:02} / {len(steps):02}   {question}")
            print(f"  › {line}")
        if not line:
            continue
        try:
            local = session.local(line)
        except MemoryErrorLocal as exc:
            print(str(exc))
            continue
        if local is not None:
            if line.split(" ", 1)[0].casefold() in {"/resume", "/private"}:
                stats = Stats()
                prompt = editor()
            print(safe(local))
            show_warning()
            continue
        if line == "/exit":
            break
        if line == "/new":
            if demo:
                step = 0
            try:
                session.reset()
            except (OSError, ValueError):
                print(errors["memory_error"])
                continue
            stats = Stats()
            prompt = editor()
            LOG.info("chat_reset")
            print("Новая сессия")
        elif line == "/clear":
            if tty:
                clear()
        elif line == "/model":
            print(model)
        elif line == "/tools":
            for spec in session.tools:
                print(f"  {spec.name}({', '.join(spec.parameters)})  ·  {spec.description}")
        elif line == "/stats":
            print(stats.line())
            print(
                f"  Запросов: {stats.requests}  ·  инструментов: {stats.tools}"
                f"  ·  пары: {session.history_size}/{profile.limits.history_turns}"
            )
            if cloud:
                print(
                    f"  Вход: {stats.incoming}  ·  выход: {stats.outgoing}"
                    f"  ·  с данными о расходе: {stats.measured}/{stats.requests}"
                )
                print("  ctx — вход последнего запроса. * — неполные данные.")
                if stats.reasoning_chars or stats.reasoning_tokens:
                    print(
                        f"  Рассуждения по данным API · символов: {stats.reasoning_chars or '—'}"
                        f" · токенов: {stats.reasoning_tokens or '—'}"
                    )
        elif line.startswith("/") and not (session.web and line.startswith("/search ")):
            for name, desc in commands.items():
                print(f"  {name:8}  {desc}")
            print("  Ctrl+C — отмена  ·  Ctrl+D — выход  ·  Tab — дополнение")
        else:
            writing = False
            measured = stats.measured
            result = run_task(line, session, provider, approve=approve if tty else None)
            clear_wait()
            stats.last = result.duration_ms
            stats.tools += result.tool_calls
            if cloud:
                stats.requests += result.steps
                if stats.measured == measured and result.steps:
                    stats.context = None
            if writing:
                print()
            if result.answer is None:
                print(errors[result.status])
            elif not writing:
                if tty and cloud:
                    print("  … отвечает")
                print(safe(result.answer))
            show_warning()
            if session.memory and session.memory.pending:
                if result.status == "ok":
                    print(safe(session.memory.suggestion()))
                else:
                    session.memory.pending = None
            if demo and not tty and result.status != "ok":
                LOG.error("market_walkthrough_failed")
                return 1
            if demo and step < len(steps) and tty:
                print(f"\n  Enter → {steps[step][0]}   ·   /exit")
            if demo and step == len(steps):
                LOG.info("market_walkthrough_finished")
                if tty:
                    heading("\nПоказ завершён. Локальный чат открыт.")
                    print("  Попробуйте «сводка», «прогноз WB» или «помощь». Выход — /exit.")
                demo = False
                if not tty:
                    break
            if not tty and not demo:
                print(stats.line(), flush=True)
    LOG.info("chat_finished")
    return 0
