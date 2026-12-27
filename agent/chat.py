"""Interactive terminal session with optional profile-scoped archives."""

import json
import os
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

from .config import DEFAULT_PROFILE, load_profile
from .core import Result, run_task
from .credentials import NVIDIA, credential, file_value
from .demo import DemoProvider
from .harness import Session
from .hooks import Deny, Hook, TaskContext
from .memory import MemoryErrorLocal
from .nvidia import NVIDIAProvider, compatible_provider
from .observability import LOG
from .observability import safe as safe
from .providers import Observation, Provider, Request
from .recovery import Recovery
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
SESSION_COMMANDS = {
    "/sessions": "последние диалоги профиля",
    "/recall": "локальный поиск по архиву диалогов",
    "/resume": "продолжить последний диалог или /resume ID",
    "/private": "новый диалог без записи истории на диск",
}
STYLE = Style.from_dict({"bottom-toolbar": "bg:#203039 #b1d6d4", "prompt": "bold #58cfc0"})


def api_key() -> str:
    key = credential(NVIDIA, "NVIDIA_API_KEY")
    if key or os.environ.get("AGENT_ENV_DIR"):
        return key
    return file_value(Path.home() / ".hermes" / ".env", "NVIDIA_API_KEY")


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


def chat_main(argv: Sequence[str], errors: dict[str, str]) -> int:
    from .cli import Parser

    parser = Parser(prog="python3 -m agent chat", allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", type=Path, default=Path(__file__).with_name("nvidia.toml"))
    mode.add_argument("--demo", action="store_true", help="локальный показ")
    parser.add_argument("--recover", action="store_true", help="сохранять прерванные запросы")
    try:
        args = parser.parse_args(argv)
    except ValueError:
        print(errors.get("usage_error", "Проверьте аргументы запуска."), file=sys.stderr)
        return 1
    if args.demo:
        args.profile = DEFAULT_PROFILE
    with ExitStack() as stack:
        try:
            session = stack.enter_context(open_session(load_profile(args.profile), chat=True))
            if args.recover and not session.archive:
                print("Для --recover нужен профиль с sessions = true.", file=sys.stderr)
                return 1
            recovery = (
                Recovery(session.archive, session.profile)
                if args.recover and session.archive
                else None
            )
        except MemoryErrorLocal:
            LOG.error("memory_open_failed")
            print(errors["memory_error"], file=sys.stderr)
            return 1
        except (OSError, ValueError):
            LOG.error("profile_failed")
            print(errors["config_error"], file=sys.stderr)
            return 1
        return chat_loop(session, errors, demo=args.demo, recovery=recovery)


def chat_loop(
    session: Session,
    errors: dict[str, str],
    *,
    demo: bool = False,
    recovery: Recovery | None = None,
) -> int:
    profile = session.profile
    cloud = profile.provider != "demo"
    model = profile.model.name if cloud else "DemoProvider"
    commands = COMMANDS.copy()
    for capability in session.capabilities.values():
        commands.update(capability.commands)
    if recovery:
        commands.update(
            {
                "/pending": "прерванные задачи",
                "/continue": "продолжить задачу по ID",
                "/discard": "удалить снимок по ID",
            }
        )
        print("Восстановление включено · /pending   /continue ID   /discard ID")
    if session.archive:
        commands.update(SESSION_COMMANDS)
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
            nonlocal waiting, writing
            if writing:
                print()
                writing = False
            if tty and cloud:
                waiting = True
                print("\r\033[2K  … думает", end="", flush=True)
            return request

        def on_task_end(self, ctx: TaskContext, result: Result) -> None:
            for response in (*ctx.child_responses, *ctx.responses):
                stats.record(response.usage)
            stats.reasoning_chars += result.reasoning_chars

        def after_tool(self, ctx: TaskContext, observation: Observation) -> str:
            if not ctx.cached:
                show_tool(observation.call, ctx.tool_ms)
            return observation.result

    display = Display()

    def show_tool(call: ToolCall, millis: float) -> None:
        nonlocal writing
        clear_wait()
        if writing:
            print()
            writing = False
        name = call.name
        if name == "skill_load":
            name += " " + safe(str(call.arguments["name"]))
        print(f"  ✓ {name}  {millis:.1f} ms", flush=True)

    def approve(call: ToolCall) -> bool | Deny:
        nonlocal writing
        clear_wait()
        if writing:
            print()
            writing = False
        arguments = json.dumps(dict(call.arguments), ensure_ascii=False)
        if len(arguments) > 400:
            arguments = arguments[:400] + "…"
        print(safe(f"  Подтверждение · {call.name} {arguments}"))
        try:
            answer = input("  Разрешить этот вызов? [да/Нет] ")
        except EOFError:
            return False
        except KeyboardInterrupt:
            print()
            raise
        if answer.strip().casefold() in {"да", "yes"}:
            return True
        return Deny("Пользователь отклонил действие. Продолжи без него.", terminal=False)

    provider: Provider = DemoProvider()
    if cloud:
        transforms = any(type(h).after_model is not Hook.after_model for h in session.hooks.entries)
        stream = None if transforms else emit
        remote: Provider | None
        if profile.provider == "nvidia":
            key = api_key()
            remote = NVIDIAProvider(key, emit=stream) if key else None
        else:
            remote = compatible_provider(profile.model, emit=stream)
        if remote is None:
            LOG.warning("missing_key")
            print(errors["missing_key"], file=sys.stderr)
            return 1
        provider = remote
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
    walkthrough = next((c for c in session.capabilities.values() if c.walkthrough), None)
    steps = walkthrough.walkthrough if demo and walkthrough else ()
    step = 0

    def heading(title: str) -> None:
        if tty:
            print_formatted_text(FormattedText([("bold #58cfc0", title)]))
        else:
            print(title)

    if demo:
        LOG.info("walkthrough_started")
        heading(walkthrough.title if walkthrough else "Демо")
        print("  Локальный показ без сети и LLM")
    else:
        print(f"◆ Agent  ·  {model}  ·  /help")
        for capability in session.capabilities.values():
            for hint in capability.hints:
                print("  " + safe(hint))
    if session.archive:
        print("  Диалоги сохраняются локально в Markdown · /sessions   /resume   /private")
    if profile.limits.history_chars:
        print("  Контекст · /context   /compact")
    if cloud:
        target = profile.model.base_url or "NVIDIA"
        print(f"  Сообщения и результаты инструментов отправляются {target}.")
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
            parts = line.split(None, 1)
            command = parts[0] if parts else ""
            arg = parts[1].strip() if len(parts) > 1 else ""
            if recovery and command.casefold() == "/pending":
                print(recovery.listing())
                continue
            if recovery and command.casefold() == "/discard":
                print(recovery.restore(arg, discard=True))
                continue
            local = session.local(line)
        except OSError:
            print(errors["memory_error"])
            continue
        except MemoryErrorLocal as exc:
            print(str(exc))
            continue
        if local is not None:
            if command.casefold() in {"/resume", "/private"}:
                stats = Stats()
                prompt = editor()
            print(safe(local))
            show_warning()
            continue
        cmd_lower = line.casefold()
        if cmd_lower == "/exit":
            break
        if cmd_lower == "/new":
            if demo:
                step = 0
            try:
                session.reset()
            except (OSError, ValueError):
                print(errors.get("memory_error", "Ошибка памяти."))
                continue
            stats = Stats()
            prompt = editor()
            LOG.info("chat_reset")
            print("Новая сессия")
        elif cmd_lower == "/clear":
            if tty:
                clear()
        elif cmd_lower == "/model":
            print(model)
        elif cmd_lower == "/tools":
            for spec in session.tools:
                names = [k if p.required else k + "?" for k, p in spec.parameters.items()]
                print(safe(f"  {spec.name}({', '.join(names)})  ·  {spec.description}"))
        elif cmd_lower == "/stats":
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
        elif not (recovery and command.casefold() == "/continue") and (
            denied := session.rejected_command(line)
        ):
            if line.startswith("/"):
                if command.casefold() != "/help":
                    print(denied)
                for name, desc in commands.items():
                    print(f"  {name:8}  {desc}")
                print("  Ctrl+C — отмена  ·  Ctrl+D — выход  ·  Tab — дополнение")
            else:
                print(denied)
        else:
            writing = False
            measured = stats.measured
            entries = session.hooks.entries
            if recovery and command.casefold() == "/continue":
                try:
                    line = recovery.restore(arg)
                except MemoryErrorLocal as exc:
                    print(str(exc))
                    continue
            session.hooks.entries = (
                (*entries, display, recovery) if recovery else (*entries, display)
            )
            try:
                result = run_task(line, session, provider, approve=approve if tty else None)
            finally:
                session.hooks.entries = entries
                if recovery and recovery.path:
                    recovery._release(discard=False)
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
                print(errors.get(result.status, errors.get("error", result.status)))
            elif not writing:
                if tty and cloud:
                    print("  … отвечает")
                print(safe(result.answer))
            show_warning()
            if result.status == "ok":
                for capability in session.capabilities.values():
                    if notice := capability.notice():
                        print(safe(notice))
            if demo and not tty and result.status != "ok":
                LOG.error("walkthrough_failed")
                return 1
            if demo and step < len(steps) and tty:
                print(f"\n  Enter → {steps[step][0]}   ·   /exit")
            if demo and step == len(steps):
                LOG.info("walkthrough_finished")
                if tty:
                    heading("\nПоказ завершён. Локальный чат открыт.")
                    if walkthrough and walkthrough.hints:
                        print("  " + walkthrough.hints[0] + " Выход — /exit.")
                demo = False
                if not tty:
                    break
            if not tty and not demo:
                print(stats.line(), flush=True)
    LOG.info("chat_finished")
    return 0
