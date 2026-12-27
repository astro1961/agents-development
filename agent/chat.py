"""Interactive terminal session backed by agent.toml and models.toml."""

import json
import os
import shutil
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path

from prompt_toolkit import PromptSession, print_formatted_text
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.filters import is_done
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPressEvent
from prompt_toolkit.layout import ConditionalContainer, FormattedTextControl, HSplit, Window
from prompt_toolkit.shortcuts import clear
from prompt_toolkit.styles import Style

from .config import (
    DEFAULT_PROFILE,
    Profile,
    apply_model,
    demo_profile,
    load_models,
    load_profile,
)
from .core import Result, run_task
from .credentials import NVIDIA, credential, file_value
from .demo import DemoProvider
from .harness import Session
from .hooks import Deny, Hook, TaskContext
from .llm import NVIDIAProvider, OpenAICompatibleProvider, compatible_provider
from .markdown import render_markdown
from .memory import MemoryErrorLocal
from .observability import LOG, LOG_PATH
from .observability import safe as safe
from .providers import Observation, Provider, Request
from .recovery import Recovery
from .runtime import open_session
from .tools import ToolCall
from .web import _tavily_binary

COMMANDS = {
    "/new": "новая сессия",
    "/clear": "очистить экран",
    "/stats": "статистика",
    "/tools": "инструменты",
    "/hooks": "активные хуки профиля",
    "/profile": "текущий профиль и наборы инструментов",
    "/context": "история, объём памяти и инструменты",
    "/model": "показать или переключить модель (/model имя)",
    "/help": "справка",
    "/exit": "выход",
}
SESSION_COMMANDS = {
    "/sessions": "последние диалоги профиля",
    "/recall": "локальный поиск по архиву диалогов",
    "/resume": "продолжить последний диалог или /resume ID",
    "/private": "новый диалог без записи истории на диск",
}
STYLE = Style.from_dict(
    {
        "bottom-toolbar": "bg:#203039 #b1d6d4",
        "prompt": "bold #58cfc0",
        "rule": "#3b5563",
    }
)


def _cloud_presets() -> tuple[str, ...]:
    return tuple(k for k, preset in load_models().items() if preset.provider != "demo")


def _model_badge(profile: Profile) -> str:
    if profile.model_key:
        return profile.model_key
    if profile.provider in ("demo", "nvidia"):
        return profile.provider
    name = profile.model.name
    return name if len(name) <= 24 else name[:23] + "…"


def _close_provider(provider: object) -> None:
    if isinstance(provider, OpenAICompatibleProvider):
        provider.close()


def api_key() -> str:
    key = credential(NVIDIA, "NVIDIA_API_KEY")
    if key or os.environ.get("AGENT_ENV_DIR"):
        return key
    return file_value(Path.home() / ".hermes" / ".env", "NVIDIA_API_KEY")


def _build_provider(
    profile: Profile,
    emit: Callable[[str], None] | None,
    emit_reasoning: Callable[[str], None] | None,
) -> Provider | None:
    if profile.provider == "demo":
        return DemoProvider()
    if profile.provider == "nvidia":
        key = api_key()
        return NVIDIAProvider(key, emit=emit, emit_reasoning=emit_reasoning) if key else None
    return compatible_provider(profile.model, emit=emit, emit_reasoning=emit_reasoning)


def _preset_ready(name: str) -> bool:
    preset = load_models().get(name)
    if preset is None:
        return False
    probe_profile = Profile(
        "ok", frozenset(), demo_profile().limits, preset.provider, model=preset.model
    )
    prov = _build_provider(probe_profile, None, None)
    if prov is None:
        return False
    _close_provider(prov)
    return True


def _web_status() -> str:
    try:
        _tavily_binary()
    except OSError:
        return "Веб: tavily-search не найден (проверьте PATH или AGENT_TAVILY_BIN)"
    return "Веб: tavily-search готов"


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

    def line(self, model_label: str = "") -> str:
        m, s = divmod(int(time.monotonic() - self.start), 60)
        ctx = self.context if self.context is not None else "—"
        total = str(self.incoming + self.outgoing) if self.measured else "—"
        partial = "*" if self.measured < self.requests else ""
        prefix = f" {model_label} · " if model_label else " "
        base = f"{prefix}{m:02}:{s:02}   ctx {ctx}   Σ {total}{partial}   {self.last / 1000:.2f}s"
        detail = f"   ↑{self.incoming} ↓{self.outgoing}" if self.measured else ""
        return base + detail if len(base + detail) < shutil.get_terminal_size().columns else base


class _ChatView:
    """Handles terminal output, live reasoning, tool badges, Markdown, and confirmations."""

    def __init__(self, session: Session, *, tty: bool, cloud: bool) -> None:
        self.session = session
        self.tty = tty
        self.cloud = cloud
        self.writing = False
        self.waiting = False
        self.thinking = False
        self.had_intermediate = False
        self.confirm_prompt: PromptSession[str] | None = PromptSession(style=STYLE) if tty else None

    def reset_turn(self) -> None:
        self.writing = False
        self.thinking = False
        self.had_intermediate = False

    def clear_wait(self) -> None:
        if self.waiting:
            print("\r\033[2K", end="", flush=True)
            self.waiting = False

    def end_thinking(self) -> None:
        if self.thinking:
            print(flush=True)
            self.thinking = False

    def heading(self, title: str) -> None:
        if self.tty:
            print_formatted_text(FormattedText([("bold #58cfc0", title)]))
        else:
            print(title)

    def emit_reasoning(self, text: str) -> None:
        cleaned = safe(text)
        if not cleaned:
            return
        self.clear_wait()
        if self.writing:
            print()
            self.writing = False
        if not self.thinking:
            prefix = "  · мысли: "
            print(f"\033[2;3m{prefix}\033[0m" if self.tty else prefix, end="", flush=True)
            self.thinking = True
            self.had_intermediate = True
        formatted = cleaned.replace("\n", "\n    ")
        print(f"\033[2;3m{formatted}\033[0m" if self.tty else formatted, end="", flush=True)

    def emit(self, text: str) -> None:
        cleaned = safe(text)
        if not cleaned:
            return
        self.clear_wait()
        self.end_thinking()
        if not self.writing and self.had_intermediate:
            print(flush=True)
            self.had_intermediate = False
        print(cleaned, end="", flush=True)
        self.writing = True

    def show_tool(self, call: ToolCall, millis: float) -> None:
        self.clear_wait()
        self.end_thinking()
        if self.writing:
            print()
            self.writing = False
        self.had_intermediate = True
        name = call.name
        detail = ""
        if name == "skill_load":
            name += " " + safe(str(call.arguments["name"]))
        elif name in {"web_search", "web_extract"} and self.session.web:
            detail = f" · источников: {len(self.session.web.sources)}"
        elif name.startswith(("file_", "table_")) and "path" in call.arguments:
            detail = " " + safe(str(call.arguments["path"]))[:60]
        elif name in {"task_update", "task_delete"} and "task_id" in call.arguments:
            detail = " " + safe(str(call.arguments["task_id"]))
        line_text = f"  ✓ {name}{detail}  {millis:.1f} ms"
        print(f"\033[2m{line_text}\033[0m" if self.tty else line_text, flush=True)

    def approve(self, call: ToolCall) -> bool | Deny:
        self.clear_wait()
        self.end_thinking()
        if self.writing:
            print()
            self.writing = False
        arguments = json.dumps(dict(call.arguments), ensure_ascii=False)
        if len(arguments) > 400:
            arguments = arguments[:400] + "…"
        print(safe(f"  Подтверждение · {call.name} {arguments}"))
        try:
            if self.confirm_prompt is not None:
                answer = self.confirm_prompt.prompt("  Разрешить этот вызов? [да/Нет] ")
            else:
                answer = input("  Разрешить этот вызов? [да/Нет] ")
        except EOFError:
            return False
        except UnicodeError:
            return Deny("Некорректный ввод при подтверждении. Повторите запрос.", terminal=False)
        except KeyboardInterrupt:
            print()
            raise
        if answer.strip().casefold() in {"да", "д", "yes", "y"}:
            return True
        return Deny("Пользователь отклонил действие. Продолжи без него.", terminal=False)

    def render_answer(self, answer: str) -> None:
        if self.had_intermediate:
            print(flush=True)
        if self.tty:
            width = shutil.get_terminal_size().columns
            print_formatted_text(render_markdown(answer, width=width))
        else:
            print(safe(answer))

    def display_hook(self, get_stats: Callable[[], Stats]) -> Hook:
        view = self

        class Display(Hook):
            def before_model(self, ctx: TaskContext, request: Request) -> Request:
                view.end_thinking()
                if view.writing:
                    print()
                    view.writing = False
                if view.tty and view.cloud:
                    view.waiting = True
                    print("\r\033[2K  … думает", end="", flush=True)
                return request

            def on_task_end(self, ctx: TaskContext, result: Result) -> None:
                cur = get_stats()
                for response in (*ctx.child_responses, *ctx.responses):
                    cur.record(response.usage)
                cur.reasoning_chars += result.reasoning_chars

            def after_tool(self, ctx: TaskContext, observation: Observation) -> str:
                if not ctx.cached:
                    view.show_tool(observation.call, ctx.tool_ms)
                return observation.result

        return Display()


def _make_prompt(
    commands: dict[str, str],
    *,
    cloud: bool,
    presets: tuple[str, ...],
    status_line: Callable[[], str],
) -> PromptSession[str]:
    input_history = InMemoryHistory()
    kb = KeyBindings()

    @kb.add("escape", "enter")
    def _newline(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    completions = list(commands)
    if cloud:
        completions.extend(f"/model {name}" for name in presets)
    if "/task" in commands:
        completions.extend(("/task add ", "/task done ", "/task reopen ", "/task del "))
    if "/tasks" in commands:
        completions.extend(("/tasks all", "/tasks done"))

    ui: PromptSession[str] = PromptSession(
        [("class:prompt", " › ")],
        style=STYLE,
        history=input_history,
        key_bindings=kb,
        completer=WordCompleter(completions, sentence=True),
        complete_while_typing=False,
        refresh_interval=1,
    )

    def rule() -> str:
        return "─" * max(20, shutil.get_terminal_size().columns)

    top = Window(FormattedTextControl(rule), height=1, style="class:rule")
    bottom = Window(FormattedTextControl(rule), height=1, style="class:rule")
    bar = Window(FormattedTextControl(status_line), height=1, style="class:bottom-toolbar")
    ui.layout.container = HSplit(
        [
            ConditionalContainer(top, ~is_done),
            ui.layout.container,
            ConditionalContainer(bottom, ~is_done),
            ConditionalContainer(bar, ~is_done),
        ]
    )
    return ui


class _ChatApp:
    def __init__(
        self,
        session: Session,
        errors: dict[str, str],
        *,
        demo: bool,
        recovery: Recovery | None,
    ) -> None:
        self.session = session
        self.errors = errors
        self.demo = demo
        self.recovery = recovery
        self.tty = sys.stdin.isatty() and sys.stdout.isatty()
        self.cloud = session.profile.provider != "demo"
        self.presets = _cloud_presets() if self.cloud else ()
        self.stats = Stats()
        self.view = _ChatView(session, tty=self.tty, cloud=self.cloud)
        self.commands = self._collect_commands()
        self.transforms = any(
            type(h).after_model is not Hook.after_model for h in session.hooks.entries
        )
        self.stream: Callable[[str], None] | None = None if self.transforms else self.view.emit
        self.provider: Provider = DemoProvider()
        walkthrough = next((c for c in session.capabilities.values() if c.walkthrough), None)
        self.walkthrough = walkthrough
        self.steps = walkthrough.walkthrough if demo and walkthrough else ()
        self.step = 0

    def _collect_commands(self) -> dict[str, str]:
        cmds = COMMANDS.copy()
        for cap in self.session.capabilities.values():
            cmds.update(cap.commands)
        if self.recovery:
            cmds.update(
                {
                    "/pending": "прерванные задачи",
                    "/continue": "продолжить задачу по ID",
                    "/discard": "удалить снимок по ID",
                }
            )
            print("Восстановление включено · /pending   /continue ID   /discard ID")
        if self.session.archive:
            cmds.update(SESSION_COMMANDS)
        if self.session.profile.limits.history_chars:
            cmds["/compact"] = "сжать историю, оставив последнюю пару реплик"
        return cmds

    @property
    def model_name(self) -> str:
        return self.session.profile.model.name if self.cloud else "DemoProvider"

    @property
    def model_badge(self) -> str:
        return _model_badge(self.session.profile)

    def _show_warning(self) -> None:
        if self.session.archive and self.session.archive.warning:
            print(self.session.archive.warning)
            self.session.archive.warning = ""

    def _print_banner(self) -> None:
        profile = self.session.profile
        if self.demo:
            LOG.info("walkthrough_started")
            self.view.heading(self.walkthrough.title if self.walkthrough else "Демо")
            print("  Локальный показ без сети и LLM")
        else:
            print(f"◆ Agent  ·  {self.model_badge} ({self.model_name})  ·  /help")
            for cap in self.session.capabilities.values():
                for hint in cap.hints:
                    print("  " + safe(hint))
            if self.session.web:
                print("  " + _web_status())
            if self.cloud:
                names = "|".join(self.presets)
                print(f"  Модели · /model {names}   ·   Alt+Enter — перенос строки")
        if self.session.archive:
            print("  Диалоги сохраняются локально в Markdown · /sessions   /resume   /private")
        if profile.limits.history_chars:
            print("  Контекст · /context   /compact")
        if self.cloud:
            target = profile.model.base_url or "NVIDIA"
            print(f"  Сообщения и результаты инструментов отправляются {target}.")

    def _handle_model(self, arg: str) -> None:
        if not arg:
            print(f"{self.model_badge} · {self.model_name}")
            if self.cloud:
                presets = load_models()
                for name in self.presets:
                    mark = "*" if name == self.model_badge else " "
                    ready = "✓" if _preset_ready(name) else "✗"
                    print(f"  {mark} {name:<10} {ready}  {presets[name].model.name}")
            return
        if not self.cloud:
            print("Переключение модели доступно только в облачных профилях.")
            return
        target = arg.casefold()
        if target not in self.presets:
            print("Доступные модели: " + ", ".join(self.presets))
            return
        updated = apply_model(self.session.profile, target)
        candidate = _build_provider(updated, self.stream, self.view.emit_reasoning)
        if candidate is None:
            LOG.warning("missing_key")
            print(self.errors.get("missing_key", "Проверьте ключ модели и AGENT_ENV_DIR."))
            return
        _close_provider(self.provider)
        self.provider = candidate
        self.session.set_model(updated.provider, updated.model, updated.model_key)
        if self.recovery:
            self.recovery.profile = self.session.profile
        LOG.info(
            "model_switched",
            extra={"profile": self.session.profile.profile_id, "model": self.model_badge},
        )
        print(f"Модель переключена: {self.model_badge} · {self.model_name}")

    def _handle_stats(self) -> None:
        profile = self.session.profile
        print(self.stats.line(self.model_badge))
        print(
            f"  Запросов: {self.stats.requests}  ·  инструментов: {self.stats.tools}"
            f"  ·  пары: {self.session.history_size}/{profile.limits.history_turns}"
        )
        print(f"  Журнал: {LOG_PATH}")
        if self.cloud:
            print(
                f"  Вход: {self.stats.incoming}  ·  выход: {self.stats.outgoing}"
                f"  ·  с данными о расходе: {self.stats.measured}/{self.stats.requests}"
            )
            print("  ctx — вход последнего запроса. * — неполные данные.")
            if self.stats.reasoning_chars or self.stats.reasoning_tokens:
                chars = self.stats.reasoning_chars or "—"
                tokens = self.stats.reasoning_tokens or "—"
                print(f"  Рассуждения по данным API · символов: {chars} · токенов: {tokens}")

    def _handle_builtin(self, line: str, command: str, arg: str) -> str | None:
        cmd = line.casefold()
        if cmd == "/exit":
            return "exit"
        if cmd == "/new":
            if self.demo:
                self.step = 0
            try:
                self.session.reset()
            except (OSError, ValueError):
                print(self.errors.get("memory_error", "Ошибка памяти."))
                return "handled"
            self.stats = Stats()
            LOG.info("chat_reset")
            print("Новая сессия")
            return "handled"
        if cmd == "/clear":
            if self.tty:
                clear()
            return "handled"
        if command.casefold() == "/model":
            self._handle_model(arg)
            return "handled"
        if cmd == "/tools":
            for spec in self.session.tools:
                names = [k if p.required else k + "?" for k, p in spec.parameters.items()]
                print(safe(f"  {spec.name}({', '.join(names)})  ·  {spec.description}"))
            return "handled"
        if cmd == "/stats":
            self._handle_stats()
            return "handled"
        if not (self.recovery and command.casefold() == "/continue") and (
            denied := self.session.rejected_command(line)
        ):
            if line.startswith("/"):
                if command.casefold() != "/help":
                    print(denied)
                pad = max((len(name) for name in self.commands), default=8)
                for name, desc in self.commands.items():
                    print(f"  {name:<{pad}}  {desc}")
                print(
                    "  Alt+Enter — новая строка  ·  Ctrl+C — отмена"
                    "  ·  Ctrl+D — выход  ·  Tab — дополнение"
                )
            else:
                print(denied)
            return "handled"
        return None

    def _run_turn(self, line: str, command: str, arg: str, display: Hook) -> int | None:
        self.view.reset_turn()
        measured = self.stats.measured
        entries = self.session.hooks.entries
        if self.recovery and command.casefold() == "/continue":
            try:
                line = self.recovery.restore(arg)
            except MemoryErrorLocal as exc:
                print(str(exc))
                return None
        self.session.hooks.entries = (
            (*entries, display, self.recovery) if self.recovery else (*entries, display)
        )
        try:
            result = run_task(
                line,
                self.session,
                self.provider,
                approve=self.view.approve if self.tty else None,
            )
        finally:
            self.session.hooks.entries = entries
            if self.recovery and self.recovery.path:
                self.recovery._release(discard=False)
            self.view.clear_wait()
            self.view.end_thinking()

        self.stats.last = result.duration_ms
        self.stats.tools += result.tool_calls
        if self.cloud:
            self.stats.requests += result.steps
            if self.stats.measured == measured and result.steps:
                self.stats.context = None
        if self.view.writing:
            print()
        if result.answer is None:
            print(self.errors.get(result.status, self.errors.get("error", result.status)))
        elif not self.view.writing:
            self.view.render_answer(result.answer)
        self._show_warning()
        if result.status == "ok":
            for cap in self.session.capabilities.values():
                if notice := cap.notice():
                    print(safe(notice))
        if self.demo and not self.tty and result.status != "ok":
            LOG.error("walkthrough_failed")
            return 1
        if self.demo and self.step < len(self.steps) and self.tty:
            print(f"\n  Enter → {self.steps[self.step][0]}   ·   /exit")
        if self.demo and self.step == len(self.steps):
            LOG.info("walkthrough_finished")
            if self.tty:
                self.view.heading("\nПоказ завершён. Локальный чат открыт.")
                if self.walkthrough and self.walkthrough.hints:
                    print("  " + self.walkthrough.hints[0] + " Выход — /exit.")
            self.demo = False
            if not self.tty:
                return 0
        if not self.tty and not self.demo:
            print(self.stats.line(self.model_badge), flush=True)
        return None

    def run(self) -> int:
        if self.cloud:
            remote = _build_provider(self.session.profile, self.stream, self.view.emit_reasoning)
            if remote is None:
                LOG.warning("missing_key")
                print(self.errors["missing_key"], file=sys.stderr)
                return 1
            self.provider = remote

        prompt = (
            _make_prompt(
                self.commands,
                cloud=self.cloud,
                presets=self.presets,
                status_line=lambda: self.stats.line(self.model_badge),
            )
            if self.tty
            else None
        )
        display = self.view.display_hook(lambda: self.stats)
        LOG.info(
            "chat_started",
            extra={"profile": self.session.profile.profile_id, "model": self.model_badge},
        )
        self._print_banner()
        try:
            while True:
                try:
                    if self.demo and (not self.tty or self.step == 0):
                        line = ""
                    else:
                        line = (prompt.prompt() if prompt else input()).strip()
                except EOFError:
                    break
                except KeyboardInterrupt:
                    continue
                if not line and self.step < len(self.steps):
                    question, line = self.steps[self.step]
                    self.step += 1
                    self.view.heading(f"\n{self.step:02} / {len(self.steps):02}   {question}")
                    print(f"  › {line}")
                if not line:
                    continue
                parts = line.split(None, 1)
                command = parts[0] if parts else ""
                arg = parts[1].strip() if len(parts) > 1 else ""
                try:
                    if self.recovery and command.casefold() == "/pending":
                        print(self.recovery.listing())
                        continue
                    if self.recovery and command.casefold() == "/discard":
                        print(self.recovery.restore(arg, discard=True))
                        continue
                    local = self.session.local(line)
                except OSError:
                    print(self.errors["memory_error"])
                    continue
                except MemoryErrorLocal as exc:
                    print(str(exc))
                    continue
                if local is not None:
                    if command.casefold() in {"/resume", "/private"}:
                        self.stats = Stats()
                    print(safe(local))
                    self._show_warning()
                    continue
                action = self._handle_builtin(line, command, arg)
                if action == "exit":
                    break
                if action == "handled":
                    continue
                done = self._run_turn(line, command, arg, display)
                if done is not None:
                    return done
        finally:
            _close_provider(self.provider)
        LOG.info("chat_finished")
        return 0


def chat_main(argv: Sequence[str], errors: dict[str, str]) -> int:
    from .cli import Parser

    presets = _cloud_presets()
    parser = Parser(prog="python3 -m agent chat", allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    mode.add_argument("--demo", action="store_true", help="локальный показ без сети и LLM")
    parser.add_argument(
        "--model",
        choices=presets,
        default=None,
        help="модель из models.toml (" + ", ".join(presets) + ")",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="рабочая папка для инструментов files и tables",
    )
    parser.add_argument("--recover", action="store_true", help="сохранять прерванные запросы")
    try:
        args = parser.parse_args(argv)
    except ValueError:
        print(errors.get("usage_error", "Проверьте аргументы запуска."), file=sys.stderr)
        return 1
    if args.demo and args.model:
        print(errors.get("usage_error", "Проверьте аргументы запуска."), file=sys.stderr)
        return 1
    with ExitStack() as stack:
        try:
            loaded = demo_profile() if args.demo else load_profile(args.profile)
            if args.workspace is not None:
                loaded = replace(loaded, workspace=args.workspace)
            if args.model:
                if loaded.provider == "demo":
                    raise ValueError("demo_model")
                loaded = apply_model(loaded, args.model)
            session = stack.enter_context(open_session(loaded, chat=True))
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
    return _ChatApp(session, errors, demo=demo, recovery=recovery).run()
