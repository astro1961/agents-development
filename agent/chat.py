"""Interactive terminal session with optional profile-scoped archives."""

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

from .config import DEFAULT_PROFILE, Profile, load_profile
from .core import Result, run_task
from .credentials import NVIDIA, credential, file_value
from .demo import DemoProvider
from .harness import Session
from .hooks import Deny, Hook, TaskContext
from .markdown import render_markdown
from .memory import MemoryErrorLocal
from .nvidia import NVIDIAProvider, OpenAICompatibleProvider, compatible_provider
from .observability import LOG, LOG_PATH
from .observability import safe as safe
from .providers import Observation, Provider, Request
from .recovery import Recovery
from .runtime import open_session
from .tools import ToolCall
from .web import _tavily_binary

MODEL_PRESETS = ("nvidia", "alibaba", "cloudflare")
COMMANDS = {
    "/new": "новая сессия",
    "/clear": "очистить экран",
    "/stats": "статистика",
    "/tools": "инструменты",
    "/hooks": "активные хуки профиля",
    "/profile": "текущий профиль и наборы инструментов",
    "/context": "история, объём памяти и инструменты",
    "/model": "модель или /model nvidia|alibaba|cloudflare",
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


def _load_preset(name: str) -> Profile:
    if name not in MODEL_PRESETS:
        raise ValueError("Unknown model preset")
    return load_profile(Path(__file__).with_name(f"{name}.toml"))


def _apply_preset(base: Profile, name: str) -> Profile:
    preset = _load_preset(name)
    model = replace(
        preset.model,
        max_tokens=max(base.model.max_tokens, preset.model.max_tokens),
        final_thinking=(
            preset.model.final_thinking
            if preset.model.final_thinking is not None
            else base.model.final_thinking
        ),
    )
    return replace(base, provider=preset.provider, model=model)


def _model_badge(profile: Profile) -> str:
    if profile.provider == "demo":
        return "demo"
    if profile.provider == "nvidia":
        return "nvidia"
    url = profile.model.base_url or ""
    if "dashscope" in url:
        return "alibaba"
    if "cloudflare" in url:
        return "cloudflare"
    name = profile.model.name
    return name if len(name) <= 24 else name[:23] + "…"


def _close_provider(provider: object) -> None:
    if isinstance(provider, OpenAICompatibleProvider):
        provider.close()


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
    preset = _load_preset(name)
    prov = _build_provider(preset, None, None)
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

    def line(self, model_label: str = "") -> str:
        m, s = divmod(int(time.monotonic() - self.start), 60)
        ctx = self.context if self.context is not None else "—"
        total = str(self.incoming + self.outgoing) if self.measured else "—"
        partial = "*" if self.measured < self.requests else ""
        prefix = f" {model_label} · " if model_label else " "
        base = f"{prefix}{m:02}:{s:02}   ctx {ctx}   Σ {total}{partial}   {self.last / 1000:.2f}s"
        detail = f"   ↑{self.incoming} ↓{self.outgoing}" if self.measured else ""
        return base + detail if len(base + detail) < shutil.get_terminal_size().columns else base


def chat_main(argv: Sequence[str], errors: dict[str, str]) -> int:
    from .cli import Parser

    parser = Parser(prog="python3 -m agent chat", allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", type=Path, default=Path(__file__).with_name("workspace.toml"))
    mode.add_argument("--demo", action="store_true", help="локальный показ")
    parser.add_argument(
        "--model",
        choices=MODEL_PRESETS,
        default=None,
        help="пресет облачной модели (nvidia, alibaba, cloudflare)",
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
    if args.demo:
        args.profile = DEFAULT_PROFILE
    with ExitStack() as stack:
        try:
            loaded = load_profile(args.profile)
            if args.workspace is not None:
                loaded = replace(loaded, workspace=args.workspace)
            if args.model:
                if loaded.provider == "demo":
                    raise ValueError("demo_model")
                loaded = _apply_preset(loaded, args.model)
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
    profile = session.profile
    cloud = profile.provider != "demo"
    model = profile.model.name if cloud else "DemoProvider"
    model_badge = _model_badge(profile)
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
    thinking = False
    had_intermediate = False
    tty = sys.stdin.isatty() and sys.stdout.isatty()

    def clear_wait() -> None:
        nonlocal waiting
        if waiting:
            print("\r\033[2K", end="", flush=True)
            waiting = False

    def end_thinking() -> None:
        nonlocal thinking
        if thinking:
            print(flush=True)
            thinking = False

    def show_warning() -> None:
        if session.archive and session.archive.warning:
            print(session.archive.warning)
            session.archive.warning = ""

    def emit_reasoning(text: str) -> None:
        nonlocal thinking, writing, had_intermediate
        cleaned = safe(text)
        if not cleaned:
            return
        clear_wait()
        if writing:
            print()
            writing = False
        if not thinking:
            prefix = "  · мысли: "
            if tty:
                print(f"\033[2;3m{prefix}\033[0m", end="", flush=True)
            else:
                print(prefix, end="", flush=True)
            thinking = True
            had_intermediate = True
        formatted = cleaned.replace("\n", "\n    ")
        if tty:
            print(f"\033[2;3m{formatted}\033[0m", end="", flush=True)
        else:
            print(formatted, end="", flush=True)

    def emit(text: str) -> None:
        nonlocal writing, had_intermediate
        cleaned = safe(text)
        if not cleaned:
            return
        clear_wait()
        end_thinking()
        if not writing and had_intermediate:
            print(flush=True)
            had_intermediate = False
        print(cleaned, end="", flush=True)
        writing = True

    class Display(Hook):
        def before_model(self, ctx: TaskContext, request: Request) -> Request:
            nonlocal waiting, writing
            end_thinking()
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
        nonlocal writing, had_intermediate
        clear_wait()
        end_thinking()
        if writing:
            print()
            writing = False
        had_intermediate = True
        name = call.name
        detail = ""
        if name == "skill_load":
            name += " " + safe(str(call.arguments["name"]))
        elif name in {"web_search", "web_extract"} and session.web:
            detail = f" · источников: {len(session.web.sources)}"
        elif name.startswith(("file_", "table_")) and "path" in call.arguments:
            detail = " " + safe(str(call.arguments["path"]))[:60]
        elif name in {"task_update", "task_delete"} and "task_id" in call.arguments:
            detail = " " + safe(str(call.arguments["task_id"]))
        line_text = f"  ✓ {name}{detail}  {millis:.1f} ms"
        if tty:
            print(f"\033[2m{line_text}\033[0m", flush=True)
        else:
            print(line_text, flush=True)

    confirm_prompt: PromptSession[str] | None = PromptSession(style=STYLE) if tty else None

    def approve(call: ToolCall) -> bool | Deny:
        nonlocal writing
        clear_wait()
        end_thinking()
        if writing:
            print()
            writing = False
        arguments = json.dumps(dict(call.arguments), ensure_ascii=False)
        if len(arguments) > 400:
            arguments = arguments[:400] + "…"
        print(safe(f"  Подтверждение · {call.name} {arguments}"))
        try:
            if confirm_prompt is not None:
                answer = confirm_prompt.prompt("  Разрешить этот вызов? [да/Нет] ")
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

    transforms = any(type(h).after_model is not Hook.after_model for h in session.hooks.entries)
    stream = None if transforms else emit
    provider: Provider = DemoProvider()
    if cloud:
        remote = _build_provider(profile, stream, emit_reasoning)
        if remote is None:
            LOG.warning("missing_key")
            print(errors["missing_key"], file=sys.stderr)
            return 1
        provider = remote

    input_history = InMemoryHistory()
    kb = KeyBindings()

    @kb.add("escape", "enter")
    def _newline(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    def editor() -> PromptSession[str] | None:
        if not tty:
            return None
        completions = list(commands)
        if cloud:
            completions.extend(f"/model {name}" for name in MODEL_PRESETS)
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
        # The built-in toolbar is hidden on terminals without cursor position reports.
        bar = Window(
            FormattedTextControl(lambda: stats.line(model_badge)),
            height=1,
            style="class:bottom-toolbar",
        )
        ui.layout.container = HSplit(
            [
                ConditionalContainer(top, ~is_done),
                ui.layout.container,
                ConditionalContainer(bottom, ~is_done),
                ConditionalContainer(bar, ~is_done),
            ]
        )
        return ui

    prompt = editor()
    LOG.info("chat_started", extra={"profile": profile.profile_id, "model": model_badge})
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
        print(f"◆ Agent  ·  {model_badge} ({model})  ·  /help")
        for capability in session.capabilities.values():
            for hint in capability.hints:
                print("  " + safe(hint))
        if session.web:
            print("  " + _web_status())
        if cloud:
            print("  Модели · /model nvidia|alibaba|cloudflare   ·   Alt+Enter — перенос строки")
    if session.archive:
        print("  Диалоги сохраняются локально в Markdown · /sessions   /resume   /private")
    if profile.limits.history_chars:
        print("  Контекст · /context   /compact")
    if cloud:
        target = profile.model.base_url or "NVIDIA"
        print(f"  Сообщения и результаты инструментов отправляются {target}.")
    try:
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
                LOG.info("chat_reset")
                print("Новая сессия")
            elif cmd_lower == "/clear":
                if tty:
                    clear()
            elif command.casefold() == "/model":
                if not arg:
                    print(f"{model_badge} · {model}")
                    if cloud:
                        for name in MODEL_PRESETS:
                            preset = _load_preset(name)
                            mark = "*" if name == model_badge else " "
                            ready = "✓" if _preset_ready(name) else "✗"
                            print(f"  {mark} {name:<10} {ready}  {preset.model.name}")
                elif not cloud:
                    print("Переключение модели доступно только в облачных профилях.")
                elif (target_preset := arg.casefold()) not in MODEL_PRESETS:
                    print("Доступные пресеты: " + ", ".join(MODEL_PRESETS))
                else:
                    updated = _apply_preset(session.profile, target_preset)
                    candidate = _build_provider(updated, stream, emit_reasoning)
                    if candidate is None:
                        LOG.warning("missing_key")
                        print(errors.get("missing_key", "Проверьте ключ модели и AGENT_ENV_DIR."))
                    else:
                        _close_provider(provider)
                        provider = candidate
                        session.set_model(updated.provider, updated.model)
                        if recovery:
                            recovery.profile = session.profile
                        profile = session.profile
                        model = profile.model.name
                        model_badge = _model_badge(profile)
                        LOG.info(
                            "model_switched",
                            extra={"profile": profile.profile_id, "model": model_badge},
                        )
                        print(f"Модель переключена: {model_badge} · {model}")
            elif cmd_lower == "/tools":
                for spec in session.tools:
                    names = [k if p.required else k + "?" for k, p in spec.parameters.items()]
                    print(safe(f"  {spec.name}({', '.join(names)})  ·  {spec.description}"))
            elif cmd_lower == "/stats":
                print(stats.line(model_badge))
                print(
                    f"  Запросов: {stats.requests}  ·  инструментов: {stats.tools}"
                    f"  ·  пары: {session.history_size}/{profile.limits.history_turns}"
                )
                print(f"  Журнал: {LOG_PATH}")
                if cloud:
                    print(
                        f"  Вход: {stats.incoming}  ·  выход: {stats.outgoing}"
                        f"  ·  с данными о расходе: {stats.measured}/{stats.requests}"
                    )
                    print("  ctx — вход последнего запроса. * — неполные данные.")
                    if stats.reasoning_chars or stats.reasoning_tokens:
                        chars = stats.reasoning_chars or "—"
                        tokens = stats.reasoning_tokens or "—"
                        print(
                            f"  Рассуждения по данным API · символов: {chars} · токенов: {tokens}"
                        )
            elif not (recovery and command.casefold() == "/continue") and (
                denied := session.rejected_command(line)
            ):
                if line.startswith("/"):
                    if command.casefold() != "/help":
                        print(denied)
                    pad = max((len(name) for name in commands), default=8)
                    for name, desc in commands.items():
                        print(f"  {name:<{pad}}  {desc}")
                    print(
                        "  Alt+Enter — новая строка  ·  Ctrl+C — отмена"
                        "  ·  Ctrl+D — выход  ·  Tab — дополнение"
                    )
                else:
                    print(denied)
            else:
                writing = False
                thinking = False
                had_intermediate = False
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
                    end_thinking()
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
                    if had_intermediate:
                        print(flush=True)
                    if tty:
                        width = shutil.get_terminal_size().columns
                        print_formatted_text(render_markdown(result.answer, width=width))
                    else:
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
                    print(stats.line(model_badge), flush=True)
    finally:
        _close_provider(provider)
    LOG.info("chat_finished")
    return 0
