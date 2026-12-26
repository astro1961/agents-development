"""Interactive, in-memory terminal session."""

import argparse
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

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.filters import is_done
from prompt_toolkit.layout import ConditionalContainer, FormattedTextControl, HSplit, Window
from prompt_toolkit.shortcuts import clear
from prompt_toolkit.styles import Style

from .config import load_profile
from .core import run_task
from .demo import DemoProvider
from .harness import Session
from .marketplace.tools import HINT, REPORTS
from .nvidia import MODEL, NVIDIAProvider
from .observability import LOG
from .providers import Provider
from .runtime import open_session
from .tools import ToolCall

COMMANDS = {
    "/new": "новая сессия",
    "/clear": "очистить экран",
    "/stats": "статистика",
    "/tools": "инструменты",
    "/model": "модель",
    "/help": "справка",
    "/exit": "выход",
}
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

    def record(self, counts: dict[str, int]) -> None:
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
    parser.add_argument("--profile", type=Path, default=Path(__file__).with_name("nvidia.toml"))
    args = parser.parse_args(argv)
    with ExitStack() as stack:
        try:
            session = stack.enter_context(open_session(load_profile(args.profile)))
        except (OSError, ValueError):
            LOG.error("profile_failed")
            print(errors["config_error"], file=sys.stderr)
            return 1
        return chat_loop(session, errors)


def chat_loop(session: Session, errors: dict[str, str]) -> int:
    profile = session.profile
    cloud = profile.provider == "nvidia"
    model = MODEL if cloud else "DemoProvider"
    stats = Stats()
    writing = False

    waiting = False

    def clear_wait() -> None:
        nonlocal waiting
        if waiting:
            print("\r\033[2K", end="", flush=True)
            waiting = False

    def emit(text: str) -> None:
        nonlocal writing
        clear_wait()
        print(safe(text), end="", flush=True)
        writing = True

    def show_tool(call: ToolCall, seconds: float) -> None:
        nonlocal writing
        clear_wait()
        if writing:
            print()
            writing = False
        print(f"  ✓ {call.name}  {seconds * 1000:.1f} ms", flush=True)

    provider: Provider = DemoProvider()
    if cloud:
        key = api_key()
        if not key:
            print(errors["missing_key"], file=sys.stderr)
            return 1
        provider = NVIDIAProvider(key, emit=emit, usage=lambda counts: stats.record(counts))
    tty = sys.stdin.isatty() and sys.stdout.isatty()

    def editor() -> PromptSession[str] | None:
        if not tty:
            return None
        ui: PromptSession[str] = PromptSession(
            [("class:prompt", " › ")],
            style=STYLE,
            completer=WordCompleter(list(COMMANDS), sentence=True),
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
    print(f"◆ Agent  ·  {model}  ·  /help")
    if profile.tools.intersection(REPORTS):
        print("  " + HINT)
    if cloud:
        print("  Сообщения и результаты инструментов отправляются NVIDIA.")
    while True:
        try:
            line = (prompt.prompt() if prompt else input()).strip()
        except EOFError:
            break
        except KeyboardInterrupt:
            continue
        if not line:
            continue
        if line == "/exit":
            break
        if line == "/new":
            session.reset()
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
                f"  ·  пары: {len(session.request('', ()).history)}/{profile.limits.history_turns}"
            )
            if cloud:
                print(
                    f"  Вход: {stats.incoming}  ·  выход: {stats.outgoing}"
                    f"  ·  с данными о расходе: {stats.measured}/{stats.requests}"
                )
                print("  ctx — вход последнего запроса. * — неполные данные.")
        elif line.startswith("/"):
            for name, desc in COMMANDS.items():
                print(f"  {name:8}  {desc}")
            print("  Ctrl+C — отмена  ·  Ctrl+D — выход  ·  Tab — дополнение")
        else:
            writing = False
            measured = stats.measured
            if tty and cloud:
                waiting = True
                print("  … NVIDIA", end="", flush=True)
            result = run_task(line, session, provider, on_tool=show_tool)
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
                print(safe(result.answer))
            if not tty:
                print(stats.line(), flush=True)
    LOG.info("chat_finished")
    return 0
