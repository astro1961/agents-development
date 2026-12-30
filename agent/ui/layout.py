"""Cockpit Split. Only the prompt-toolkit event loop owns keyboard input."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import ThreadedCompleter
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import History
from prompt_toolkit.input import Input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import (
    BufferControl,
    ConditionalContainer,
    Dimension,
    Float,
    FloatContainer,
    FormattedTextControl,
    HSplit,
    Layout,
    VSplit,
    Window,
)
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from prompt_toolkit.output import ColorDepth, Output
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import Frame

from ..capabilities import TasksCapability
from ..config import load_models
from ..guard import Deny
from ..harness import Session
from ..images import ImageRenderer, Preview, kitty_graphics_supported
from ..markdown import render_markdown
from ..observability import LOG, safe
from ..storage import MemoryErrorLocal
from ..tools import ToolCall
from . import theme
from .completer import SmithCompleter
from .modals import Dialog, picker
from .state import (
    AssistantItem,
    CockpitState,
    Inspector,
    Item,
    NoticeItem,
    ThinkingItem,
    ToolGroupItem,
    UserItem,
)


def _lines(text: FormattedText, width: int) -> list[FormattedText]:
    """Wrap even long unbroken diff lines by cells, without losing whitespace."""
    lines = [FormattedText()]
    column = 0
    for style, value, *_ in text:
        value = value.expandtabs(4)
        start = 0
        for i, c in enumerate(value):
            size = get_cwidth(c)
            if c == "\n" or column + size > width:
                if i > start:
                    lines[-1].append((style, value[start:i]))
                start = i + int(c == "\n")
                lines.append(FormattedText())
                column = 0
            if c != "\n":
                column += size
        if start < len(value):
            lines[-1].append((style, value[start:]))
    return lines


def _wrap_modal_lines(text: FormattedText, width: int) -> list[FormattedText]:
    """Wrap modal preview text on word boundaries, preserving each line's indent."""
    if width <= 4:
        return _lines(text, max(1, width))
    out: list[FormattedText] = []
    # Split styled spans into raw logical lines first.
    logical: list[list[tuple[str, str]]] = [[]]
    for style, value, *_ in text:
        parts = value.expandtabs(4).split("\n")
        for idx, part in enumerate(parts):
            if idx:
                logical.append([])
            if part:
                logical[-1].append((style, part))
    for spans in logical:
        plain = "".join(v for _, v in spans)
        if not plain or get_cwidth(plain) <= width:
            out.append(FormattedText(spans))
            continue
        indent_len = len(plain) - len(plain.lstrip(" "))
        indent = " " * min(indent_len, max(0, width // 3))
        tokens: list[tuple[str, str]] = []
        for style, part in spans:
            chunk = ""
            is_space = None
            for ch in part:
                sp = ch == " "
                if is_space is None or sp == is_space:
                    chunk += ch
                    is_space = sp
                else:
                    tokens.append((style, chunk))
                    chunk = ch
                    is_space = sp
            if chunk:
                tokens.append((style, chunk))
        cur = FormattedText()
        col = 0
        has_content = False
        wrapped = False

        def flush(pad: str = indent) -> None:
            nonlocal cur, col, has_content, wrapped
            while cur and cur[-1][1].strip() == "" and has_content:
                cur.pop()
            out.append(cur)
            cur = FormattedText([("", pad)]) if pad else FormattedText()
            col = len(pad)
            has_content = False
            wrapped = True

        for style, tok in tokens:
            tok_w = get_cwidth(tok)
            if tok.strip() == "":
                if wrapped and not has_content:
                    continue
                if col == 0 or col + tok_w <= width:
                    cur.append((style, tok))
                    col += tok_w
                else:
                    flush()
                continue
            if has_content and col + tok_w > width:
                flush()
            if col + tok_w <= width:
                cur.append((style, tok))
                col += tok_w
                has_content = True
            else:
                avail = max(1, width - col)
                for idx, piece in enumerate(_lines(FormattedText([(style, tok)]), avail)):
                    if idx > 0:
                        flush()
                    cur.extend(piece)
                    col = sum(get_cwidth(v) for _, v, *_ in cur)
                    has_content = True
        if cur or not out:
            out.append(cur)
    return out


def _tool_group(item: ToolGroupItem, width: int, expanded: bool) -> FormattedText:
    mark = "▾" if expanded else "▸"
    total = sum(s.ms for s in item.steps)
    title = f" {mark} Выполнено шагов: {len(item.steps)} ({total:.0f} ms)"
    out = FormattedText([("class:step", theme.clip(title, width).ljust(width))])
    if not expanded:
        return out
    for step in item.steps:
        timing = f"  {step.ms:.0f} ms"
        label = theme.clip(step.name, width - 7 - len(timing))
        padding = " " * max(0, width - 6 - get_cwidth(label) - len(timing))
        out.extend(
            [
                ("class:rule", "\n│  "),
                ("class:negative", "✗ ") if step.error else ("class:positive", "✓ "),
                ("", label),
                ("class:meta", timing),
                ("class:rule", padding + "│"),
            ]
        )
    if item.plan and not item.outcomes:
        out.append(("class:meta", "\n│  План · " + " → ".join(item.plan)))
    for name, status in zip(item.plan, item.outcomes, strict=False):
        if status in {"skipped", "unconfirmed"}:
            desc = "пропущен" if status == "skipped" else "не подтверждён"
            out.append(("class:warning", f"\n│  · {name} · {desc}"))
    out.append(("class:rule", "\n╰" + "─" * max(0, width - 2) + "╯"))
    return out


def _render_item(state: CockpitState, item: Item, width: int) -> FormattedText:
    out = FormattedText()
    if isinstance(item, UserItem):
        out.extend([("class:accent", "❯ "), ("", item.text)])
    elif isinstance(item, AssistantItem):
        renderer = getattr(state, "images", None)
        previews = {p.path: p for p in item.previews}

        def show(alt: str, path: str, cols: int) -> list[list[tuple[str, str]]] | None:
            if isinstance(renderer, ImageRenderer) and path in previews:
                return renderer.display(previews[path], cols)
            return None

        if not item.text and item.previews:
            for row in show("", item.previews[0].path, width) or []:
                if out:
                    out.append(("", "\n"))
                out.extend(row)
        else:
            out.extend(render_markdown(item.text, width=max(8, width), image_renderer=show))
    elif isinstance(item, NoticeItem):
        out.append(("class:meta", item.text))
    elif isinstance(item, ThinkingItem):
        mark = "▾" if state.show_thinking else "▸"
        out.append(("class:meta", f"{mark} Мысли · {len(item.text)} симв. · ^O"))
        if state.show_thinking:
            out.append(("class:meta italic", "\n" + item.text))
    elif isinstance(item, ToolGroupItem):
        out.extend(_tool_group(item, width, state.show_thinking))
    return out


class Viewport(UIControl):
    def __init__(self, state: Cockpit, *, modal: bool = False) -> None:
        self.state = state
        self.modal = modal
        self.offset = 0
        self.page = 1
        self._key: tuple[object, ...] = ()
        self._lines: list[FormattedText] = []
        self._rows: dict[Item, list[FormattedText]] = {}

    def _feed_rows(self, items: tuple[Item, ...], width: int) -> list[FormattedText]:
        # Keep only the current feed. New stream fragments replace one immutable item.
        current: dict[Item, list[FormattedText]] = {}
        rows: list[FormattedText] = []
        for item in items:
            cached = self._rows.get(item)
            if cached is None:
                rendered = _render_item(self.state, item, width)
                wrapper = (
                    _wrap_modal_lines
                    if isinstance(item, (UserItem, NoticeItem, ThinkingItem))
                    else _lines
                )
                cached = wrapper(rendered, max(1, width))
            current[item] = cached
            if rows:
                rows.append(FormattedText())
            rows.extend(cached)
        self._rows = current
        return rows

    def create_content(self, width: int, height: int) -> UIContent:
        state = self.state
        dialog = state.modal if self.modal else None
        items = () if self.modal else state.items
        key = (
            width,
            state.show_thinking,
            state.images.revision,
            items,
            dialog,
            dialog.full if dialog else None,
            dialog.index if dialog else None,
        )
        if key != self._key:
            if key[:3] != self._key[:3]:
                self._rows.clear()
            self._lines = (
                _wrap_modal_lines(dialog.preview(width), max(1, width))
                if dialog
                else self._feed_rows(items, width)
            )
            self._key = key
        rows = self._lines
        self.page = max(1, height - 1)
        limit = max(0, len(rows) - height)
        self.offset = max(0, min(self.offset, limit))
        start = self.offset if self.modal else limit - self.offset
        if dialog and dialog.options:
            start = min(limit, max(0, dialog.index - height // 2))
        visible = rows[start : start + height]
        return UIContent(get_line=lambda n: visible[n], line_count=len(visible), show_cursor=False)

    def reset(self) -> None:
        self._key = ()
        self._lines = []
        self._rows.clear()
        self.offset = 0

    def scroll(self, amount: int) -> None:
        self.offset += amount if self.modal else -amount
        self.state.invalidate()

    def mouse_handler(self, mouse_event: MouseEvent) -> None:
        if mouse_event.event_type == MouseEventType.SCROLL_UP:
            self.scroll(-3)
        if mouse_event.event_type == MouseEventType.SCROLL_DOWN:
            self.scroll(3)


def _plan_rows(plan: tuple[tuple[str, str], ...], width: int) -> list[FormattedText]:
    if not plan:
        return []
    done = sum(st == "done" for st, _ in plan)
    rows: list[FormattedText] = [
        FormattedText([("class:inspector.heading", f"ПЛАН РАБОТЫ  ({done}/{len(plan)})")])
    ]
    marks = {
        "done": ("✓ ", "class:positive"),
        "in_progress": ("● ", "class:accent"),
        "pending": ("○ ", "class:inspector"),
        "skipped": ("– ", "class:meta"),
    }
    for st, title in plan:
        mark, style = marks.get(st, ("○ ", "class:inspector"))
        rows.extend(_wrap_modal_lines(FormattedText([(style, " " + mark + title)]), max(12, width)))
    return rows


def _status_bar(
    snapshot: Inspector,
    width: int,
    *,
    left_text: str = "",
    left_style: str = "class:meta",
) -> FormattedText:
    """Single-line Hermes/DeepSeek-style bottom status bar: hints/activity left, telemetry right."""
    percent = int(snapshot.ratio * 100)
    bar_len = 8 if width >= 88 else 6
    filled = min(bar_len, percent * bar_len // 100)
    req_warn = percent >= 75
    history = int(snapshot.history_ratio * 100) if snapshot.history_ratio is not None else None
    hist_warn = history is not None and history >= 75
    right: list[tuple[str, str]] = [
        ("class:warning" if req_warn else "class:meta", f"Запрос {percent}% "),
        ("class:warning" if req_warn else "class:inspector.heading", "█" * filled),
        ("class:rule", "░" * (bar_len - filled)),
    ]
    if history is not None:
        right.append(("class:meta", " · "))
        right.append(("class:warning" if hist_warn else "class:inspector", f"История {history}%"))
    if req_warn or hist_warn:
        right.append(("class:warning", " /compact"))
    if snapshot.tokens is not None:
        total = f"{snapshot.tokens:,}".replace(",", " ")
        right.append(("class:meta", " · "))
        right.append(("class:inspector", f"Σ {total}"))
    right.append(("class:meta", " · "))
    right.append(("class:warning" if snapshot.mode == "приватный" else "class:meta", snapshot.mode))

    inner = max(1, width - 2)
    right_w = sum(get_cwidth(v) for _, v in right)
    if right_w > inner:
        hist_part = f" · Ист {history}%" if history is not None else ""
        compact = f"Запрос {percent}%{hist_part} · {snapshot.mode}"
        return FormattedText([("", " "), ("class:meta", theme.clip(compact, inner)), ("", " ")])

    avail = inner - right_w - 2
    shown_left = ""
    if avail >= 6:
        if left_text:
            shown_left = theme.clip(left_text, avail)
        else:
            for candidate in ("/ команды · ^O мысли и шаги", "/ команды · ^O", "/ команды"):
                if get_cwidth(candidate) <= avail:
                    shown_left = candidate
                    break

    left_w = get_cwidth(shown_left)
    gap = " " * max(1, inner - left_w - right_w)
    out = FormattedText([("", " ")])
    if shown_left:
        out.append((left_style, shown_left))
    out.append(("", gap))
    out.extend(right)
    out.append(("", " "))
    return out


class Cockpit(CockpitState):
    def __init__(
        self,
        session: Session,
        commands: dict[str, str],
        *,
        show_thinking: bool = True,
        history: History | None = None,
        input: Input | None = None,
        output: Output | None = None,
    ) -> None:
        super().__init__(session, show_thinking)
        self.modal: Dialog | None = None
        self._answer = ""
        self._timer: asyncio.TimerHandle | None = None
        self.pending: deque[str] = deque()
        self.busy = False
        self.exiting = False
        self.last_interrupt = 0.0
        self.handler: Callable[[str], int | None] = lambda line: None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="smith-ui")
        self.feed = Viewport(self)
        self.preview = Viewport(self, modal=True)
        self.commands = commands
        self.commands["/copy"] = "скопировать последний ответ"
        if self.workspace:
            self.commands["/view"] = "показать изображение из рабочей папки · /view файл.png"
        models = {
            k: v.model.name
            for k, v in load_models().items()
            if v.provider != "demo" and session.profile.provider != "demo"
        }
        self.buffer = Buffer(
            history=history,
            multiline=True,
            complete_while_typing=True,
            completer=ThreadedCompleter(SmithCompleter(commands, self.workspace, models)),
        )
        self.editor = Window(
            BufferControl(buffer=self.buffer),
            height=Dimension(min=1, max=5),
            dont_extend_height=True,
            wrap_lines=True,
        )
        real_tty = output is None
        color_depth: ColorDepth | None = (
            ColorDepth.DEPTH_1_BIT
            if theme.no_color()
            else ColorDepth.TRUE_COLOR
            if real_tty and kitty_graphics_supported()
            else None
        )
        self.app: Application[int] = Application(
            layout=Layout(self._layout(), focused_element=self.editor),
            key_bindings=self._keys(),
            full_screen=True,
            mouse_support=True,
            style=theme.style(),
            input=input,
            output=output,
            color_depth=color_depth,
            include_default_pygments_style=False,
            min_redraw_interval=0.03,
            refresh_interval=0.4,
        )

        def _write_raw(seq: str) -> None:
            self.app.output.write_raw(seq)
            self.app.output.flush()

        self.images = ImageRenderer(
            self.workspace,
            write_raw=_write_raw if real_tty else None,
            kitty=real_tty and kitty_graphics_supported(),
        )
        self.invalidate = self.app.invalidate

    @property
    def width(self) -> int:
        return self.app.output.get_size().columns

    def _header(self) -> FormattedText:
        width = max(12, self.width - 2)
        info = self.inspector
        root = f"  ·  ~/{info.root}" if info.root else ""
        body = theme.clip(f"Agent Smith  ·  {info.model}{root}", width - 2)
        return FormattedText([("class:accent", "◆ "), ("bold", body)])

    def _footer(self) -> FormattedText:
        left_text = ""
        left_style = "class:meta"
        if self.modal:
            left_text = "PgUp/PgDn прокрутка · Esc отмена"
        elif self.cancelled.is_set() and self.busy:
            left_text = "Отмена… · ожидаю завершения"
            left_style = "class:warning"
        elif self.started:
            queue = f" · в очереди {len(self.pending)}" if self.pending else ""
            left_text = (
                f"◆ Модель · {time.monotonic() - self.started:.1f} с · "
                f"{self.stream_chars} симв.{queue}"
            )
            left_style = "class:accent"
        elif self.busy:
            queue = f" · в очереди {len(self.pending)}" if self.pending else ""
            left_text = "◆ Выполняю…" + queue
            left_style = "class:accent"
        return _status_bar(self.inspector, self.width, left_text=left_text, left_style=left_style)

    def _layout(self) -> HSplit:
        def rule() -> Window:
            return Window(height=1, char="─", style="class:rule")

        def dock_width() -> int:
            return max(20, self.width - 2)

        def plan_rows() -> list[FormattedText]:
            return _plan_rows(self.inspector.plan, dock_width())

        def plan_content() -> FormattedText:
            out = FormattedText()
            for idx, row in enumerate(plan_rows()[:6]):
                if idx:
                    out.append(("", "\n"))
                out.extend(row)
            return out

        def plan_height() -> int:
            return max(1, min(6, len(plan_rows())))

        def preview_height() -> int:
            dialog = self.modal
            if dialog is None:
                return 1
            inner_w = max(12, dock_width() - 2)
            rows_needed = len(_wrap_modal_lines(dialog.preview(inner_w), inner_w))
            chrome = 6 + len(dialog.choices()) + (1 if dialog.warning else 0)
            max_cap = 26 if dialog.full else 14
            cap = min(max_cap, max(3, self.app.output.get_size().rows - chrome - 2))
            return max(1, min(cap, rows_needed))

        def choice_height() -> int:
            dialog = self.modal
            return max(1, len(dialog.choices())) if dialog and dialog.call else 1

        def choice_rows() -> FormattedText:
            dialog = self.modal
            if not dialog or not dialog.call:
                return FormattedText()
            return dialog.choice_lines(max(16, dock_width() - 2))

        def padded(window: Window) -> VSplit:
            return VSplit([Window(width=1), window, Window(width=1)])

        active = Condition(lambda: self.modal is not None)
        has_plan = Condition(lambda: bool(self.inspector.plan) and self.modal is None)
        has_call = Condition(lambda: bool(self.modal and self.modal.call))
        has_warning = Condition(lambda: bool(self.modal and self.modal.warning))
        prompt = Frame(
            VSplit(
                [Window(FormattedTextControl("❯ "), width=2, style="class:accent"), self.editor]
            ),
            style="class:input",
        )
        plan_dock = HSplit(
            [
                rule(),
                Window(
                    FormattedTextControl(plan_content),
                    height=plan_height,
                    always_hide_cursor=True,
                ),
            ]
        )
        dock = HSplit(
            [
                Window(height=1, char="─", style="class:accent"),
                padded(
                    Window(
                        FormattedTextControl(
                            lambda: (
                                [("class:accent bold", f"◆ {self.modal.title}")]
                                if self.modal
                                else []
                            )
                        ),
                        height=1,
                    )
                ),
                padded(Window(self.preview, height=preview_height, always_hide_cursor=True)),
                ConditionalContainer(
                    padded(
                        Window(
                            FormattedTextControl(choice_rows),
                            height=choice_height,
                            always_hide_cursor=True,
                        )
                    ),
                    has_call,
                ),
                ConditionalContainer(
                    padded(
                        Window(
                            FormattedTextControl(lambda: self.modal.warning if self.modal else ""),
                            height=1,
                            style="class:warning",
                        )
                    ),
                    has_warning,
                ),
                padded(
                    Window(
                        FormattedTextControl(lambda: self.modal.hint if self.modal else ""),
                        height=1,
                        style="class:meta",
                    )
                ),
            ]
        )
        menu = CompletionsMenu(max_height=6, extra_filter=~active)
        transcript = FloatContainer(
            content=Window(self.feed, always_hide_cursor=True),
            floats=[
                Float(bottom=0, xcursor=True, attach_to_window=self.editor, content=menu),
            ],
        )
        body = HSplit(
            [
                Window(FormattedTextControl(self._header), height=1),
                rule(),
                transcript,
                ConditionalContainer(plan_dock, has_plan),
                ConditionalContainer(dock, active),
                ConditionalContainer(prompt, ~active),
            ]
        )
        center = VSplit([Window(width=1), body, Window(width=1)])
        return HSplit(
            [
                center,
                rule(),
                Window(FormattedTextControl(self._footer), height=1),
            ]
        )

    def ask(self, dialog: Dialog) -> bool | Deny | str | None:
        self.check_cancel()
        self.preview.offset = 0
        self.modal = dialog
        self.invalidate()
        while not dialog.done.wait(0.1):
            self.check_cancel()
        self.check_cancel()
        return dialog.result

    def approve(self, call: ToolCall) -> bool | Deny:
        self.check_cancel()
        web = call.name in {"web_search", "web_extract"}
        if web and self.web_approved_session:
            return True
        result = self.ask(
            Dialog("Разрешить веб-вызов?" if web else "Разрешить действие?", call=call)
        )
        if web and result == "session":
            self.web_approved_session = True
            self.notice("Веб разрешён до /new или /private.")
            return True
        return result if isinstance(result, (bool, Deny)) else Deny()

    def _copy(self) -> None:
        last = self.last_answer
        if not last:
            self.notice("Пока нет ответа для копирования.")
            return
        self.app.clipboard.set_text(last)
        clipboard = (
            ["wl-copy"]
            if os.environ.get("WAYLAND_DISPLAY")
            else ["xclip", "-selection", "clipboard"]
            if os.environ.get("DISPLAY")
            else ["pbcopy"]
        )
        binary = shutil.which(clipboard[0])
        if binary:
            try:
                subprocess.run(
                    [binary, *clipboard[1:]],
                    input=last.encode(),
                    check=True,
                    timeout=2,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.notice("Последний ответ скопирован.")
                return
            except (OSError, subprocess.SubprocessError):
                pass
        self.notice("Системный буфер недоступен. Вставка в Smith — Ctrl+Y.")

    def render_answer(self, answer: str) -> None:
        if "![" not in answer:
            super().render_answer(answer)
            return
        previews: dict[str, Preview | None] = {}

        def prepare(alt: str, path: str, cols: int) -> None:
            self.check_cancel()
            if path not in previews and len(previews) < 4:
                previews[path] = self.images.prepare(alt, path, cols)

        self.last_answer = safe(answer)
        render_markdown(
            self.last_answer,
            width=max(16, self.width - 2),
            image_renderer=prepare,
        )
        self.append(AssistantItem(self.last_answer, tuple(p for p in previews.values() if p)))

    def _work(self, line: str) -> int | None:
        try:
            self.check_cancel()
            self.items = self.items[-200:]
            command = line.casefold()
            if command == "/copy":
                self._copy()
                return None
            parts = line.split(None, 1)
            if parts and parts[0].casefold() == "/view":
                raw_path = parts[1].strip() if len(parts) == 2 else ""
                if not self.workspace or not raw_path:
                    self.notice("Укажите путь к изображению: /view путь/к/файлу.png")
                    return None
                preview = self.images.prepare("", raw_path, max(16, self.width - 2))
                if preview is None:
                    self.notice("Файл не найден или не является PNG/JPEG/GIF/WEBP до 5 МБ.")
                    return None
                self.append(AssistantItem("", (preview,)))
                return None
            if command in {"/model", "/resume", "/skills"}:
                dialog = picker(self.session, command)
                if dialog:
                    result = self.ask(dialog)
                    if not isinstance(result, str):
                        return None
                    line = result
            self.check_cancel()
            if line:
                self.append(UserItem(safe(line)))
            return self.handler(line)
        except KeyboardInterrupt:
            self.notice("Отменено.")
        except (OSError, MemoryErrorLocal):
            self.notice("Не удалось прочитать локальные данные.")
        except Exception as exc:
            LOG.error("cockpit_failed", extra={"exc_type": type(exc).__name__})
            self.notice("Ошибка интерфейса. Проверьте журнал Smith.")
        finally:
            self.clear_wait()
            self.refresh()
        return None

    async def _execute(self, line: str) -> None:
        try:
            loop = asyncio.get_running_loop()
            while True:
                # The previous command might have switched to /private or /new.
                if line and line.casefold() != "/exit":
                    self.buffer.history.append_string(line)
                code = await loop.run_in_executor(self.executor, self._work, line)
                if self.exiting or code is not None or not self.pending:
                    break
                line = self.pending.popleft()
                if line.casefold() == "/exit":
                    code = 0
                    break
                self.feed.offset = 0
        finally:
            self.modal = None
            self.preview.reset()
            self.invalidate()
            self.busy = False
        if self.exiting or code is not None:
            self.app.exit(result=code or 0)

    def submit(self, line: str) -> None:
        if self.busy:
            if line and not self.cancelled.is_set():
                self.pending.append(line)
            return
        if line.casefold() == "/exit":
            self.app.exit(result=0)
            return
        self.cancelled.clear()
        self.last_interrupt = 0
        self.feed.offset = 0
        self.busy = True
        self.app.create_background_task(self._execute(line))

    def _interrupt(self, exit_now: bool = False) -> None:
        now = time.monotonic()
        quit_requested = exit_now or now - self.last_interrupt <= 3
        self.last_interrupt = now
        self.buffer.reset()
        self.pending.clear()
        self._answer = ""
        if self.busy:
            self.exiting = quit_requested
            self.cancellation.cancel()
            if self.modal:
                self.modal.done.set()
                self.modal = None
        elif quit_requested:
            self.app.exit(result=0)
        else:
            self.notice("Нажмите Ctrl+C ещё раз для выхода.")

    def _choose(self, dialog: Dialog, key: str) -> None:
        if self.modal is not dialog:
            return
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if dialog.call:
            # Don't mistake the leading д in a word or typo such as "дв" for consent.
            if key == "enter" and self._answer:
                key = self._answer
            elif key not in {"escape", "paste", "up", "down", "enter"} and (
                self._answer or key.casefold() in {"д", "y", "с", "s"}
            ):
                self._answer = (self._answer + key)[:12]
                self._timer = asyncio.get_running_loop().call_later(
                    0.25, self._choose, dialog, "enter"
                )
                return
            self._answer = ""
        if dialog.key(key):
            self.modal = None
            self.preview.reset()
            dialog.done.set()
        elif dialog.full:
            self.preview.offset = 0
        elif dialog.options and key in ("up", "down"):
            page = max(1, self.preview.page)
            if dialog.index < self.preview.offset:
                self.preview.offset = dialog.index
            elif dialog.index >= self.preview.offset + page:
                self.preview.offset = dialog.index - page + 1
        self.invalidate()

    def _keys(self) -> KeyBindings:
        keys = KeyBindings()
        active = Condition(lambda: self.modal is not None)

        @keys.add("c-c")
        @keys.add("<sigint>")
        def cancel(event: KeyPressEvent) -> None:
            self._interrupt()

        @keys.add("c-d")
        def leave(event: KeyPressEvent) -> None:
            self._interrupt(True)

        @keys.add("pageup")
        @keys.add("pagedown")
        def scroll(event: KeyPressEvent) -> None:
            target = self.preview if self.modal else self.feed
            target.scroll(target.page * (-1 if event.key_sequence[0].key == Keys.PageUp else 1))

        @keys.add("c-o", filter=~active)
        def toggle_thinking(event: KeyPressEvent) -> None:
            self.show_thinking = not self.show_thinking

        @keys.add(Keys.Any, filter=active)
        @keys.add("enter", filter=active)
        @keys.add("up", filter=active)
        @keys.add("down", filter=active)
        @keys.add("escape", filter=active, eager=True)
        @keys.add(Keys.BracketedPaste, filter=active)
        def choose(event: KeyPressEvent) -> None:
            dialog = self.modal
            if dialog is None:
                return
            key = event.key_sequence[0].key
            names: dict[Keys | str, str] = {
                Keys.ControlM: "enter",
                Keys.Up: "up",
                Keys.Down: "down",
                Keys.Escape: "escape",
                Keys.BracketedPaste: "paste",
            }
            self._choose(dialog, names.get(key, event.data or "unknown"))

        @keys.add("escape", "enter", filter=~active)
        def newline(event: KeyPressEvent) -> None:
            self.buffer.insert_text("\n")

        @keys.add("escape", filter=~active)
        def dismiss(event: KeyPressEvent) -> None:
            self.buffer.cancel_completion()

        completing = ~active & Condition(lambda: self.buffer.complete_state is not None)

        @keys.add("down", filter=completing)
        @keys.add("tab", filter=~active)
        def complete(event: KeyPressEvent) -> None:
            if self.buffer.complete_state:
                self.buffer.complete_next()
            else:
                self.buffer.start_completion(select_first=True)

        @keys.add("up", filter=completing)
        def previous(event: KeyPressEvent) -> None:
            self.buffer.complete_previous()

        @keys.add("enter", filter=~active)
        def enter(event: KeyPressEvent) -> None:
            completion = self.buffer.complete_state
            if completion and completion.current_completion:
                self.buffer.complete_state = None
                return
            line = self.buffer.text.strip()
            self.buffer.reset()
            self.submit(line)

        return keys

    def clear(self, *, session: bool = False) -> None:
        super().clear(session=session)
        self.images.clear_cache()
        if self.app.loop is not None:
            self.app.loop.call_soon_threadsafe(self.images.reset_terminal)
        else:
            self.images.reset_terminal()

    async def _reminders(self, interval: float = 30) -> None:
        capability = self.session.capabilities.get("tasks")
        if not isinstance(capability, TasksCapability):
            return
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(interval)
            if self.busy or self.exiting:
                continue
            notice = await loop.run_in_executor(self.executor, capability.tasks.claim_reminders)
            if notice:
                self.notice(notice)

    def run(
        self,
        handler: Callable[[str], int | None],
        *,
        demo: bool = False,
        close: Callable[[], None] | None = None,
    ) -> int:
        self.handler = handler
        LOG.info("cockpit_started")
        try:
            self.refresh()

            def startup() -> None:
                if demo:
                    self.submit("")
                else:
                    self.app.create_background_task(self._reminders())

            return self.app.run(pre_run=startup)
        finally:
            self.images.reset()
            self.cancellation.cancel()
            if self.modal:
                self.modal.done.set()
            if self._timer:
                self._timer.cancel()
            if close:
                self.executor.submit(close)
            self.executor.shutdown(wait=True)
            LOG.info("cockpit_finished")
