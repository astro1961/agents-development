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
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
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
        out.append(("class:meta", f"{mark} Мысли · {len(item.text)} симв. · Ctrl+O"))
        if state.show_thinking:
            out.append(("class:meta italic", "\n" + item.text))
    elif isinstance(item, ToolGroupItem):
        out.extend(_tool_group(item, width, state.show_steps))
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
            state.show_steps,
            state.images.revision,
            items,
            dialog,
            dialog.full if dialog else None,
            dialog.index if dialog else None,
        )
        if key != self._key:
            if key[:4] != self._key[:4]:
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


def _tree_budget(height: int) -> int:
    task_rows = max(1, min(5, height - 22))
    # Reserve headings, task rows and capability badges on short screens.
    fixed = 11 + 4 * int(height >= 23) + 3 * int(height >= 32)
    return max(1, min(10, height - fixed - task_rows))


def _inspector(
    snapshot: Inspector,
    width: int,
    height: int,
    touched: set[str],
    *,
    expanded: set[str] | frozenset[str] = frozenset(),
    selected: int | None = None,
    offset: int = 0,
    on_click: Callable[[str, bool, int], None] | None = None,
    on_scroll: Callable[[int], None] | None = None,
) -> FormattedText:
    out = FormattedText()
    rule = "─" * width

    def line(text: str = "", style: str = "") -> None:
        if out:
            out.append(("", "\n"))
        out.append((style, theme.clip(text, width)))

    def wrapped(text: str, style: str = "class:inspector", *, indent: int = 0) -> None:
        wrapped_rows = _wrap_modal_lines(
            FormattedText([(style, " " * indent + text)]), max(4, width)
        )
        for row in wrapped_rows:
            if out:
                out.append(("", "\n"))
            out.extend(row)

    def section(label: str, *, first: bool = False) -> None:
        if height >= 32 and not first:
            line()
        if height >= 23:
            line(rule, "class:rule")
        wrapped(label, "class:inspector.heading")

    line("ИНСПЕКТОР", "class:inspector.heading")
    section("СЕССИЯ", first=True)
    wrapped("Модель  " + snapshot.model)
    percent = int(snapshot.ratio * 100)
    filled = min(10, percent // 10)
    line(f"Запрос {percent:>3}% ", "class:meta")
    out.extend(
        [
            ("class:warning" if percent >= 75 else "class:inspector.heading", "█" * filled),
            ("class:rule", "░" * (10 - filled)),
        ]
    )
    total = f"{snapshot.tokens:,}".replace(",", " ") if snapshot.tokens is not None else "—"
    if snapshot.history_ratio is None:
        line(f"Σ токенов {total}", "class:inspector")
    else:
        history = int(snapshot.history_ratio * 100)
        line(
            f"История {history}%  Σ {total}",
            "class:warning" if history >= 75 else "class:inspector",
        )
    line("Режим   " + snapshot.mode, "class:inspector")
    task_rows = max(1, min(5, height - 22))
    budget = _tree_budget(height)
    total_files = len(snapshot.files)
    start = max(0, min(offset, max(0, total_files - budget)))
    visible = snapshot.files[start : start + budget]
    heading = "РАБОЧАЯ ПАПКА" + (f"  ({snapshot.root})" if snapshot.root else "")
    if total_files > budget:
        heading += f"  {start + 1}–{start + len(visible)}/{total_files}"
    section(heading)
    if not snapshot.files:
        line("Пусто" if snapshot.root else "Отключено", "class:meta")
    for rel_idx, (path, folder) in enumerate(visible):
        idx = start + rel_idx
        depth = path.count("/")
        name = path.rsplit("/", 1)[-1]
        marker = ("▾ " if path in expanded else "▸ ") if folder else "  "
        raw = f"{'  ' * depth}{marker}{name}{'/' if folder else ''}"
        is_touched = path in touched
        is_selected = selected == idx
        clipped = theme.clip(raw, max(4, width - 2)) if is_touched else theme.clip(raw, width)
        pad = max(0, width - get_cwidth(clipped) - (2 if is_touched else 0)) if is_selected else 0
        row_style = (
            "class:inspector.tree.selected"
            if is_selected
            else "class:inspector.tree.touched"
            if is_touched
            else "class:inspector.tree.dir"
            if folder
            else "class:inspector.tree"
        )
        handler: Callable[[MouseEvent], None] | None = None
        if on_click is not None or on_scroll is not None:

            def _mouse(
                event: MouseEvent,
                *,
                _path: str = path,
                _folder: bool = folder,
                _idx: int = idx,
            ) -> None:
                if (
                    event.event_type == MouseEventType.MOUSE_UP
                    and event.button == MouseButton.LEFT
                    and on_click is not None
                ):
                    on_click(_path, _folder, _idx)
                elif event.event_type == MouseEventType.SCROLL_UP and on_scroll is not None:
                    on_scroll(-1)
                elif event.event_type == MouseEventType.SCROLL_DOWN and on_scroll is not None:
                    on_scroll(1)

            handler = _mouse
        if out:
            out.append(("", "\n"))
        if handler is not None:
            out.append((row_style, clipped, handler))
            if is_touched:
                out.append(
                    (
                        "class:inspector.tree.selected" if is_selected else "class:accent",
                        " ●",
                        handler,
                    )
                )
            if pad:
                out.append((row_style, " " * pad, handler))
        else:
            out.append((row_style, clipped))
            if is_touched:
                out.append(
                    ("class:inspector.tree.selected" if is_selected else "class:accent", " ●")
                )
            if pad:
                out.append((row_style, " " * pad))
    if snapshot.plan:
        done_steps = sum(st == "done" for st, _ in snapshot.plan)
        section(f"ПЛАН РАБОТЫ  ({done_steps}/{len(snapshot.plan)})")
        marks = {
            "done": ("✓ ", "class:positive"),
            "in_progress": ("● ", "class:accent"),
            "pending": ("○ ", "class:inspector"),
            "skipped": ("– ", "class:meta"),
        }
        for st, title in snapshot.plan:
            mark, style = marks.get(st, ("○ ", "class:inspector"))
            wrapped(mark + title, style)
    section(f"ЗАДАЧИ  ({snapshot.count} открыто)")
    if not snapshot.tasks:
        line("Нет открытых задач", "class:meta")
    for task in snapshot.tasks[:task_rows]:
        high = "  [high" in task
        label = task.replace("○ ", "[ ] ", 1).split("  [high", 1)[0]
        wrapped(label + (" [high]" if high else ""))
    section("ВОЗМОЖНОСТИ")
    for i, name in enumerate(snapshot.capabilities):
        out.extend(
            [("class:positive", "\n● " if i % 2 == 0 else "  ● "), ("class:inspector", name)]
        )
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
            before_render=self._sync_tree_viewport,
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

    @property
    def panel_width(self) -> int:
        return round(self.width * 0.28) if self.panel and self.width >= 96 else 0

    def _header(self) -> FormattedText:
        width = self.width - self.panel_width - 3
        info = self.inspector
        hint = "[Ctrl+B панель]" if self.width >= 96 else ""
        root = f"  ·  ~/{info.root}" if info.root else ""
        body = theme.clip(f"Agent Smith  ·  {info.model}{root}", width - len(hint) - 3)
        gap = " " * max(1, width - get_cwidth(body) - len(hint) - 2)
        return FormattedText([("class:accent", "◆ "), ("bold", body), ("class:meta", gap + hint)])

    def _footer(self) -> str:
        if self.modal:
            return " PgUp/PgDn прокрутка · Esc отмена"
        if self.tree_focus and self.panel_width:
            return " Дерево: ↑↓ выбор · →/Enter открыть или @путь · ← свернуть · Esc в чат"
        if self.cancelled.is_set() and self.busy:
            return " Отмена…  ·  ожидаю завершения текущего обращения"
        if self.started:
            queue = f"  ·  в очереди {len(self.pending)}" if self.pending else ""
            return (
                f" ◆ Модель · {time.monotonic() - self.started:.1f} с  ·  "
                f"получено {self.stream_chars} симв.  ·  Ctrl+C отмена{queue}"
            )
        if self.busy:
            queue = f"  ·  в очереди {len(self.pending)}" if self.pending else ""
            return " ◆ Выполняю…  ·  Ctrl+C отмена" + queue
        if self.width < 96:
            return " Enter отправить · Alt+Enter ↵ · / · @ · Ctrl+C×2 выход"
        action = "скрыть" if self.panel_width else "показать"
        if self.width < 125:
            return (
                " Enter отправить · Alt+Enter ↵ · / · @ · ^B панель · ^E файлы · ^O мысли · ^T шаги"
            )
        return (
            " Enter отправить · Alt+Enter перенос · / команды · @ файлы · "
            f"Ctrl+B {action} панель · Ctrl+E файлы · Ctrl+O мысли · Ctrl+T шаги · Ctrl+C×2 выход"
        )

    def _focus_tree(self, enabled: bool) -> None:
        self.tree_focus = enabled
        target = self.tree_window if enabled else self.editor
        if self.app.layout.current_window is not target:
            self.app.layout.focus(target)

    def _sync_tree_viewport(self, app: Application[int]) -> None:
        # The worker can dismiss the tree when opening a modal or changing sessions.
        if not self.panel_width:
            self._focus_tree(False)
            return
        if not self.tree_focus and app.layout.current_window is self.tree_window:
            self._focus_tree(False)
        page = _tree_budget(app.output.get_size().rows - 2)
        if page != self._tree_page:
            self._tree_page = page
            self._sync_tree_cursor(page)

    def _insert_at_path(self, path: str) -> None:
        before = self.buffer.document.text_before_cursor
        prefix = " " if before and not before[-1].isspace() else ""
        self._focus_tree(False)
        self.buffer.insert_text(f"{prefix}@{path} ")
        self.invalidate()

    def _on_tree_click(self, path: str, folder: bool, idx: int) -> None:
        if self.modal or not self.panel_width:
            return
        # Mouse events can belong to the frame preceding a refresh.
        files = self.inspector.files
        if not (0 <= idx < len(files) and files[idx] == (path, folder)):
            try:
                idx = files.index((path, folder))
            except ValueError:
                return
        self.tree_index = idx
        if folder:
            self.toggle_tree_dir(path, page=self._tree_page)
        else:
            self._insert_at_path(path)

    def _layout(self) -> HSplit:
        def rule() -> Window:
            return Window(height=1, char="─", style="class:rule")

        def inspector() -> FormattedText:
            height = self.app.output.get_size().rows - 2
            return _inspector(
                self.inspector,
                self.panel_width - 3,
                height,
                self.touched,
                expanded=self.expanded_dirs,
                selected=self.tree_index if self.tree_focus else None,
                offset=self.tree_offset,
                on_click=self._on_tree_click,
                on_scroll=None
                if self.modal
                else lambda delta: self.scroll_tree(delta, page=self._tree_page),
            )

        def dock_width() -> int:
            return max(20, self.width - self.panel_width - 2)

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
        has_call = Condition(lambda: bool(self.modal and self.modal.call))
        has_warning = Condition(lambda: bool(self.modal and self.modal.warning))
        prompt = Frame(
            VSplit(
                [Window(FormattedTextControl("❯ "), width=2, style="class:accent"), self.editor]
            ),
            style="class:input",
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
        left = HSplit(
            [
                Window(FormattedTextControl(self._header), height=1),
                rule(),
                transcript,
                ConditionalContainer(dock, active),
                ConditionalContainer(prompt, ~active),
            ]
        )
        self.tree_window = Window(
            FormattedTextControl(inspector, focusable=True, show_cursor=False),
            width=lambda: max(1, self.panel_width - 3),
            always_hide_cursor=True,
        )
        right = ConditionalContainer(
            VSplit(
                [
                    Window(width=1, char="│", style="class:rule"),
                    Window(width=1),
                    self.tree_window,
                    Window(width=1),
                ]
            ),
            Condition(lambda: bool(self.panel_width)),
        )
        center = VSplit([Window(width=1), left, Window(width=1), right])
        return HSplit(
            [
                center,
                rule(),
                Window(FormattedTextControl(self._footer), height=1, style="class:meta"),
            ]
        )

    def ask(self, dialog: Dialog) -> bool | Deny | str | None:
        self.check_cancel()
        self.tree_focus = False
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
            width=max(16, self.width - self.panel_width - 2),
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
                preview = self.images.prepare(
                    "", raw_path, max(16, self.width - self.panel_width - 2)
                )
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
        tree_active = ~active & Condition(lambda: self.tree_focus and bool(self.panel_width))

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

        @keys.add("c-b", filter=~active)
        @keys.add("c-e", filter=~active)
        @keys.add("c-o", filter=~active)
        @keys.add("c-t", filter=~active)
        def toggle(event: KeyPressEvent) -> None:
            key = event.key_sequence[0].key
            if key == Keys.ControlB:
                self.panel = not self.panel
                if not self.panel:
                    self._focus_tree(False)
            elif key == Keys.ControlE:
                if self.width < 96 or self.workspace is None:
                    self.buffer.cursor_position += self.buffer.document.get_end_of_line_position()
                    return
                self.buffer.cancel_completion()
                self.panel = True
                self._focus_tree(not self.tree_focus)
                if self.tree_focus:
                    self._sync_tree_cursor(self._tree_page)
            elif key == Keys.ControlO:
                self.show_thinking = not self.show_thinking
            else:
                self.show_steps = not self.show_steps

        @keys.add("up", filter=tree_active)
        def tree_up(event: KeyPressEvent) -> None:
            self.move_tree(-1, page=self._tree_page)

        @keys.add("down", filter=tree_active)
        def tree_down(event: KeyPressEvent) -> None:
            self.move_tree(1, page=self._tree_page)

        @keys.add("right", filter=tree_active)
        def tree_right(event: KeyPressEvent) -> None:
            files = self.inspector.files
            if not files or not (0 <= self.tree_index < len(files)):
                return
            path, folder = files[self.tree_index]
            if not folder:
                return
            if not self.expand_tree_dir(path, page=self._tree_page):
                next_idx = self.tree_index + 1
                if next_idx < len(files) and files[next_idx][0].startswith(path + "/"):
                    self.move_tree(1, page=self._tree_page)

        @keys.add("left", filter=tree_active)
        def tree_left(event: KeyPressEvent) -> None:
            files = self.inspector.files
            if not files or not (0 <= self.tree_index < len(files)):
                return
            path, folder = files[self.tree_index]
            if folder and self.collapse_tree_dir(path, page=self._tree_page):
                return
            parent, _, _ = path.rpartition("/")
            if parent:
                for idx, (candidate, _) in enumerate(files):
                    if candidate == parent:
                        self.tree_index = idx
                        self._sync_tree_cursor(self._tree_page)
                        self.invalidate()
                        return

        @keys.add("enter", filter=tree_active)
        @keys.add(" ", filter=tree_active)
        def tree_activate(event: KeyPressEvent) -> None:
            files = self.inspector.files
            if not files or not (0 <= self.tree_index < len(files)):
                return
            path, folder = files[self.tree_index]
            if folder:
                self.toggle_tree_dir(path, page=self._tree_page)
            else:
                self._insert_at_path(path)

        @keys.add("escape", filter=tree_active, eager=True)
        def tree_exit(event: KeyPressEvent) -> None:
            self._focus_tree(False)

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

        @keys.add("escape", "enter", filter=~active & ~tree_active)
        def newline(event: KeyPressEvent) -> None:
            self.buffer.insert_text("\n")

        @keys.add("escape", filter=~active & ~tree_active)
        def dismiss(event: KeyPressEvent) -> None:
            self.buffer.cancel_completion()

        completing = (
            ~active & ~tree_active & Condition(lambda: self.buffer.complete_state is not None)
        )

        @keys.add("down", filter=completing)
        @keys.add("tab", filter=~active & ~tree_active)
        def complete(event: KeyPressEvent) -> None:
            if self.buffer.complete_state:
                self.buffer.complete_next()
            else:
                self.buffer.start_completion(select_first=True)

        @keys.add("up", filter=completing)
        def previous(event: KeyPressEvent) -> None:
            self.buffer.complete_previous()

        @keys.add("enter", filter=~active & ~tree_active)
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
