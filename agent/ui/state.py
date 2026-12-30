"""The worker owns session I/O. Rendering uses snapshots and local presentation state."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..capabilities import FilesCapability, PlanCapability, TasksCapability
from ..files import Workspace
from ..guard import StepStatus, TaskEvents
from ..harness import Session
from ..llm import RequestCancellation
from ..observability import LOG, safe
from ..storage import MemoryErrorLocal
from ..tools import IMAGE_TOOLS, ToolCall
from .completer import dir_entries

if TYPE_CHECKING:
    from ..chat import Stats
    from ..images import Preview


@dataclass(frozen=True)
class UserItem:
    text: str


@dataclass(frozen=True)
class ThinkingItem:
    text: str


@dataclass(frozen=True)
class Step:
    name: str
    ms: float
    error: bool


@dataclass(frozen=True)
class ToolGroupItem:
    steps: tuple[Step, ...] = ()
    plan: tuple[str, ...] = ()
    outcomes: tuple[StepStatus, ...] = ()


@dataclass(frozen=True)
class AssistantItem:
    text: str
    previews: tuple[Preview, ...] = ()


@dataclass(frozen=True)
class NoticeItem:
    text: str


Item = UserItem | ThinkingItem | ToolGroupItem | AssistantItem | NoticeItem


@dataclass(frozen=True)
class Inspector:
    model: str
    root: str
    mode: str
    capabilities: tuple[str, ...]
    ratio: float = 0.0
    history_ratio: float | None = None
    tokens: int | None = None
    files: tuple[tuple[str, bool], ...] = ()
    plan: tuple[tuple[str, str], ...] = ()
    tasks: tuple[str, ...] = ()
    count: int = 0


class CockpitState:
    writing = False

    def __init__(self, session: Session, show_thinking: bool) -> None:
        self.session = session
        files = session.capabilities.get("files")
        self.workspace: Workspace | None = (
            files.workspace if isinstance(files, FilesCapability) else None
        )
        self.items: tuple[Item, ...] = ()
        self.last_answer = ""
        self.touched: set[str] = set()
        self._recent = ""
        self.expanded_dirs: set[str] = set()
        self._tree_cache: dict[str, tuple[tuple[str, bool], ...]] = {}
        self.tree_focus = False
        self.tree_index = 0
        self.tree_offset = 0
        self._tree_page = 10
        self.completed_mutations: list[str] = []
        self.web_approved_session = False
        self.show_thinking = show_thinking
        self.show_steps = True
        self.panel = True
        self.started = 0.0
        self.stream_chars = 0
        self.cancellation = RequestCancellation()
        self.cancelled = self.cancellation.event
        self._group: int | None = None
        self._thinking: int | None = None
        self._stats: Callable[[], Stats] | None = None
        self.invalidate: Callable[[], None] = lambda: None
        self.inspector = self._snapshot()

    def _snapshot(self) -> Inspector:
        profile = self.session.profile
        archive = self.session.archive
        model = profile.model.name if profile.provider != "demo" else "DemoProvider"
        mode = "приватный" if archive and not archive.enabled else "обычный"
        caps = self.session.capabilities
        names = tuple(
            label
            for key, label in (
                ("files", "Файлы"),
                ("files", "Таблицы"),
                ("web", "Веб"),
                ("memory", "Память"),
            )
            if key in caps
        )
        root = safe(self.workspace.root.name) if self.workspace else ""
        return Inspector(model, root, mode, names)

    def _build_tree_rows(self, *, refresh: bool = False) -> tuple[tuple[str, bool], ...]:
        if not self.workspace:
            return ()
        # Only walk visible branches. Dropping hidden cache entries forces a fresh
        # read when a collapsed parent with expanded children is opened again.
        cached = {} if refresh else self._tree_cache
        visible: dict[str, tuple[tuple[str, bool], ...]] = {}
        rows: list[tuple[str, bool]] = []

        def walk(folder: str) -> None:
            children = cached.get(folder)
            if children is None:
                children = tuple(dir_entries(self.workspace, folder))
            visible[folder] = children
            for path, is_dir in children:
                rows.append((path, is_dir))
                if is_dir and path in self.expanded_dirs and path not in visible:
                    walk(path)

        walk("")
        self._tree_cache = visible
        return tuple(rows)

    def _sync_tree_cursor(self, page: int = 10) -> None:
        total = len(self.inspector.files)
        if total == 0:
            self.tree_index = 0
            self.tree_offset = 0
            return
        self.tree_index = max(0, min(self.tree_index, total - 1))
        visible = max(1, page)
        max_offset = max(0, total - visible)
        self.tree_offset = max(0, min(self.tree_offset, max_offset))
        if self.tree_index < self.tree_offset:
            self.tree_offset = self.tree_index
        elif self.tree_index >= self.tree_offset + visible:
            self.tree_offset = self.tree_index - visible + 1

    def _expand_ancestors(self, path: str) -> None:
        parts = path.split("/")
        for depth in range(1, len(parts)):
            self.expanded_dirs.add("/".join(parts[:depth]))

    def toggle_tree_dir(self, path: str, *, page: int = 10) -> None:
        if path in self.expanded_dirs:
            self.expanded_dirs.remove(path)
        else:
            self.expanded_dirs.add(path)
        self.inspector = replace(self.inspector, files=self._build_tree_rows())
        self._sync_tree_cursor(page)
        self.invalidate()

    def expand_tree_dir(self, path: str, *, page: int = 10) -> bool:
        if path in self.expanded_dirs:
            return False
        self.toggle_tree_dir(path, page=page)
        return True

    def collapse_tree_dir(self, path: str, *, page: int = 10) -> bool:
        if path not in self.expanded_dirs:
            return False
        self.toggle_tree_dir(path, page=page)
        return True

    def scroll_tree(self, delta: int, *, page: int = 10) -> None:
        total = len(self.inspector.files)
        max_offset = max(0, total - max(1, page))
        updated = max(0, min(self.tree_offset + delta, max_offset))
        if updated != self.tree_offset:
            self.tree_offset = updated
            # Enter must act on a visible row, even after scrolling with the mouse.
            self.tree_index = max(updated, min(self.tree_index, updated + max(1, page) - 1))
            self.invalidate()

    def move_tree(self, delta: int, *, page: int = 10) -> None:
        total = len(self.inspector.files)
        if not total:
            return
        self.tree_index = max(0, min(self.tree_index + delta, total - 1))
        self._sync_tree_cursor(page)
        self.invalidate()

    def refresh(self) -> None:
        snapshot = self._snapshot()
        tasks = self.session.capabilities.get("tasks")
        if isinstance(tasks, TasksCapability):
            try:
                count, text = tasks.tasks.listing()
                lines = tuple(safe(t.strip()) for t in text.splitlines()[:6]) if count else ()
                snapshot = replace(snapshot, count=count, tasks=lines)
            except (OSError, MemoryErrorLocal):
                LOG.warning("inspector_tasks_unavailable")
                snapshot = replace(snapshot, tasks=("Задачи недоступны",))
        plan_cap = self.session.capabilities.get("plan")
        if isinstance(plan_cap, PlanCapability):
            snapshot = replace(snapshot, plan=plan_cap.plan.items())
        files = self._build_tree_rows(refresh=True)
        preferred = self._recent
        previous = self.inspector.files
        if self.tree_focus and 0 <= self.tree_index < len(previous):
            preferred = previous[self.tree_index][0]
        self.inspector = replace(snapshot, files=files)
        if preferred:
            for idx, (path, _) in enumerate(files):
                if path == preferred:
                    self.tree_index = idx
                    break
        self._sync_tree_cursor(self._tree_page)
        self.update_metrics()

    def update_metrics(self) -> None:
        stats = self._stats() if self._stats else None
        total = stats.incoming + stats.outgoing if stats and stats.measured else None
        self.inspector = replace(
            self.inspector,
            ratio=self.session.context_fill_ratio(),
            history_ratio=self.session.history_fill_ratio(),
            tokens=total,
        )
        self.invalidate()

    def append(self, item: Item) -> None:
        self.items += (item,)
        self.invalidate()

    def notice(self, text: str) -> None:
        if text:
            self.append(NoticeItem(safe(text)))

    def heading(self, title: str) -> None:
        self.notice(title.strip())

    def render_answer(self, answer: str) -> None:
        self.last_answer = safe(answer)
        self.append(AssistantItem(self.last_answer))

    def clear(self, *, session: bool = False) -> None:
        self.items = ()
        self.last_answer = ""
        self._thinking = self._group = None
        if session:
            self.touched.clear()
            self._recent = ""
            self.expanded_dirs.clear()
            self._tree_cache.clear()
            self.tree_focus = False
            self.tree_index = 0
            self.tree_offset = 0
            self.web_approved_session = False
        self.invalidate()

    def reset_turn(self) -> None:
        self.completed_mutations.clear()
        self._thinking = self._group = None

    def check_cancel(self) -> None:
        if self.cancelled.is_set():
            raise KeyboardInterrupt

    def start_wait(self) -> None:
        self.check_cancel()
        self.started = time.monotonic()
        self.stream_chars = 0
        self._thinking = None
        self.update_metrics()

    def clear_wait(self) -> None:
        self.started = 0.0
        self.invalidate()

    def end_thinking(self) -> None:
        self._thinking = None

    def note_stream_chunk(self, text: str) -> None:
        self.check_cancel()
        # Only the final, validated answer is displayed and eligible for /copy.
        self.stream_chars += len(text)
        self.invalidate()

    def _set(self, index: int, item: Item) -> None:
        self.items = (*self.items[:index], item, *self.items[index + 1 :])
        self.invalidate()

    def emit_reasoning(self, text: str) -> None:
        self.check_cancel()
        if self._thinking is None:
            self._thinking = len(self.items)
            self.append(ThinkingItem(""))
        item = self.items[self._thinking]
        assert isinstance(item, ThinkingItem)
        self._set(self._thinking, ThinkingItem(item.text + safe(text)))

    def _steps(self) -> ToolGroupItem:
        if self._group is None:
            self._group = len(self.items)
            self.append(ToolGroupItem())
        item = self.items[self._group]
        assert isinstance(item, ToolGroupItem)
        return item

    def show_plan(self, names: tuple[str, ...]) -> None:
        self.check_cancel()
        group = self._steps()
        assert self._group is not None
        self._set(self._group, replace(group, plan=names, outcomes=()))

    def show_plan_done(self, outcomes: tuple[StepStatus, ...]) -> None:
        group = self._steps()
        assert self._group is not None
        self._set(self._group, replace(group, outcomes=outcomes))

    def show_tool(self, call: ToolCall, ms: float, error: bool) -> None:
        detail = ""
        if call.name in IMAGE_TOOLS or call.name.startswith(("file_", "table_")):
            detail = str(call.arguments.get("path", ""))
            if not error and detail and call.name not in {"file_search", "file_list"}:
                self._recent = detail.removeprefix("./")
                self.touched.add(self._recent)
                self._expand_ancestors(self._recent)
        elif call.name.startswith("task_"):
            detail = str(call.arguments.get("task_id", call.arguments.get("status", "")))
        elif call.name == "skill_load":
            detail = str(call.arguments.get("name", ""))
        elif call.name == "plan_update" and not error:
            plan_cap = self.session.capabilities.get("plan")
            if isinstance(plan_cap, PlanCapability):
                steps = plan_cap.plan.items()
                done = sum(st == "done" for st, _ in steps)
                detail = f"{done}/{len(steps)}"
                self.inspector = replace(self.inspector, plan=steps)
        label = safe(f"{call.name} {detail}".strip())
        if not error and any(t.mutating and t.name == call.name for t in self.session.tools):
            self.completed_mutations.append(label)
        group = self._steps()
        assert self._group is not None
        self._set(self._group, replace(group, steps=(*group.steps, Step(label, ms, error))))
        self.check_cancel()

    def task_events(self, get_stats: Callable[[], Stats]) -> TaskEvents:
        self._stats = get_stats

        def end(usage: dict[str, int], chars: int) -> None:
            stats = get_stats()
            stats.record(usage)
            stats.reasoning_chars += chars
            self.clear_wait()
            self.update_metrics()
            self.check_cancel()

        return TaskEvents(
            on_model_start=self.start_wait,
            on_model_end=end,
            on_tool_done=self.show_tool,
            on_plan=self.show_plan,
            on_plan_done=self.show_plan_done,
        )
