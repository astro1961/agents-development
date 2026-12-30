"""Track tool call IDs, transcript replies and plan outcomes for one turn."""

from collections.abc import Collection, Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

from .conversation import Transcript
from .guard import StepStatus, TaskEvents
from .observability import safe
from .providers import Message
from .tools import IMAGE_TOOLS, ToolCall


def mutation_target(call: ToolCall) -> tuple[tuple[str, ...], str]:
    if call.name in IMAGE_TOOLS:
        path = str(call.arguments.get("path", "")).strip()
        return (call.name, Path(path).as_posix()), f"{call.name} {safe(path)[:80]}"
    if call.name in {"file_write", "file_patch", "table_write"} and "path" in call.arguments:
        raw_path = str(call.arguments["path"]).strip()
        norm = Path(raw_path).as_posix() if raw_path else ""
        # A retry can change the write mode without changing the intended contents.
        fields = {
            "file_patch": ("old_text", "new_text"),
            "file_write": ("content",),
            "table_write": ("data",),
        }
        keys = fields[call.name]
        intent = (
            tuple(str(call.arguments[k]) for k in keys)
            if all(k in call.arguments for k in keys)
            else ()
        )
        target = (call.name, norm, *intent)
        return target, f"{call.name} {safe(raw_path)[:80]}"
    if call.name in {"task_update", "task_delete"} and "task_id" in call.arguments:
        ident = str(call.arguments["task_id"]).strip().upper()
        return ("task", ident), f"{call.name} {safe(ident)}"
    if call.name == "task_add":
        return ("task_add", str(call.arguments.get("text", "")).strip().casefold()), call.name
    return (call.name, ""), call.name


class BatchTracker:
    """Each assistant call gets one tool reply, even when execution is interrupted."""

    def __init__(
        self, transcript: Transcript, known: Collection[str], events: TaskEvents | None
    ) -> None:
        self._transcript = transcript
        self._known = known
        self._events = events
        self._used = {c.call_id for m in transcript.messages for c in m.tool_calls if c.call_id}
        self._seq = 0
        self._calls: tuple[ToolCall, ...] = ()
        self._labels: tuple[str, ...] = ()
        self._plan: list[StepStatus] = []
        self._index = 0
        self._verified = False

    def register(self, batch: tuple[ToolCall, ...]) -> tuple[ToolCall, ...]:
        """Reserve IDs before validation, but never store malformed arguments in history."""
        assert self._index == len(self._calls) and not self._plan
        supplied = {c.call_id for c in batch if c.call_id}
        assigned = []
        for call in batch:
            cid = call.call_id
            if not cid or cid in self._used:
                while True:
                    self._seq += 1
                    cid = f"call_{self._seq}"
                    if cid not in self._used and cid not in supplied:
                        break
            self._used.add(cid)
            assigned.append(replace(call, call_id=cid))
        self._calls = tuple(
            call
            if isinstance(call.arguments, Mapping)
            else replace(call, arguments=MappingProxyType({}))
            for call in assigned
        )
        self._labels = tuple(
            mutation_target(c)[1] if c.name in self._known else "?" for c in self._calls
        )
        self._index = 0
        self._transcript.append(Message("assistant", "", tool_calls=self._calls))
        return tuple(assigned)

    @property
    def current(self) -> ToolCall:
        return self._calls[self._index]

    @property
    def remaining(self) -> tuple[str, ...]:
        return self._labels[self._index :]

    def announce(self) -> None:
        """Publish only registered names, after the engine has reserved the budget."""
        events = self._events
        if len(self._calls) > 1 and events and (events.on_plan or events.on_plan_done):
            self._plan = ["skipped"] * len(self._calls)
            if events.on_plan:
                events.on_plan(tuple(c.name if c.name in self._known else "?" for c in self._calls))

    def started(self) -> None:
        if self._plan:
            self._plan[self._index] = "unconfirmed"

    def verified(self) -> None:
        self._verified = True
        if self._plan:
            self._plan[self._index] = "done"

    def _append(self, content: str, error: bool) -> None:
        call = self.current
        assert call.call_id is not None
        self._transcript.append(
            Message("tool", content, tool_call_id=call.call_id, tool_name=call.name, error=error)
        )
        self._index += 1
        self._verified = False

    def reply(self, content: str, error: bool) -> None:
        if self._plan and self._plan[self._index] == "unconfirmed":
            self._plan[self._index] = "failed" if error else "done"
        self._append(content, error)

    def close(self) -> tuple[str, ...]:
        """Fill pending replies without changing unconfirmed or skipped plan steps."""
        if self._verified:
            self._append("Запись проверена и выполнена.", False)
        pending = self.remaining
        while self._index < len(self._calls):
            self._append("Прервано.", True)
        if self._plan:
            outcomes = tuple(self._plan)
            self._plan.clear()
            if self._events and self._events.on_plan_done:
                self._events.on_plan_done(outcomes)
        return pending
