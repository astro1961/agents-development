"""Session-local agent execution checklist (separate from persistent personal /tasks)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from .observability import LOG, safe
from .tools import ActionError, Arguments, Parameter, Tool, ToolSpec, text_arg

PlanStatus = Literal["pending", "in_progress", "done", "skipped"]
_VALID_STATUSES: frozenset[str] = frozenset({"pending", "in_progress", "done", "skipped"})
_STATUS_ALIASES: dict[str, PlanStatus] = {
    "pending": "pending",
    "todo": "pending",
    "open": "pending",
    "in_progress": "in_progress",
    "active": "in_progress",
    "doing": "in_progress",
    "wip": "in_progress",
    "done": "done",
    "completed": "done",
    "finished": "done",
    "skipped": "skipped",
    "cancelled": "skipped",
    "canceled": "skipped",
}
_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s+|\d+[.)]\s+)?"
    r"(?:\[(?P<box>[ xX*~>•✓\-–])\]\s*|(?P<word>[a-zA-Z_]+):\s*)?"
    r"(?P<title>.+?)\s*$"
)
_MAX_STEPS = 10
_MAX_TITLE = 120


@dataclass(frozen=True)
class PlanStep:
    title: str
    status: PlanStatus = "pending"


def _normalize_status(raw: object) -> PlanStatus | None:
    if not isinstance(raw, str):
        return None
    return _STATUS_ALIASES.get(raw.strip().casefold())


def _title(value: object) -> str:
    if not isinstance(value, str) or len(value.splitlines()) != 1:
        raise ValueError("invalid_title")
    title = safe(value).strip()
    if not title:
        raise ValueError("invalid_title")
    return title[:_MAX_TITLE]


def _parse_steps(raw: str) -> tuple[PlanStep, ...]:
    text = raw.strip()
    if not text or text.startswith("{"):
        raise ValueError("invalid_plan")
    parsed: list[PlanStep] = []
    is_checklist_box = bool(re.match(r"^\[[ xX*~>•✓\-–]\]\s+", text))
    if text.startswith("[") and not is_checklist_box:
        try:
            data = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise ValueError("invalid_json") from exc
        if not isinstance(data, list):
            raise ValueError("invalid_json")
        for entry in data:
            if isinstance(entry, str):
                parsed.append(PlanStep(_title(entry)))
                continue
            if not isinstance(entry, dict):
                raise ValueError("invalid_item")
            title = _title(entry.get("title", entry.get("step")))
            status = _normalize_status(entry.get("status", "pending"))
            if status is None:
                raise ValueError("invalid_item")
            parsed.append(PlanStep(title, status))
    else:
        for line in text.splitlines():
            clean = line.strip()
            if not clean:
                continue
            match = _LINE_RE.match(clean)
            if not match:
                continue
            title = _title(match.group("title"))
            box = match.group("box")
            word = match.group("word")
            line_status: PlanStatus = "pending"
            if box is not None:
                if box in {"x", "X", "✓"}:
                    line_status = "done"
                elif box in {"*", "~", ">", "•"}:
                    line_status = "in_progress"
                elif box in {"-", "–"}:
                    line_status = "skipped"
            elif word is not None:
                mapped = _normalize_status(word)
                if mapped is not None:
                    line_status = mapped
                else:
                    title = safe(f"{word}: {title}").strip()[:_MAX_TITLE]
            parsed.append(PlanStep(title, line_status))
    if not parsed:
        raise ValueError("empty")
    if len(parsed) > _MAX_STEPS:
        raise ValueError("too_many")
    return tuple(parsed)


class WorkPlan:
    """In-memory step checklist for decomposing multi-step work during a session."""

    def __init__(self) -> None:
        self.steps: tuple[PlanStep, ...] = ()

    def reset(self) -> None:
        self.steps = ()

    def items(self) -> tuple[tuple[str, str], ...]:
        return tuple((step.status, step.title) for step in self.steps)

    def render(self) -> str:
        if not self.steps:
            return "План работы пуст."
        done = sum(step.status == "done" for step in self.steps)
        marks = {"done": "✓", "in_progress": "●", "pending": "○", "skipped": "–"}
        lines = [f"План работы ({done}/{len(self.steps)} выполнено):"]
        for step in self.steps:
            lines.append(f"  {marks[step.status]} {step.title}")
        return "\n".join(lines)

    def command(self, line: str) -> str | None:
        parts = line.strip().split(None, 1)
        cmd = parts[0].casefold() if parts else ""
        if cmd != "/plan":
            return None
        arg = parts[1].strip().casefold() if len(parts) > 1 else ""
        if arg in {"clear", "reset", "очистить"}:
            self.reset()
            return "План работы очищен."
        return self.render()

    def tool_update(self, args: Arguments, timeout: float) -> str:
        raw = text_arg(args, "steps")
        try:
            self.steps = _parse_steps(raw)
        except ValueError as exc:
            code = str(exc)
            if code == "too_many":
                return ActionError(f"План ограничен {_MAX_STEPS} шагами. Укрупните шаги.")
            return ActionError(
                'Не удалось разобрать steps. Передайте JSON [{"title":"...",'
                '"status":"pending|in_progress|done|skipped"}] '
                "или список строк вида [x] / [*] / [ ]."
            )
        LOG.info("plan_updated", extra={"rows": len(self.steps)})
        return self.render()

    def tools(self) -> tuple[Tool, ...]:
        return (
            Tool(
                ToolSpec(
                    "plan_update",
                    "Обновить живой чеклист шагов выполнения текущей сложной задачи (3+ шагов) "
                    "в панели инспектора. Передавайте полный актуальный список шагов. "
                    "Не использовать для личных дел пользователя (/tasks).",
                    {
                        "steps": Parameter(
                            description=(
                                'JSON-массив [{"title":"...",'
                                '"status":"pending|in_progress|done|skipped"}] '
                                "или чеклист ([x] готово, [*] в работе, [ ] ожидает), "
                                "до 10 шагов"
                            )
                        )
                    },
                    mutating=False,
                    reads_private=False,
                    sends_external=False,
                    untrusted_output=False,
                    domain="plan",
                ),
                self.tool_update,
            ),
        )
