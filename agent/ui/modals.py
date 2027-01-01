"""Modal data lives only for the current choice or approval."""

import hashlib
import json
import threading
from dataclasses import dataclass, field

from prompt_toolkit.formatted_text import FormattedText

from ..config import load_models, load_registry
from ..guard import Deny, approval_answer
from ..harness import Session
from ..observability import safe
from ..tools import IMAGE_TOOLS, ToolCall
from .theme import clip


def _clip_line(line: str, limit: int = 120) -> tuple[str, bool]:
    if len(line) <= limit:
        return line, False
    return f"{line[:limit]}… (+{len(line) - limit} симв.)", True


def _payload_digest(call: ToolCall) -> str:
    encoded = json.dumps(
        dict(call.arguments), ensure_ascii=False, sort_keys=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:8]


def format_approval_preview(
    call: ToolCall,
    *,
    detail: str = "",
    full: bool = False,
    full_hint: str = "введите «полный» / «п»",
) -> FormattedText:
    """Build a human-readable, safe preview for tool confirmation prompts."""
    args = call.arguments
    name = call.name
    frags: list[tuple[str, str]] = [("bold #e0af68", f"  Подтверждение · {name}")]
    truncated = False

    if name in IMAGE_TOOLS:
        path = safe(str(args.get("path", "")))
        frags.append(("bold", f"\n  Новый PNG · {path}"))
        if name == "image_generate":
            registry = load_registry()
            provider = str(args.get("provider") or registry.defaults.image_model)
            img = registry.image_models.get(provider)
            model = img.name if img else "неизвестно"
            frags.append(
                ("bold #e0af68", f"\n  Запрос во внешний сервис · {safe(provider)} · {model}")
            )
            frags.append(("", "\n  Расход квоты. Будет отправлен весь следующий текст."))
            frags.append(("", "\n  " + safe(str(args.get("prompt", "")))))
            return FormattedText(frags)
        value = safe(str(args.get("spec", "")))
        shown, clipped = (value, False) if full else _clip_line(value, 300)
        frags.append(("", f"\n  Локальная отрисовка · {shown}"))
        if clipped:
            frags.append(("italic", f"\n  sha256:{_payload_digest(call)} · {full_hint}"))
        return FormattedText(frags)

    if name == "file_patch":
        path = safe(str(args.get("path", "")))
        old_lines = safe(str(args.get("old_text", ""))).splitlines()
        new_lines = safe(str(args.get("new_text", ""))).splitlines()
        frags.append(("bold", f"  {path}"))
        shown_old = old_lines if full else old_lines[:8]
        for line in shown_old:
            shown, clipped = (line, False) if full else _clip_line(line)
            truncated = truncated or clipped
            frags.append(("", "\n"))
            frags.append(("#f7768e", f"    - {shown}"))
        if not full and len(old_lines) > 8:
            truncated = True
            frags.append(("#6f8b99", f"\n    … (+{len(old_lines) - 8} уд. строк)"))
        shown_new = new_lines if full else new_lines[:8]
        for line in shown_new:
            shown, clipped = (line, False) if full else _clip_line(line)
            truncated = truncated or clipped
            frags.append(("", "\n"))
            frags.append(("#9ece6a", f"    + {shown}"))
        if not full and len(new_lines) > 8:
            truncated = True
            frags.append(("#6f8b99", f"\n    … (+{len(new_lines) - 8} доб. строк)"))
        if truncated:
            frags.append(
                (
                    "italic #6f8b99",
                    f"\n    (фрагмент · sha256:{_payload_digest(call)} · {full_hint})",
                )
            )
        return FormattedText(frags)

    if name == "file_write":
        path = safe(str(args.get("path", "")))
        mode = safe(str(args.get("mode", "create")))
        mode_ru = {"create": "создать", "overwrite": "перезаписать", "append": "дополнить"}.get(
            mode, mode
        )
        content = safe(str(args.get("content", "")))
        lines = content.splitlines()
        size = len(content.encode("utf-8"))
        frags.append(("bold", f"  {path}"))
        if path.strip().casefold().endswith(".docx"):
            frags.append(("bold", "  DOCX · только создание · # заголовки · исходный текст"))
        frags.append(("#6f8b99", f"  ({mode_ru} · {size} B · строк: {len(lines)})"))
        shown_lines = lines if full else lines[:8]
        for line in shown_lines:
            shown, clipped = (line, False) if full else _clip_line(line)
            truncated = truncated or clipped
            frags.append(("", "\n"))
            frags.append(("#3b5563", "    │ "))
            frags.append(("#b1d6d4", shown))
        if not full and len(lines) > 8:
            truncated = True
            frags.append(("#6f8b99", f"\n    … (+{len(lines) - 8} строк)"))
        if truncated:
            frags.append(
                (
                    "italic #6f8b99",
                    f"\n    (фрагмент · sha256:{_payload_digest(call)} · {full_hint})",
                )
            )
        return FormattedText(frags)

    if name == "table_write":
        path = safe(str(args.get("path", "")))
        mode = safe(str(args.get("mode", "create")))
        mode_ru = {"create": "создать", "overwrite": "перезаписать", "append": "дополнить"}.get(
            mode, mode
        )
        raw_data = safe(str(args.get("data", "")))
        lines = raw_data.splitlines()
        frags.append(("bold", f"  {path}"))
        frags.append(("#6f8b99", f"  ({mode_ru} · {len(raw_data.encode('utf-8'))} B)"))
        shown_lines = lines if full else lines[:6]
        for line in shown_lines:
            shown, clipped = (line, False) if full else _clip_line(line)
            truncated = truncated or clipped
            frags.append(("", "\n"))
            frags.append(("#3b5563", "    │ "))
            frags.append(("#b1d6d4", shown))
        if not full and len(lines) > 6:
            truncated = True
            frags.append(("#6f8b99", f"\n    … (+{len(lines) - 6} строк)"))
        if truncated:
            frags.append(
                (
                    "italic #6f8b99",
                    f"\n    (фрагмент · sha256:{_payload_digest(call)} · {full_hint})",
                )
            )
        return FormattedText(frags)

    if name == "task_delete":
        task_id = safe(str(args.get("task_id", "")))
        frags.append(("bold", f"  {task_id}"))
        detail = call.approval_detail or detail
        if detail:
            frags.append(("", f"  «{safe(detail)}»"))
        return FormattedText(frags)

    if name == "web_search":
        query = safe(str(args.get("query", "")))
        frags.append(("", f"  «{query}»"))
        return FormattedText(frags)

    if name == "web_extract":
        source = safe(str(args.get("source", "")))
        frags.append(("", f"  {source}"))
        return FormattedText(frags)

    parts: list[str] = []
    for k, v in args.items():
        raw_v = safe(str(v))
        shown, clipped = (raw_v, False) if full else _clip_line(raw_v, 100)
        truncated = truncated or clipped
        parts.append(f"{k}={shown}")
    summary = ", ".join(parts)
    if not full and len(summary) > 300:
        truncated = True
        summary = f"{summary[:300]}… (+{len(summary) - 300} симв.)"
    if summary:
        frags.append(("", f"  {summary}"))
    if truncated:
        frags.append(
            (
                "italic #6f8b99",
                f"\n    (фрагмент · sha256:{_payload_digest(call)} · {full_hint})",
            )
        )
    return FormattedText(frags)


@dataclass
class Dialog:
    title: str
    options: list[tuple[str, str]] = field(default_factory=list)
    call: ToolCall | None = None
    index: int = 0
    full: bool = False
    warning: str = ""
    result: bool | Deny | str | None = None
    done: threading.Event = field(default_factory=threading.Event)

    @property
    def web(self) -> bool:
        return bool(self.call and self.call.name in {"web_search", "web_extract"})

    @classmethod
    def approval(cls, call: ToolCall) -> "Dialog":
        if call.name in {"file_write", "table_write"}:
            mode = str(call.arguments.get("mode", "create"))
            verb = {"create": "Создать", "overwrite": "Перезаписать", "append": "Дополнить"}
            title = f"{verb.get(mode, 'Сохранить')} файл?"
        elif call.name == "file_patch":
            title = "Сохранить изменения?"
        elif call.name in {"web_search", "web_extract"}:
            title = "Разрешить веб-вызов?"
        else:
            title = "Разрешить действие?"
        return cls(title, call=call)

    def choices(self) -> list[tuple[str, str, bool | Deny | str]]:
        if not self.call:
            return []
        if self.web:
            return [
                ("1. Да, разрешить этот вызов", "y/д", True),
                ("2. Разрешить веб на эту сессию", "s/с", "session"),
                ("3. Нет, отклонить", "n/н", Deny()),
            ]
        if self.call.name in {"file_write", "file_patch", "table_write"}:
            return [
                ("1. Сохранить", "д/y", True),
                ("2. Отказаться", "н/n", Deny()),
            ]
        return [
            ("1. Да, разрешить действие", "y/д", True),
            ("2. Нет, отклонить", "n/н", Deny()),
        ]

    @property
    def hints(self) -> list[tuple[str, str]]:
        pairs = [
            ("↑↓", "Выбор"),
            ("Enter", "Подтвердить" if self.call else "Открыть"),
            ("Esc", "Отмена"),
        ]
        if self.call and not self.full:
            pairs.append(("П", "Весь текст"))
        pairs.append(("PgUp/PgDn", "Прокрутка"))
        return pairs

    def choice_lines(self, width: int = 96) -> FormattedText:
        items = self.choices()
        lines = FormattedText()
        for i, (label, keys, _) in enumerate(items):
            if i:
                lines.append(("", "\n"))
            prefix = " ❯ " if i == self.index else "   "
            style = "class:selected" if i == self.index else ""
            shown = clip(f"{label}  [{keys}]", max(12, width - 3))
            lines.append((style, prefix + shown))
        return lines

    def preview(self, width: int = 96) -> FormattedText:
        if self.call:
            return format_approval_preview(
                self.call, full=self.full, full_hint="f/п — полный текст"
            )
        lines = FormattedText()
        for i, (label, _) in enumerate(self.options):
            if i:
                lines.append(("", "\n"))
            lines.append(
                (
                    "class:selected" if i == self.index else "",
                    (" ❯ " if i == self.index else "   ") + clip(safe(label), width - 3),
                )
            )
        return lines

    def key(self, key: str) -> bool:
        """Return True only for an explicit decision or dismissal."""
        if key == "escape":
            self.result = Deny() if self.call else None
            return True
        if self.options:
            if key in ("up", "down"):
                self.index = (self.index + (1 if key == "down" else -1)) % len(self.options)
            elif key == "enter":
                self.result = self.options[self.index][1]
                return True
            return False
        items = self.choices()
        if key in ("up", "down") and items:
            self.index = (self.index + (1 if key == "down" else -1)) % len(items)
            self.warning = ""
            return False
        if key == "enter" and items:
            self.result = items[self.index][2]
            return True
        if key.isdigit() and 1 <= int(key) <= len(items):
            self.result = items[int(key) - 1][2]
            return True
        key = key.casefold()
        if key in {"f", "п"}:
            self.full = True
            self.warning = ""
            return False
        if self.web and key in {"s", "с"}:
            self.result = "session"
            return True
        verdict = approval_answer(key)
        if verdict is not None:
            self.result = verdict
            return True
        self.warning = "Ответ не распознан. Выберите вариант ещё раз."
        return False


def picker(session: Session, command: str) -> Dialog | None:
    if command == "/model" and session.profile.provider != "demo":
        models = load_models()
        options = [
            (f"{name}  ·  {preset.model.name}", f"/model {name}")
            for name, preset in models.items()
            if preset.provider != "demo"
        ]
        selected = next(
            (
                i
                for i, (_, value) in enumerate(options)
                if value == f"/model {session.profile.model_key}"
            ),
            0,
        )
        return Dialog("Модель", options, index=selected) if options else None
    if command == "/resume" and session.archive:
        options = [
            (line, f"/resume {line.split()[-1]}")
            for line in session.archive.listing().splitlines()
            if line.startswith(("* ", "  "))
        ]
        return Dialog("Диалоги", options) if options else None
    if command == "/skills" and session.skills:
        session.skills.reload()
        options = [
            ("auto  ·  выбирать автоматически", "/skill auto"),
            ("off  ·  выключить", "/skill off"),
        ]
        options.extend(
            (f"{s.name}  ·  {s.description}", f"/skill {s.name}")
            for s in session.skills.entries.values()
        )
        return Dialog("Навыки", options)
    return None
