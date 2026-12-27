"""Bind profile permissions, memory and current task evidence to one session."""

import os
from collections.abc import Mapping, Sequence

from .capabilities import Capability
from .config import Profile
from .conversation import Archive, History
from .hooks import Hook, Hooks, TaskContext
from .observability import LOG
from .policies import ApprovalHook, DateHook, Telemetry
from .providers import Observation, Request, Turn
from .storage import MemoryErrorLocal
from .tools import Registry, Tool, ToolCall, ToolSpec
from .trace import TraceHook


class Session:
    def __init__(
        self,
        profile: Profile,
        registry: Registry,
        *,
        capabilities: Mapping[str, Capability] | None = None,
        archive: Archive | None = None,
        hooks: Sequence[Hook] = (),
    ) -> None:
        self._profile = profile
        self._registry = registry
        self._tools = registry.allowed(profile.tools)
        self._history = History(profile.limits)
        self.last_context_chars = 0
        self.archive = archive
        self.capabilities = dict(capabilities or {})
        # Preserve the Python accessors used by clients of the original three toolsets.
        self.web = getattr(self.capabilities.get("web"), "web", None)
        self.memory = getattr(self.capabilities.get("memory"), "memory", None)
        self.skills = getattr(self.capabilities.get("skills"), "skills", None)
        if profile.confirm_tools - profile.tools:
            raise ValueError("Unknown tool for approval")
        features: list[Hook] = []
        if os.environ.get("AGENT_TRACE") == "1":
            features.append(TraceHook(profile.profile_id, self.tools))
        if profile.provider != "demo":
            features.append(DateHook())
        for capability in self.capabilities.values():
            features.extend(capability.hooks())
        if profile.confirm_tools:
            features.append(ApprovalHook(profile.confirm_tools))
        self.hooks = Hooks((*features, *hooks, Telemetry()))

    @property
    def profile(self) -> Profile:
        return self._profile

    @property
    def tools(self) -> tuple[ToolSpec, ...]:
        return self._tools

    @property
    def history_size(self) -> int:
        return len(self._history.recent)

    def forget_context(self, text: str) -> None:
        def related(turn: Turn) -> bool:
            return any(text.casefold() in s.casefold() for s in (turn.question, turn.answer))

        history = self._history
        if not history.notes and not any(map(related, history.recent)):
            return
        recent = [t for t in history.recent if not related(t)]
        self.clear_history()
        self._history.recent = recent
        if self.archive and self.archive.enabled and recent:
            self.archive.turns = recent[:-1]
            self.archive.save(recent[-1])

    def clear_history(self) -> None:
        self._history = History(self.profile.limits)
        self.last_context_chars = 0
        if self.archive:
            self.archive.reset(private=not self.archive.enabled)

    def reset(self, *, private: bool = False) -> None:
        for capability in self.capabilities.values():
            capability.reset()
        self._history = History(self.profile.limits)
        self.last_context_chars = 0
        if self.archive:
            self.archive.reset(private=private)
        self.hooks.on_session_reset()

    def _dialogue(self, cmd: str, arg: str) -> str | None:
        if cmd == "/compact" and self.profile.limits.history_chars:
            if self.history_size < 2:
                return "Нужны хотя бы две свежие пары реплик."
            self._history.compact()
            if self.archive:
                self.archive.save()
            LOG.info("history_compacted", extra={"rows": self._history.compacted})
            return "Выдержки из диалога\n" + "\n".join(self._history.notes)
        if cmd == "/recall":
            if not self.profile.sessions:
                return "В этом профиле архив диалогов отключён."
            archive = self.archive or Archive(self.profile.profile_id)
            return archive.search(arg)
        if not self.archive:
            return None
        if cmd == "/sessions":
            return self.archive.listing()
        if cmd == "/private":
            self.reset(private=True)
            return "Новый диалог без записи истории на диск. Сообщения по-прежнему получает модель."
        if cmd == "/resume":
            for capability in self.capabilities.values():
                capability.reset()
            self._history = self.archive.resume(arg, self.profile.limits)
            self.last_context_chars = 0
            self.hooks.on_session_reset()
            last = self.archive.turns[-1]
            return (
                f"Восстановлен диалог {self.archive.id} · пар: {len(self.archive.turns)}\n"
                f"Вы: {last.question}\nАссистент: {last.answer}"
            )
        return None

    def begin(self, question: str) -> ToolCall | None:
        return self.hooks.on_task_start(TaskContext(question))

    def allows_task_command(self, line: str) -> bool:
        text = line.strip()
        return any(
            text.startswith(cmd + " ") and bool(text[len(cmd) :].strip())
            for cap in self.capabilities.values()
            for cmd in cap.task_commands
        )

    def rejected_command(self, line: str) -> str | None:
        text = line.strip()
        if not text:
            return None
        head = text.partition(" ")[0].casefold().rstrip(":,")
        if text.startswith("/"):
            if self.allows_task_command(text):
                return None
            return "Команда недоступна в этом профиле и не передана модели."
        if head == "запомни":
            return "Память отключена в этом профиле. Запись не отправлена модели."
        return None

    def local(self, line: str) -> str | None:
        """Handle explicit local actions without sending a prompt to a provider."""
        command, _, arg = line.strip().partition(" ")
        cmd = command.casefold()
        try:
            if (result := self._dialogue(cmd, arg.strip())) is not None:
                return result
        except (OSError, UnicodeError) as exc:
            LOG.error("archive_io_failed")
            raise MemoryErrorLocal("Проверьте файлы диалогов и права доступа.") from exc
        if cmd == "/hooks":
            return "Хуки профиля · " + ", ".join(type(h).__name__ for h in self.hooks.entries)
        if cmd == "/profile":
            return f"{self.profile.profile_id} · {self.profile.provider} · " + (
                ", ".join(self.profile.toolsets) or "отдельные инструменты"
            )
        if cmd == "/context":
            info = (
                f"Диалогов: {self.history_size}/{self.profile.limits.history_turns}"
                f" · инструментов: {len(self.tools)}"
                f"\nПоследний запрос: {self.last_context_chars}/"
                f"{self.profile.limits.context_chars} симв."
            )
            if limit := self.profile.limits.history_chars:
                info += (
                    f"\nИстория: {self._history.size()}/{limit} симв."
                    f" · сжато пар: {self._history.compacted}"
                )
            if self.archive:
                name = self.archive.id or "новая"
                info += "\nСессия: " + (name if self.archive.enabled else "без записи")
            for cap in self.capabilities.values():
                if detail := cap.context():
                    info += "\n" + detail
            return info
        try:
            for cap in self.capabilities.values():
                if (result := cap.local(self, line.strip())) is not None:
                    return result
        except (OSError, UnicodeError) as exc:
            LOG.error("capability_io_failed")
            raise MemoryErrorLocal("Проверьте файлы профиля и права доступа.") from exc
        return None

    def request(
        self, question: str | TaskContext, observations: tuple[Observation, ...] = ()
    ) -> Request:
        ctx = (
            question
            if isinstance(question, TaskContext)
            else TaskContext(question, observations=observations)
        )
        request = Request(
            self.profile.instructions,
            self._history.turns(),
            ctx.question,
            () if ctx.final_only else tuple(t for t in self.tools if t.name not in ctx.declined),
            ctx.observations,
            final_only=ctx.final_only,
            model=self.profile.model,
            demo_query=next(
                (cap.demo_query for cap in self.capabilities.values() if cap.demo_query), None
            ),
        )
        ready = self.hooks.before_model(ctx, request)
        fitted, self.last_context_chars = ready.fit_context(self.profile.limits.context_chars)
        if len(fitted.history) < len(ready.history):
            LOG.info("context_trimmed", extra={"rows": len(ready.history) - len(fitted.history)})
        return fitted

    def authorize(self, name: str) -> None:
        self._registry.authorize(name, self.profile.tools)

    def resolve(self, call: ToolCall) -> Tool:
        return self._registry.resolve(call, self.profile.tools)

    def remember(self, question: str, answer: str) -> None:
        turn = Turn(question, answer)
        previous = self._history.compacted
        self._history.add(turn)
        if self._history.compacted != previous:
            LOG.info("history_compacted", extra={"rows": self._history.compacted})
        if self.archive:
            self.archive.save(turn)
