"""Bind profile permissions, memory and current task evidence to one session."""

from collections.abc import Sequence

from .config import Profile
from .conversation import Archive, History
from .hooks import Hook, Hooks, TaskContext
from .memory import Memory, MemoryErrorLocal
from .observability import LOG
from .policies import ApprovalHook, DateHook, Isolation, MemoryHook, SkillHook, Telemetry, WebPolicy
from .providers import Observation, Request, Turn
from .skills import Skills
from .tools import Registry, Tool, ToolCall, ToolSpec
from .web import Web


class Session:
    def __init__(
        self,
        profile: Profile,
        registry: Registry,
        *,
        web: Web | None = None,
        memory: Memory | None = None,
        archive: Archive | None = None,
        skills: Skills | None = None,
        hooks: Sequence[Hook] = (),
    ) -> None:
        self._profile = profile
        self._registry = registry
        self._tools = registry.allowed(profile.tools)
        self._history = History(profile.limits)
        self.archive = archive
        self.web = web
        self.memory = memory
        self.skills = skills
        if profile.confirm_tools - profile.tools:
            raise ValueError("Unknown tool for approval")
        features: list[Hook] = []
        if profile.provider == "nvidia":
            features.append(DateHook())
        if skills:
            features.append(SkillHook(skills))
        if memory:
            features.append(MemoryHook(memory))
        if web and memory:
            features.append(Isolation())
        if web:
            features.append(WebPolicy(web, profile.limits))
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

    def reset(self, *, private: bool = False) -> None:
        if self.memory:
            self.memory.reload()
        self._history = History(self.profile.limits)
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
        if not self.archive:
            return None
        if cmd == "/sessions":
            return self.archive.listing()
        if cmd == "/private":
            self.reset(private=True)
            return "Новый диалог без записи истории на диск. Сообщения по-прежнему получает модель."
        if cmd == "/resume":
            if self.memory:
                self.memory.reload()
            self._history = self.archive.resume(arg, self.profile.limits)
            self.hooks.on_session_reset()
            last = self.archive.turns[-1]
            return (
                f"Восстановлен диалог {self.archive.id} · пар: {len(self.archive.turns)}\n"
                f"Вы: {last.question}\nАссистент: {last.answer}"
            )
        return None

    def begin(self, question: str) -> ToolCall | None:
        return self.hooks.on_task_start(TaskContext(question))

    def local(self, line: str) -> str | None:
        """Handle explicit local actions without sending a prompt to a provider."""
        command, _, arg = line.strip().partition(" ")
        cmd = command.casefold()
        if self.skills and cmd in {"/skills", "/skill"}:
            return self.skills.command(cmd, arg.strip())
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
            length = len(self.memory.context()) if self.memory else 0
            info = (
                f"Диалогов: {self.history_size}/{self.profile.limits.history_turns}"
                f" · память: {length} симв. · инструментов: {len(self.tools)}"
            )
            if limit := self.profile.limits.history_chars:
                info += (
                    f"\nИстория: {self._history.size()}/{limit} симв."
                    f" · сжато пар: {self._history.compacted}"
                )
            if self.archive:
                name = self.archive.id or "новая"
                info += "\nСессия: " + (name if self.archive.enabled else "без записи")
            if self.skills:
                info += "\nНавыки: " + self.skills.mode
                if self.skills.selected and self.skills.mode == "auto":
                    info += " · последний выбор: " + self.skills.selected.name
            return info
        if cmd == "/sources" and self.web:
            return self.web.links() or "В последнем ответе нет веб-источников."
        if self.memory:
            try:
                answer = self.memory.command(line)
                if cmd in ("/forget", "/edit") and answer:
                    self._history = History(self.profile.limits)
                    if self.archive:
                        self.archive.reset(private=not self.archive.enabled)
                return answer
            except (OSError, UnicodeError) as exc:
                LOG.error("memory_io_failed")
                raise MemoryErrorLocal("Проверьте файлы памяти и права доступа.") from exc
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
        )
        return self.hooks.before_model(ctx, request)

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
