"""Bind profile permissions, capabilities, and unified Transcript to one session."""

from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import replace

from .capabilities import Capability
from .checkpoint import Checkpoint
from .config import Model, Profile
from .conversation import Archive, Transcript
from .graphics import has_magick
from .guard import PermissionGate, build_system_prompt
from .image_generation import resolve_for_profile
from .observability import LOG
from .providers import Answer, Message, Request, Turn
from .storage import MemoryErrorLocal
from .tools import Registry, Tool, ToolCall, ToolSpec


class Session:
    def __init__(
        self,
        profile: Profile,
        registry: Registry,
        *,
        capabilities: Mapping[str, Capability] | None = None,
        archive: Archive | None = None,
    ) -> None:
        self._profile = profile
        self._registry = registry
        self._tools = registry.allowed(profile.tools)
        self.transcript = Transcript(profile.limits)
        self.last_local_usage: tuple[int, int] | None = None
        self.last_context_chars = 0
        self._context_details = ""
        self.last_prompt_tokens: int | None = None
        self.archive = archive
        self.checkpoint: Checkpoint | None = None
        self.capabilities = dict(capabilities or {})
        self.web = getattr(self.capabilities.get("web"), "web", None)
        self.memory = getattr(self.capabilities.get("memory"), "memory", None)
        self.skills = getattr(self.capabilities.get("skills"), "skills", None)
        if profile.confirm_tools - profile.tools:
            raise ValueError("Unknown tool for approval")
        self.guard = PermissionGate(self._tools, profile.confirm_tools)

    @property
    def profile(self) -> Profile:
        return self._profile

    def set_model(self, provider: str, model: Model, model_key: str = "") -> None:
        if provider not in {"openai_chat", "openai_compatible"}:
            raise ValueError("Unsupported provider")
        self.last_local_usage = None
        self.last_context_chars = 0
        self._profile = self._profile.with_model(provider, model, model_key)
        self.sync_image_tool()

    def sync_image_tool(self) -> None:
        cap = self.capabilities.get("graphics")
        graphics = getattr(cap, "graphics", None)
        if graphics is None:
            return
        resolved = (
            resolve_for_profile(self._profile.profile_id, self._profile.model_key)
            if has_magick()
            else None
        )
        enabled = resolved is not None
        if graphics.image_enabled == enabled and graphics.image_model == resolved:
            return
        graphics.image_enabled = enabled
        graphics.image_model = resolved
        tools: list[Tool] = []
        for item in self.capabilities.values():
            tools.extend(item.tools())
        allowed = set(self._profile.tools)
        if enabled:
            allowed.add("image_generate")
        else:
            allowed.discard("image_generate")
        confirm = self._profile.confirm_tools & allowed
        self._profile = replace(self._profile, tools=frozenset(allowed), confirm_tools=confirm)
        self._registry = Registry(*tools)
        self._tools = self._registry.allowed(self._profile.tools)
        self.guard.update_tools(self._tools, self._profile.confirm_tools)

    @property
    def tools(self) -> tuple[ToolSpec, ...]:
        return self._tools

    @property
    def history_size(self) -> int:
        return self.transcript.turn_count

    @property
    def demo_query(self) -> Callable[[str], Answer | ToolCall] | None:
        return next((cap.demo_query for cap in self.capabilities.values() if cap.demo_query), None)

    def record_request(self, request: Request, size: int) -> None:
        """Retain counts for the actual provider request without retaining its data."""
        instructions = len(request.instructions)
        schemas = sum(t.context_chars for t in request.tools)
        results = sum(len(m.content) for m in request.messages if m.role == "tool")
        self.last_context_chars = size
        self.last_prompt_tokens = None
        self._context_details = (
            f"Инструкции {instructions} · схемы {schemas} · "
            f"сообщения {size - instructions - schemas}"
            f" (из них результаты инструментов {results})"
        )

    def context_fill_ratio(self) -> float:
        return self.last_context_chars / self.profile.limits.context_chars

    def history_fill_ratio(self) -> float | None:
        limit = self.profile.limits.history_chars
        return self.transcript.size() / limit if limit else None

    def begin_task(self, question: str) -> None:
        if self.web is not None:
            self.web.begin(question)
        if self.memory is not None:
            self.memory.refresh()
            self.memory.question = question
            self.memory.pending = None
        if self.skills is not None:
            self.skills.begin()
        self.guard.begin_task(has_user_memory=bool(self.memory and self.memory.has_user_data()))
        if self.profile.model.ollama:
            self.guard.mark_private()

    def active_tools(self) -> tuple[ToolSpec, ...]:
        out: list[ToolSpec] = []
        for spec in self._tools:
            if not self.guard.permits_tool(spec.name):
                continue
            if spec.name == "skill_load" and self.skills is not None:
                if not (self.skills.can_load or self.skills.can_load_ref):
                    continue
            if spec.name == "web_search" and self.web is not None and self.web.searches >= 2:
                continue
            if spec.name == "web_extract" and self.web is not None and self.web.extracts >= 2:
                continue
            if spec.name == "image_generate" and (
                not has_magick()
                or resolve_for_profile(self._profile.profile_id, self._profile.model_key) is None
            ):
                continue
            out.append(spec)
        return tuple(out)

    def system_prompt(self, *, final_only: bool = False) -> str:
        return build_system_prompt(self, final_only=final_only)

    def request(self, question: str | None = None, *, final_only: bool = False) -> Request:
        msgs = self.transcript.to_messages()
        if question is not None:
            msgs = (*msgs, Message("user", question))
        return Request(
            instructions=self.system_prompt(final_only=final_only),
            messages=msgs,
            tools=() if final_only else self.active_tools(),
            final_only=final_only,
            model=self.profile.model,
            demo_query=self.demo_query,
        )

    def compact_source(self) -> str:
        if not self.profile.limits.history_chars or self.history_size < 2:
            return ""
        return self.transcript.compact_source()

    def apply_compact_summary(self, summary: str) -> str:
        self.transcript.compact_with_summary(summary)
        if self.archive:
            self.archive.save()
        LOG.info("history_compacted", extra={"rows": self.transcript.compacted})
        return "Сжатая сводка диалога\n" + "\n".join(self.transcript.notes)

    def forget_context(self, text: str) -> None:
        changed = self.transcript.forget(text)
        if self.archive and self.archive.enabled:
            needle = text.casefold()
            kept = [
                t
                for t in self.archive.turns
                if needle not in t.question.casefold() and needle not in t.answer.casefold()
            ]
            if len(kept) != len(self.archive.turns):
                self.archive.rewrite(kept)
                self.checkpoint = self.archive.pending
                changed = True
        if changed:
            self.last_context_chars = 0

    def clear_history(self) -> None:
        self.checkpoint = None
        self.transcript = Transcript(self.profile.limits)
        self.last_context_chars = 0
        self.last_local_usage = None
        if self.archive:
            self.archive.reset(private=not self.archive.enabled)

    def reset(self, *, private: bool = False) -> None:
        self.checkpoint = None
        for capability in self.capabilities.values():
            capability.reset()
        self.transcript = Transcript(self.profile.limits)
        self.last_context_chars = 0
        self.last_local_usage = None
        if self.archive:
            self.archive.reset(private=private)
        if self.skills is not None:
            self.skills.reset()
        self.guard.reset()

    def _dialogue(self, cmd: str, arg: str) -> str | None:
        if cmd == "/compact" and self.profile.limits.history_chars:
            if self.history_size < 2:
                return "Нужны хотя бы две свежие пары реплик."
            self.transcript.compact()
            if self.archive:
                self.archive.save()
            LOG.info("history_compacted", extra={"rows": self.transcript.compacted})
            return "Выдержки из диалога\n" + "\n".join(self.transcript.notes)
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
            # Validate before discarding the current transcript or resetting its policy.
            candidate = copy(self.archive)
            history = candidate.resume(arg, self.profile.limits)
            if candidate.pending:
                candidate.pending.verify(self)
            for capability in self.capabilities.values():
                capability.reset()
            self.archive = candidate
            self.checkpoint = candidate.pending
            self.transcript = history
            self.last_context_chars = 0
            self.last_local_usage = None
            self.guard.reset()
            if self.archive.turns:
                self.guard.mark_private()
            last = self.archive.turns[-1]
            hint = ""
            if self.checkpoint:
                interrupted = self.archive.turns[self.archive.pending_index]
                if interrupted is not last:
                    hint = f"\n{interrupted.answer}"
                hint += (
                    f"\nПроверено изменений: {len(self.checkpoint.done)}. "
                    "Чтобы продолжить, напишите «продолжи»."
                )
            return (
                f"Восстановлен диалог {self.archive.id} · пар: {len(self.archive.turns)}\n"
                f"Вы: {last.question}\nАссистент: {last.answer}{hint}"
            )
        return None

    def allows_task_command(self, line: str) -> bool:
        parts = line.strip().split(None, 1)
        if len(parts) < 2 or not parts[1].strip():
            return False
        head = parts[0].casefold()
        return any(
            head == cmd.casefold()
            for cap in self.capabilities.values()
            for cmd in cap.task_commands
        )

    def rejected_command(self, line: str) -> str | None:
        text = line.strip()
        if not text:
            return None
        head = text.split(None, 1)[0].casefold().rstrip(":,")
        if text.startswith("/"):
            if self.allows_task_command(text):
                return None
            return "Команда недоступна в этом профиле и не передана модели."
        if head == "запомни":
            return "Память отключена в этом профиле. Запись не отправлена модели."
        return None

    def local(self, line: str) -> str | None:
        parts = line.strip().split(None, 1)
        if not parts:
            return None
        cmd = parts[0].casefold()
        arg = parts[1].strip() if len(parts) > 1 else ""
        try:
            if (result := self._dialogue(cmd, arg)) is not None:
                return result
        except (OSError, UnicodeError) as exc:
            LOG.error("archive_io_failed")
            raise MemoryErrorLocal("Проверьте файлы диалогов и права доступа.") from exc
        if cmd == "/profile":
            return f"{self.profile.profile_id} · {self.profile.provider} · " + (
                ", ".join(self.profile.toolsets) or "отдельные инструменты"
            )
        if cmd == "/context":
            info = (
                f"Диалогов: {self.history_size}/{self.profile.limits.history_turns}"
                f" · сообщений: {len(self.transcript.messages)}"
                f" · инструментов: {len(self.tools)}"
                f"\nПоследний запрос: {self.last_context_chars}/"
                f"{self.profile.limits.context_chars} симв."
            )
            if self.last_context_chars:
                info += "\n" + self._context_details
                if self.last_prompt_tokens is not None and not self.profile.model.ollama:
                    info += f"\nВход последнего запроса: {self.last_prompt_tokens} токенов"
            if self.profile.model.ollama:
                if self.last_local_usage:
                    prompt, reserve = self.last_local_usage
                    info += (
                        f"\nOllama · вход + резерв: {prompt} + {reserve}"
                        f" = {prompt + reserve} токенов"
                    )
                else:
                    info += "\nOllama · нет данных о токенах последнего запроса."
            if limit := self.profile.limits.history_chars:
                info += (
                    f"\nИстория: {self.transcript.size()}/{limit} симв."
                    f" · сжато пар: {self.transcript.compacted}"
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

    def authorize(self, name: str) -> None:
        self._registry.authorize(name, self.profile.tools)

    def resolve(self, call: ToolCall) -> Tool:
        return self._registry.resolve(call, self.profile.tools)

    def remember(self, question: str, answer: str) -> None:
        self.transcript.add_pair(question, answer)
        if self.archive:
            self.archive.save(Turn(question, answer))
