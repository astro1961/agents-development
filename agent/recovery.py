"""Opt-in chat checkpoints for interrupted model calls with replay-safe evidence."""

import json
import re
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from .config import Profile
from .conversation import Archive
from .demo import calculate
from .files import resolve_workspace
from .hooks import Allow, FinishTools, Hook, TaskContext, Verdict
from .observability import LOG
from .providers import Observation, Request
from .storage import MemoryErrorLocal, has_secret, locked, private_dir, read_md, write_md
from .tools import InvalidArguments, ToolCall

if TYPE_CHECKING:
    from .core import Result

_ID = re.compile("[a-f0-9]{32}")
_LIMIT = 128000


class Recovery(Hook):
    def __init__(self, archive: Archive, profile: Profile) -> None:
        self.archive = archive
        self.profile = profile
        self.root = private_dir(archive.path.parent / "pending")
        self.path: Path | None = None
        self._lock = ExitStack()
        self._resume: tuple[Observation, ...] = ()
        self._restored = 0

    def _revision(self) -> str:
        profile = asdict(self.profile)
        workspace = str(self.profile.workspace)
        if "files" in self.profile.toolsets:
            try:
                workspace = str(resolve_workspace(self.profile.workspace))
            except (OSError, ValueError):
                workspace = str(self.profile.workspace)
        profile.update(
            tools=sorted(self.profile.tools),
            confirm_tools=sorted(self.profile.confirm_tools),
            workspace=workspace,
        )
        return sha256((json.dumps(profile) + self.archive.revision).encode()).hexdigest()

    def listing(self) -> str:
        if not self.archive.enabled or self.root.is_symlink():
            raise MemoryErrorLocal("Сначала выйдите из приватного режима через /new.")
        rows = []
        for path in sorted(self.root.iterdir()):
            if not _ID.fullmatch(path.name) or path.is_symlink() or not path.is_dir():
                continue
            try:
                with locked(path):
                    data = json.loads(read_md(path / "task.json", _LIMIT))
                    session = data["session"]
                    if isinstance(session, str) and re.fullmatch("[0-9a-f-]{0,32}", session):
                        rows.append(
                            f"{path.name} · " + (f"/resume {session}" if session else "/new")
                        )
            except (OSError, ValueError, KeyError, TypeError, RecursionError):
                continue
        return "\n".join(rows) or "Нет прерванных задач."

    def _acquire(self, name: str) -> None:
        folder = self.root / name
        if self.root.is_symlink() or not _ID.fullmatch(name) or folder.is_symlink():
            raise MemoryErrorLocal("Некорректный ID.")
        self._lock.enter_context(locked(folder))
        self.path = folder / "task.json"

    def _release(self, *, discard: bool) -> None:
        path, self.path = self.path, None
        self._resume = ()
        self._restored = 0
        try:
            if path and discard:
                path.unlink(missing_ok=True)
                try:
                    path.parent.rmdir()
                except OSError:
                    pass
        finally:
            self._lock.close()

    def restore(self, name: str, *, discard: bool = False) -> str:
        if self.path or not self.archive.enabled:
            raise MemoryErrorLocal("Продолжение сейчас недоступно.")
        try:
            self._acquire(name)
            assert self.path is not None
            if discard:
                self._release(discard=True)
                return "Снимок удалён."
            data = json.loads(read_md(self.path, _LIMIT))
            question, expressions = data["question"], data["calculations"]
            if (
                data["session"] != self.archive.id
                or data["revision"] != self._revision()
                or not isinstance(question, str)
                or not question.strip()
                or question.strip().startswith("/")
                or has_secret(question)
                or not isinstance(expressions, list)
                or len(expressions) > self.profile.limits.max_tool_calls
                or (expressions and "calculate" not in self.profile.tools)
            ):
                raise ValueError
            restored = []
            for expression in expressions:
                if not isinstance(expression, str):
                    raise ValueError
                call = ToolCall("calculate", {"expression": expression})
                restored.append(Observation(call, calculate(call.arguments, 1)))
            self._resume = tuple(restored)
            self._restored = len(restored)
            LOG.info("checkpoint_loaded", extra={"rows": len(restored)})
            return question
        except (OSError, ValueError, InvalidArguments, KeyError, TypeError, RecursionError):
            self._release(discard=False)
            raise MemoryErrorLocal("Проверьте ID, профиль и версию диалога из /pending.") from None

    def on_task_start(self, ctx: TaskContext) -> None:
        if self.path:
            ctx.observations, self._resume = self._resume, ()
        elif (
            self.archive.enabled
            and not ctx.question.startswith("/")
            and not has_secret(ctx.question)
            and len(ctx.question) <= 64000
        ):
            name = uuid4().hex
            private_dir(self.root)
            folder = self.root / name
            folder.mkdir(mode=0o700)
            try:
                self._acquire(name)
            except Exception:
                try:
                    folder.rmdir()
                except OSError:
                    pass
                raise

    def before_model(self, ctx: TaskContext, request: Request) -> Request:
        if self.path:
            expressions = [
                obs.call.arguments["expression"]
                for obs in ctx.observations
                if not obs.error and obs.call.name == "calculate"
            ]
            if len(expressions) > self.profile.limits.max_tool_calls:
                self._release(discard=True)
                return request
            try:
                data = json.dumps(
                    dict(
                        session=self.archive.id,
                        revision=self._revision(),
                        question=ctx.question,
                        calculations=expressions,
                    ),
                    ensure_ascii=False,
                )
                if len(data) > _LIMIT or has_secret(data):
                    self._release(discard=True)
                else:
                    write_md(self.path, data)
                    LOG.debug("checkpoint_written")
            except (MemoryErrorLocal, OSError):
                LOG.warning("checkpoint_failed")
                self._release(discard=True)
        return request

    def before_tool(self, ctx: TaskContext, call: ToolCall) -> Verdict:
        if self.path and call.name != "calculate":
            self._release(discard=True)
            return Allow()
        if (
            self.path
            and self._restored > 0
            and self._restored + ctx.tool_calls >= self.profile.limits.max_tool_calls
        ):
            return FinishTools()
        return Allow()

    def on_task_end(self, ctx: TaskContext, result: "Result") -> None:
        pending = result.status in {
            "cancelled",
            "timeout",
            "provider_error",
            "auth_error",
            "rate_limit",
            "invalid_response",
        }
        if self.path:
            keep = pending and self.archive.enabled and self.path.is_file()
            self._release(discard=not keep)
            if keep:
                LOG.info("checkpoint_retained")
                self.archive.warning = "Задача прервана. Для продолжения введите /pending."
