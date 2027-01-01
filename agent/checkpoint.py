"""Verified receipts for interrupted chat writes. Never replay stored tool arguments."""

import json
import re
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from .config import load_registry
from .files import MAX_IMAGE_BYTES, MAX_READ_BYTES, Workspace, normalize_rel, resolve_workspace
from .observability import LOG
from .providers import Turn
from .storage import MemoryErrorLocal
from .tasks import Tasks
from .tools import IMAGE_TOOLS, ToolCall

if TYPE_CHECKING:
    from .harness import Session

FILE_TOOLS = IMAGE_TOOLS | frozenset({"file_write", "file_patch", "table_write"})
TASK_TOOLS = frozenset({"task_add", "task_update", "task_delete"})
_HEX = re.compile("[a-f0-9]{64}")
_CONFLICT = "Состояние записи изменилось. Проверьте результат и начните новый диалог через /new."


class CheckpointConflict(MemoryErrorLocal):
    """The interrupted operation cannot safely be resumed or confirmed."""


def _workspace(session: "Session") -> Workspace | None:
    return getattr(session.capabilities.get("files"), "workspace", None)


def session_tasks(session: "Session") -> Tasks | None:
    return getattr(session.capabilities.get("tasks"), "tasks", None)


def workspace_id(session: "Session") -> str:
    ws = _workspace(session)
    root = ws.root if ws else resolve_workspace(session.profile.workspace)
    info = root.stat()
    return sha256(f"{root}\0{info.st_dev}\0{info.st_ino}".encode()).hexdigest()


def _receipt_number(token: str) -> float | str:
    # Preserve existing receipt keys only when the JSON number round-trips exactly.
    value = float(token)
    return value if str(value) == token else token


def operation_key(call: ToolCall, workspace: Workspace | None = None) -> str:
    args = dict(call.arguments)
    if call.name in FILE_TOOLS:
        parts = (
            workspace.normalize_path(str(args["path"]))
            if workspace
            else normalize_rel(str(args["path"]))
        )
        args["path"] = "/".join(parts)
        if call.name != "file_patch":
            args.setdefault("mode", "create")
        if call.name == "image_generate":
            args.setdefault("provider", load_registry().defaults.image_model)
        if call.name == "table_write":
            args.setdefault("format", Path(str(args["path"])).suffix[1:].casefold())
            args["format"] = str(args["format"]).strip().casefold()
            data = str(args["data"]).strip()
            if data.startswith("["):
                try:
                    data = json.dumps(
                        json.loads(data, parse_float=_receipt_number), ensure_ascii=False
                    )
                except (ValueError, RecursionError):
                    pass
            args["data"] = data
    elif call.name == "task_add":
        # The checklist itself identifies duplicate open tasks by normalized text.
        args = {"text": str(args["text"]).strip().casefold()}
    else:
        args["task_id"] = str(args["task_id"]).strip().upper().removeprefix("T").lstrip("0")
    return sha256(json.dumps([call.name, args], sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Receipt:
    name: str
    target: str
    key: str
    digest: str

    @classmethod
    def capture(cls, session: "Session", call: ToolCall) -> "Receipt":
        ws = _workspace(session)
        if call.name in FILE_TOOLS:
            if not ws:
                raise CheckpointConflict(_CONFLICT)
            target = "/".join(ws.normalize_path(str(call.arguments["path"])))
            if not ws.last_write or ws.last_write[0] != target:
                raise CheckpointConflict(_CONFLICT)
            digest = ws.last_write[1]
        else:
            tasks = session_tasks(session)
            if not tasks or not tasks.last_write:
                raise CheckpointConflict(_CONFLICT)
            target, digest = tasks.last_write
        receipt = cls(call.name, target, operation_key(call, workspace=ws), digest)
        try:
            receipt.verify(session)
        except (OSError, ValueError) as exc:
            raise CheckpointConflict(_CONFLICT) from exc
        return receipt

    def verify(self, session: "Session") -> None:
        if self.name in FILE_TOOLS:
            ws = _workspace(session)
            if not ws or self.target != "/".join(normalize_rel(self.target)):
                raise CheckpointConflict(_CONFLICT)
            size = MAX_IMAGE_BYTES if self.name in IMAGE_TOOLS else MAX_READ_BYTES
            _, raw = ws.open_read_bytes(self.target, max_bytes=size)
            actual = sha256(raw).hexdigest()
        else:
            tasks = session_tasks(session)
            if not tasks or not re.fullmatch(r"T[0-9]+", self.target):
                raise CheckpointConflict(_CONFLICT)
            actual = tasks.revision()
        if actual != self.digest:
            raise CheckpointConflict(_CONFLICT)


@dataclass(frozen=True)
class Checkpoint:
    workspace: str
    done: tuple[Receipt, ...] = ()
    uncertain: bool = False

    def dump(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))

    def prepare(self, session: "Session", call: ToolCall) -> None:
        """A previous successful write cannot serve as evidence for a new call."""
        self.verify(session)
        ws, tasks = _workspace(session), session_tasks(session)
        if call.name in FILE_TOOLS and ws:
            ws.last_write = None
        elif call.name in TASK_TOOLS and tasks:
            tasks.last_write = None
        else:
            raise CheckpointConflict(_CONFLICT)

    @classmethod
    def parse(cls, raw: str) -> "Checkpoint":
        try:
            data = json.loads(raw)
            receipts = tuple(Receipt(**entry) for entry in data["done"])
            if (
                not _HEX.fullmatch(data["workspace"])
                or type(data["uncertain"]) is not bool
                or any(
                    r.name not in FILE_TOOLS | TASK_TOOLS
                    or not isinstance(r.target, str)
                    or not _HEX.fullmatch(r.key)
                    or not _HEX.fullmatch(r.digest)
                    for r in receipts
                )
            ):
                raise ValueError
            return cls(data["workspace"], receipts, data["uncertain"])
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            raise CheckpointConflict("Повреждена запись о прерванном действии.") from exc

    def verify(self, session: "Session") -> None:
        try:
            if self.workspace != workspace_id(session):
                raise CheckpointConflict("Откройте исходную рабочую папку и повторите /resume.")
            if self.uncertain:
                raise CheckpointConflict(
                    "Запись прервана без подтверждения. Проверьте результат вручную перед /new."
                )
            # A later edit supersedes the prior revision, but both calls remain guarded.
            latest = {(r.target if r.name in FILE_TOOLS else ""): r for r in self.done}
            for receipt in latest.values():
                receipt.verify(session)
        except CheckpointConflict:
            raise
        except (OSError, ValueError) as exc:
            raise CheckpointConflict(_CONFLICT) from exc
        LOG.info("checkpoint_verified", extra={"rows": len(self.done)})

    def summary(self, remaining: tuple[str, ...]) -> str:
        lines = ["Ход прерван. Уже выполненные изменения не повторяй."]
        for receipt in self.done:
            lines.append(f"✓ {receipt.name} {receipt.target}")
        if self.uncertain and remaining:
            lines.append(f"Результат не подтверждён — {remaining[0]}")
            remaining = remaining[1:]
        lines.extend(f"Не выполнено — {label}" for label in remaining)
        return "\n".join(lines)


class TurnCheckpoint:
    """Coordinate verified writes and one replaceable archive entry for this turn."""

    def __init__(self, session: "Session", question: str) -> None:
        self.session = session
        self.question = question
        self.recovered = session.checkpoint
        self._retry_seen = False
        self._staged = False
        self._todo: tuple[str, ...] = ()

    def verify_recovery(self) -> None:
        if self.recovered is None:
            return
        self.recovered.verify(self.session)
        archive = self.session.archive
        if archive and archive.enabled:
            _ = archive.revision

    def already_done(self, call: ToolCall) -> bool:
        if not self.recovered:
            return False
        key = operation_key(call, workspace=_workspace(self.session))
        if not any(r.key == key for r in self.recovered.done):
            return False
        assert self.session.checkpoint
        self.session.checkpoint.verify(self.session)
        self._retry_seen = True
        LOG.info("checkpoint_duplicate_skipped")
        return True

    def prepare(self, call: ToolCall, todo: tuple[str, ...]) -> Checkpoint:
        state = self.session.checkpoint or Checkpoint(workspace_id(self.session))
        state.prepare(self.session, call)
        self.record(replace(state, uncertain=True), todo)
        return state

    def record(self, state: Checkpoint, todo: tuple[str, ...]) -> None:
        self.session.checkpoint = state
        self._todo = todo
        archive = self.session.archive
        if archive and archive.enabled:
            archive.save(
                Turn(self.question, state.summary(todo)), pending=state, replace_last=self._staged
            )
            if not archive.enabled:
                raise CheckpointConflict("Не удалось сохранить состояние операции.")
            self._staged = True
        LOG.info("checkpoint_recorded", extra={"rows": len(state.done)})

    def update_progress(self, todo: tuple[str, ...]) -> None:
        state = self.session.checkpoint
        if self._staged and state and not state.uncertain and todo != self._todo:
            self.record(state, todo)

    def finish(self, answer: str) -> None:
        # An informational follow-up (e.g. "what happened?") is not a retry.
        keep = (
            self.recovered
            if not self._retry_seen and self.session.checkpoint is self.recovered
            else None
        )
        if self.session.archive:
            self.session.archive.save(
                Turn(self.question, answer), pending=keep, replace_last=self._staged
            )
        self.session.checkpoint = keep
