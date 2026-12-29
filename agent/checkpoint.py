"""Verified receipts for interrupted chat writes. Never replay stored tool arguments."""

import json
import re
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from .files import Workspace, normalize_rel, resolve_workspace
from .observability import LOG
from .storage import MemoryErrorLocal
from .tasks import Tasks
from .tools import ToolCall

if TYPE_CHECKING:
    from .harness import Session

FILE_TOOLS = frozenset({"file_write", "file_patch", "table_write"})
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


def operation_key(call: ToolCall) -> str:
    args = dict(call.arguments)
    if call.name in FILE_TOOLS:
        args["path"] = "/".join(normalize_rel(str(args["path"])))
        if call.name != "file_patch":
            args.setdefault("mode", "create")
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
        if call.name in FILE_TOOLS:
            ws = _workspace(session)
            target = "/".join(normalize_rel(str(call.arguments["path"])))
            if not ws or not ws.last_write or ws.last_write[0] != target:
                raise CheckpointConflict(_CONFLICT)
            digest = ws.last_write[1]
        else:
            tasks = session_tasks(session)
            if not tasks or not tasks.last_write:
                raise CheckpointConflict(_CONFLICT)
            target, digest = tasks.last_write
        receipt = cls(call.name, target, operation_key(call), digest)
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
            _, raw = ws.open_read_bytes(self.target)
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
