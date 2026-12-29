"""Application logs are independent from the development hook's journal."""

import json
import logging
import os
import stat
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from io import TextIOWrapper
from logging.handlers import RotatingFileHandler
from pathlib import Path
from uuid import uuid4

_STATUSES = frozenset(
    "ok retry declined synthesize cached invalid_arguments invalid_citations web_unavailable "
    "auth_error rate_limit unknown_tool forbidden_tool hook_error step_limit tool_limit "
    "result_too_large timeout cancelled no_progress tool_error provider_error invalid_response "
    "missing_key memory_error command_error output_limit context_limit budget_limit "
    "recovery_conflict approval_required "
    "local_config local_unavailable local_auth local_api_error local_no_tools "
    "local_model_missing local_remote".split()
)


def public_status(value: str) -> str:
    return value if value in _STATUSES else "error"


def safe(text: str) -> str:
    out: list[str] = []
    for c in text:
        if c.isprintable() or c in "\n\t":
            out.append(c)
        elif unicodedata.category(c) == "Zs":
            out.append(" ")
    return "".join(out)


LOG_PATH = Path(".logs/agent.jsonl")
LOG = logging.getLogger("agent")
LOG.propagate = False
LOG.addHandler(logging.NullHandler())


def _private_file(path: str, flags: int) -> int:
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("log_error")
        os.fchmod(fd, 0o600)
    except OSError:
        os.close(fd)
        raise
    return fd


def active_log_path() -> Path:
    raw = os.environ.get("AGENT_LOG_PATH", "").strip()
    if not raw:
        return LOG_PATH
    candidate = Path(raw)
    if not candidate.is_absolute():
        raise OSError("log_error")
    return candidate


def _harden_log_dir(path: Path) -> None:
    if path.is_symlink():
        raise OSError("log_error")
    existed = path.exists()
    if not existed:
        path.mkdir(parents=True, mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not existed:
            info = os.fstat(fd)
            if stat.S_IMODE(info.st_mode) != 0o700:
                os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


class PrivateLog(RotatingFileHandler):
    def _open(self) -> TextIOWrapper:
        return open(self.baseFilename, "a", encoding="utf-8", opener=_private_file)

    def handleError(self, record: logging.LogRecord) -> None:
        # The logging default prints a traceback and the record to stderr.
        raise OSError("log_error") from None


class EventFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__()
        self.run_id = uuid4().hex

    def format(self, record: logging.LogRecord) -> str:
        event = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "run_id": self.run_id,
            "level": record.levelname.lower(),
            "event": record.msg,
        }
        for key in (
            "status",
            "trace_id",
            "profile",
            "model",
            "steps",
            "tool_calls",
            "duration_ms",
            "json_mode",
            "max_steps",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "reasoning_chars",
            "reasoning_tokens",
            "rows",
            "reason_code",
            "finish_reason",
            "has_content",
            "proposed_calls",
            "exc_type",
        ):
            if key in record.__dict__:
                event[key] = record.__dict__[key]
        return json.dumps(event, ensure_ascii=False)


@contextmanager
def logging_session(json_mode: bool, *, chat: bool = False) -> Iterator[None]:
    level = os.environ.get("AGENT_LOG_LEVEL", "info").upper()
    if level not in {"DEBUG", "INFO", "WARN", "ERROR"}:
        raise ValueError("AGENT_LOG_LEVEL")
    target = active_log_path()
    _harden_log_dir(target.parent)
    file = PrivateLog(target, maxBytes=1_048_576, backupCount=3, encoding="utf-8")
    handlers: list[logging.Handler] = [file]
    if not json_mode:
        stderr = logging.StreamHandler()
        if chat or level != "DEBUG":
            stderr.setLevel(logging.ERROR)
        handlers.append(stderr)
    previous_level = LOG.level
    LOG.setLevel(level)
    formatter = EventFormatter()
    try:
        for handler in handlers:
            handler.setFormatter(formatter)
            LOG.addHandler(handler)
        LOG.info("startup", extra={"json_mode": json_mode})
        try:
            yield
        finally:
            try:
                LOG.info("shutdown")
            except OSError:
                pass
    finally:
        for handler in handlers:
            LOG.removeHandler(handler)
            handler.close()
        LOG.setLevel(previous_level)
