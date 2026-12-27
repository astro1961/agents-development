"""Metadata-only JSON hooks. The host, never an editable bundle, installs programs."""

import json
import os
import re
import selectors
import signal
import stat
import subprocess
import time
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from .config import Profile
from .hooks import Allow, AskUser, Deny, Hook, TaskContext, Verdict
from .observability import LOG
from .storage import read_md
from .tools import ToolCall

if TYPE_CHECKING:
    from .core import Result


def _executable_by_me(info: os.stat_result) -> bool:
    uid = os.getuid()
    if info.st_uid == uid:
        return bool(info.st_mode & stat.S_IXUSR)
    if info.st_gid == os.getgid() or info.st_gid in os.getgroups():
        return bool(info.st_mode & stat.S_IXGRP)
    return bool(info.st_mode & stat.S_IXOTH)


def _trusted(path: Path, *, folder: bool = False) -> None:
    flags = os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECTORY if folder else os.O_NONBLOCK)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError("Untrusted hook") from exc
    try:
        info = os.fstat(fd)
    finally:
        os.close(fd)
    kind = stat.S_ISDIR if folder else stat.S_ISREG
    if (
        not kind(info.st_mode)
        or (not folder and info.st_nlink != 1)
        or info.st_uid not in (0, os.getuid())
        or info.st_mode & 0o022
        or not _executable_by_me(info)
    ):
        raise ValueError("Untrusted hook")


def _trusted_ancestors(folder: Path) -> None:
    for ancestor in folder.resolve().parents:
        info = ancestor.lstat()
        if info.st_mode & 0o022 and not (info.st_mode & stat.S_ISVTX):
            raise ValueError("Untrusted hook ancestor")


def _exchange(program: Path, event: dict[str, object], timeout: float) -> object:
    _trusted(program.parent, folder=True)
    _trusted(program)
    deadline = time.monotonic() + timeout
    encoded = json.dumps(event).encode() + b"\n"
    if len(encoded) > 4096:
        raise ValueError("Event too large")
    if timeout <= 0:
        raise TimeoutError
    with (
        TemporaryDirectory() as folder,
        subprocess.Popen(
            [str(program)],
            cwd=folder,
            env={"PATH": os.defpath, "LANG": "C.UTF-8"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        ) as process,
    ):
        try:
            assert process.stdin and process.stdout
            try:
                process.stdin.write(encoded)
                process.stdin.close()
            except BrokenPipeError:
                pass
            output = bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise TimeoutError
                    chunk = os.read(process.stdout.fileno(), 4097 - len(output))
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > 4096:
                        raise ValueError("Hook output too long")
            if process.wait(timeout=max(0, deadline - time.monotonic())) != 0:
                raise ValueError("Hook failed")
            return json.loads(output)
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass


class ExternalHook(Hook):
    def __init__(self, program: Path, event: str, tools: frozenset[str], timeout_ms: int) -> None:
        self.program = program
        self.event = event
        self.tools = tools
        self.timeout = timeout_ms / 1000

    def _call(
        self, event: dict[str, object], timeout: float, *, task_deadline: float | None = None
    ) -> object:
        try:
            return _exchange(self.program, event, timeout)
        except (TimeoutError, subprocess.TimeoutExpired):
            LOG.warning("external_hook_failed")
            if task_deadline is not None and time.monotonic() >= task_deadline:
                raise TimeoutError from None
            raise ValueError("External hook failed") from None
        except (ValueError, OSError, subprocess.SubprocessError, RecursionError):
            LOG.warning("external_hook_failed")
            raise ValueError("External hook failed") from None

    def before_tool(self, ctx: TaskContext, call: ToolCall) -> Verdict:
        if self.event != "before_tool" or (self.tools and call.name not in self.tools):
            return Allow()
        if ctx.remaining_s <= 0:
            raise TimeoutError
        answer = self._call(
            {
                "event": self.event,
                "tool": call.name,
                "step": ctx.step,
                "tool_calls": ctx.tool_calls,
            },
            min(self.timeout, ctx.remaining_s),
            task_deadline=ctx.deadline,
        )
        if answer == {"decision": "allow"}:
            return Allow()
        if answer == {"decision": "deny"}:
            return Deny()
        if answer == {"decision": "ask"}:
            return AskUser()
        raise ValueError("Invalid hook verdict")

    def on_task_end(self, ctx: TaskContext, result: "Result") -> None:
        if self.event == "on_task_end":
            reply = self._call(
                {
                    "event": self.event,
                    "ok": result.status == "ok",
                    "steps": result.steps,
                    "tool_calls": result.tool_calls,
                    "duration_ms": result.duration_ms,
                },
                self.timeout,
            )
            if reply != {}:
                raise ValueError("Invalid end acknowledgement")


def external_hooks(profile: Profile) -> tuple[ExternalHook, ...]:
    if not profile.bundle:
        return ()
    raw = read_md(profile.bundle / "hooks.toml", 16000)
    if not raw:
        return ()
    data = tomllib.loads(raw)
    rows = data.get("hooks")
    if set(data) != {"hooks"} or not isinstance(rows, list) or not 1 <= len(rows) <= 8:
        raise ValueError("Invalid hooks.toml")
    folder = Path(os.environ.get("AGENT_HOOKS_DIR", ""))
    bundle = profile.bundle.resolve()
    if not folder.is_absolute() or bundle in folder.resolve().parents or folder.resolve() == bundle:
        raise ValueError("Set a separate trusted hooks directory")
    _trusted(folder, folder=True)
    _trusted_ancestors(folder)
    entries = []
    for row in rows:
        if not isinstance(row, dict) or row.keys() - {"name", "event", "tools", "timeout_ms"}:
            raise ValueError("Invalid hook")
        name = row.get("name")
        event = row.get("event")
        tools = row.get("tools", [])
        timeout = row.get("timeout_ms", 500)
        if (
            not isinstance(name, str)
            or not re.fullmatch("[a-zA-Z0-9_-]{1,64}", name)
            or event not in ("before_tool", "on_task_end")
            or type(timeout) is not int
            or not 1 <= timeout <= 5000
            or not isinstance(tools, list)
            or any(not isinstance(t, str) or t not in profile.tools for t in tools)
            or (tools and event != "before_tool")
        ):
            raise ValueError("Invalid hook options")
        _trusted(folder / name)
        entries.append(ExternalHook(folder / name, event, frozenset(tools), timeout))
    LOG.info("external_hooks_ready", extra={"rows": len(entries)})
    return tuple(entries)
