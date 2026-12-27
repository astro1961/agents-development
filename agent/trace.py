"""Opt-in private trajectories. Only known metadata crosses the disk boundary."""

import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .hooks import Attempt, Hook, TaskContext
from .observability import LOG, public_status
from .providers import ToolBatch
from .storage import SECRET, MemoryErrorLocal, private_dir, profile_path, write_md
from .tools import ToolCall, ToolSpec

if TYPE_CHECKING:
    from .core import Result

_TOKENS = {"prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"}
_DEFAULT_MAX_RUNS = 200


def _max_runs() -> int:
    raw = os.environ.get("AGENT_TRACE_MAX_RUNS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return _DEFAULT_MAX_RUNS


def _prune_runs(runs: Path, limit: int) -> None:
    entries = [p for p in runs.iterdir() if not p.is_symlink() and p.is_dir()]
    if len(entries) <= limit:
        return
    entries.sort(key=lambda p: p.lstat().st_mtime_ns, reverse=True)
    for stale in entries[limit:]:
        shutil.rmtree(stale, ignore_errors=True)


def _counts(usage: dict[str, int]) -> dict[str, int]:
    return {k: v for k, v in usage.items() if k in _TOKENS and type(v) is int and v >= 0}


class TraceHook(Hook):
    def __init__(self, profile_id: str, tools: tuple[ToolSpec, ...]) -> None:
        self.profile_id = profile_id
        self.last: dict[str, Any] = {}
        self.parameters = {
            t.name: {p for p in t.parameters if not SECRET.search(p)}
            for t in tools
            if not SECRET.search(t.name)
        }

    def on_task_start(self, ctx: TaskContext) -> None:
        ctx.attempts = []

    def _call(self, call: ToolCall) -> dict[str, object]:
        names = self.parameters.get(call.name, set())
        arguments = call.arguments if isinstance(call.arguments, Mapping) else {}
        return {
            "tool": call.name if call.name in self.parameters else "[unknown]",
            "arguments": {name: "[redacted]" for name in sorted(names) if name in arguments},
            "extra_arguments": len(arguments.keys() - names),
        }

    def _event(self, ctx: TaskContext, attempt: Attempt) -> dict[str, object]:
        row: dict[str, object] = {
            "step": attempt.step,
            "started_ms": attempt.started_ms,
            "duration_ms": attempt.duration_ms,
            "status": public_status(attempt.status),
            "event": "tool" if attempt.call else "model",
        }
        if attempt.call:
            row.update(self._call(attempt.call))
        elif attempt.step <= len(ctx.responses):
            response = ctx.responses[attempt.step - 1]
            reason = response.finish_reason
            row.update(
                usage=_counts(response.usage),
                finish_reason=reason if reason in {"stop", "length", "tool_calls"} else "other",
                reasoning_chars=response.reasoning_chars
                if type(response.reasoning_chars) is int
                else 0,
            )
            decision = response.decision
            if isinstance(decision, (ToolBatch, ToolCall)):
                calls = decision.calls if isinstance(decision, ToolBatch) else (decision,)
                row["proposed"] = [self._call(c) for c in calls if isinstance(c, ToolCall)]
        return row

    def on_task_end(self, ctx: TaskContext, result: "Result") -> None:
        if ctx.attempts and not ctx.attempts[-1].status:
            ctx.end_attempt(result.status)
        trace_id = uuid4().hex
        events = [self._event(ctx, item) for item in ctx.attempts or ()]
        self.last = {
            "version": 1,
            "id": trace_id,
            "status": public_status(result.status),
            "steps": result.steps,
            "tool_calls": result.tool_calls,
            "duration_ms": result.duration_ms,
            "usage": _counts(result.usage),
            "events": events,
            "children": [
                {
                    "steps": child.steps,
                    "tool_calls": child.tool_calls,
                    "status": public_status(child.status),
                    "usage": _counts(child.usage),
                    "duration_ms": child.duration_ms,
                }
                for child in ctx.children
            ],
        }
        try:
            runs = private_dir(profile_path(self.profile_id) / "runs")
            directory = private_dir(runs / trace_id)
            write_md(directory / "trajectory.json", json.dumps(self.last, indent=2) + "\n")
            _prune_runs(runs, _max_runs())
        except (OSError, MemoryErrorLocal):
            LOG.warning("trace_write_failed")
            return
        LOG.info("trace_saved", extra={"trace_id": trace_id, "rows": len(events)})
