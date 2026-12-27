"""One level of read-only delegation, within the calling task's budget."""

import re
import tomllib
from copy import copy
from dataclasses import fields, replace

from .capabilities import Capability
from .config import Limits, Profile
from .core import Execution, Result, active, run_task
from .hooks import Deny, FinishTools, Hook, TaskContext, Verdict
from .nvidia import OpenAICompatibleProvider
from .observability import LOG
from .runtime import open_session
from .storage import read_md
from .tools import (
    Arguments,
    Parameter,
    RejectedArguments,
    Tool,
    ToolCall,
    ToolFailure,
    ToolSpec,
    text_arg,
)

_ZERO_UNLIMITED = frozenset({"max_total_tokens", "history_chars"})


def _child_limit_allowed(name: str, child_val: object, parent_val: int) -> bool:
    if type(child_val) is not int:
        return False
    if name in _ZERO_UNLIMITED:
        if parent_val > 0:
            return 0 < child_val <= parent_val
        return child_val >= 0
    return child_val <= parent_val


class DelegateCommand(Hook):
    def on_task_start(self, ctx: TaskContext) -> ToolCall | None:
        parts = ctx.question.strip().split(None, 2)
        if not parts or parts[0].casefold() != "/delegate":
            return None
        name = parts[1] if len(parts) > 1 else ""
        question = parts[2].strip() if len(parts) > 2 else ""
        return ToolCall("delegate", {"agent": name, "task": question})


class ParentPolicy(Hook):
    def __init__(self, parent: Execution) -> None:
        self.parent = parent

    def before_tool(self, ctx: TaskContext, call: ToolCall) -> Verdict:
        parent = self.parent
        if call.name in parent.ctx.declined:
            return Deny()
        verdict = parent.session.hooks.before_tool(parent.ctx, call, None)
        return Deny() if isinstance(verdict, FinishTools) else verdict

    def on_task_end(self, ctx: TaskContext, result: Result) -> None:
        self.parent.ctx.child_responses.extend(ctx.responses)
        self.parent.ctx.children.append(result)
        self.parent.ctx.tool_calls += result.tool_calls


class Subagents(Capability):
    commands = {"/delegate": "поручить задачу по имени, например /delegate analyst 12*7"}
    task_commands = ("/delegate",)

    def __init__(self, profile: Profile) -> None:
        folder = profile.folder("subagents")
        if not folder:
            raise ValueError("Missing subagents")
        self.agents: dict[str, Profile] = {}
        safe = {"calculate", "search_demo_jobs"}
        allowed = safe if "basic" in profile.toolsets else safe.intersection(profile.tools)
        for path in sorted(folder.glob("*.toml")):
            cfg = tomllib.loads(read_md(path, 16000))
            role = cfg.get("instructions")
            names = cfg.get("tools")
            limits = cfg.get("limits", {})
            if (
                not re.fullmatch("[a-z0-9-]{1,48}", path.stem)
                or len(self.agents) >= 8
                or cfg.keys() - {"instructions", "tools", "limits"}
                or not isinstance(role, str)
                or not role.strip()
                or not isinstance(names, list)
                or any(not isinstance(n, str) or n not in allowed for n in names)
                or len(names) != len(set(names))
                or not isinstance(limits, dict)
                or limits.keys() - {field.name for field in fields(Limits)}
                or any(
                    not _child_limit_allowed(k, v, getattr(profile.limits, k))
                    for k, v in limits.items()
                )
            ):
                raise ValueError("Invalid child profile")
            self.agents[path.stem] = Profile(
                role,
                frozenset(names),
                replace(profile.limits, **limits),
                provider=profile.provider,
                model=profile.model,
                profile_id=profile.profile_id,
            )
        if not self.agents:
            raise ValueError("No roles configured")

    def hooks(self) -> tuple[Hook, ...]:
        return (DelegateCommand(),)

    def tools(self) -> tuple[Tool, ...]:
        spec = ToolSpec(
            "delegate",
            "Разовая задача помощнику без истории и памяти.",
            {
                "agent": Parameter("enum", choices=tuple(self.agents)),
                "task": Parameter(description="Самодостаточное задание"),
            },
        )
        return (Tool(spec, self.execute),)

    def execute(self, args: Arguments, timeout: float) -> str:
        parent = active.get()
        role = self.agents.get(text_arg(args, "agent"))
        task = text_arg(args, "task").strip()
        if not role or not task:
            raise RejectedArguments
        limits = parent.session.profile.limits
        available = limits.max_steps - parent.ctx.total_steps - 1
        if available < 1:
            raise ToolFailure("step_limit")
        restricted = replace(
            role.limits,
            max_steps=min(role.limits.max_steps, available),
            max_tool_calls=min(
                role.limits.max_tool_calls, limits.max_tool_calls - parent.ctx.tool_calls
            ),
        )
        child = replace(role, limits=restricted)
        provider = parent.provider
        if isinstance(provider, OpenAICompatibleProvider):
            provider = copy(provider)
            provider.emit = None
        LOG.info("delegate_started")
        with open_session(child, hooks=(ParentPolicy(parent),)) as session:
            result = run_task(task, session, provider, budget=parent.budget)
        LOG.info(
            "delegate_finished", extra={"steps": result.steps, "tool_calls": result.tool_calls}
        )
        if result.answer is None:
            raise ToolFailure(result.status)
        return result.answer
