"""Typed lifecycle extension points for trusted, in-process code."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from .observability import LOG
from .providers import Decision, ModelResponse, Observation, Request
from .tools import ToolCall

if TYPE_CHECKING:
    from .core import Result


@dataclass(frozen=True)
class ActionRecord:
    call: ToolCall
    status: Literal["ok", "failed", "declined"]
    detail: str = ""
    mutating: bool = False


@dataclass
class Attempt:
    step: int
    started_ms: int
    call: ToolCall | None
    status: str = ""
    duration_ms: int = 0


@dataclass
class TaskContext:
    question: str
    started: float = field(default_factory=time.monotonic)
    deadline: float = float("inf")
    responses: list[ModelResponse] = field(default_factory=list)
    step: int = 0
    tool_calls: int = 0
    observations: tuple[Observation, ...] = ()
    actions: list[ActionRecord] = field(default_factory=list)
    tool_ms: float = 0.0
    cached: bool = False
    final_only: bool = False
    flags: set[str] = field(default_factory=set)
    declined: set[str] = field(default_factory=set)
    attempts: list[Attempt] | None = None

    @property
    def total_steps(self) -> int:
        return self.step

    def start_attempt(self, call: ToolCall | None = None) -> None:
        if self.attempts is not None:
            self.attempts.append(Attempt(self.step, self.duration_ms, call))

    def end_attempt(self, status: str = "ok") -> None:
        if self.attempts:
            attempt = self.attempts[-1]
            attempt.status = status
            attempt.duration_ms = self.duration_ms - attempt.started_ms

    @property
    def remaining_s(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    @property
    def duration_ms(self) -> int:
        return int((time.monotonic() - self.started) * 1000)


@dataclass(frozen=True)
class Allow:
    pass


@dataclass(frozen=True)
class Deny:
    reason: str = "Действие запрещено."
    terminal: bool = True


Approval = Callable[[ToolCall], bool | Deny]


@dataclass(frozen=True)
class AskUser:
    pass


@dataclass(frozen=True)
class Cached:
    result: str


@dataclass(frozen=True)
class FinishTools:
    """Stop the batch and ask for a final answer from the evidence collected."""


Verdict = Allow | Deny | AskUser | Cached | FinishTools


class Hook:
    """Only override the events you need. Register a fresh instance per session."""

    def on_session_reset(self) -> None:
        pass

    def on_history_restored(self) -> None:
        pass

    def on_task_start(self, ctx: TaskContext) -> ToolCall | None:
        return None

    def before_model(self, ctx: TaskContext, request: Request) -> Request:
        return request

    def after_model(self, ctx: TaskContext, reply: Decision, *, last: bool) -> Decision | None:
        """Returning None requests a fresh decision within the remaining budget."""
        return reply

    def before_tool(self, ctx: TaskContext, call: ToolCall) -> Verdict:
        return Allow()

    def after_tool(self, ctx: TaskContext, observation: Observation) -> str:
        return observation.result

    def on_task_end(self, ctx: TaskContext, result: "Result") -> None:
        pass


class Hooks:
    def __init__(self, entries: Sequence[Hook]) -> None:
        self.entries = tuple(entries)
        LOG.info("hooks_ready", extra={"rows": len(entries)})

    def on_session_reset(self) -> None:
        for hook in self.entries:
            hook.on_session_reset()

    def on_history_restored(self) -> None:
        for hook in self.entries:
            hook.on_history_restored()

    def on_task_start(self, ctx: TaskContext) -> ToolCall | None:
        initial = None
        for hook in self.entries:
            call = hook.on_task_start(ctx)
            if call is not None:
                if initial is not None or not isinstance(call, ToolCall):
                    raise ValueError("Conflicting initial action")
                initial = call
        return initial

    def before_model(self, ctx: TaskContext, request: Request) -> Request:
        for hook in self.entries:
            request = hook.before_model(ctx, request)
            if not isinstance(request, Request):
                raise TypeError("Invalid request")
        return request

    def after_model(self, ctx: TaskContext, reply: Decision, *, last: bool) -> Decision | None:
        for hook in self.entries:
            decision = hook.after_model(ctx, reply, last=last)
            if decision is None:
                return None
            reply = decision
        return reply

    def before_tool(
        self, ctx: TaskContext, call: ToolCall, approve: Approval | None
    ) -> Allow | Cached | Deny | FinishTools:
        choice: Allow | Cached = Allow()
        ask = finish = False
        refusal = None
        for hook in self.entries:
            verdict = hook.before_tool(ctx, call)
            if isinstance(verdict, Deny):
                LOG.warning("hook_denied")
                if verdict.terminal:
                    return verdict
                refusal = verdict
                continue
            if isinstance(verdict, FinishTools):
                finish = True
            elif isinstance(verdict, AskUser):
                ask = True
            elif isinstance(verdict, Cached):
                if isinstance(choice, Cached) and choice != verdict:
                    raise ValueError("Conflicting cached results")
                choice = verdict
            elif not isinstance(verdict, Allow):
                raise TypeError("Invalid hook verdict")
        if refusal:
            return refusal
        if finish:
            return FinishTools()
        if ask:
            LOG.info("approval_requested")
            answer = approve(call) if approve else False
            if answer is not True:
                LOG.warning("approval_denied")
                return answer if isinstance(answer, Deny) else Deny()
            LOG.info("approval_granted")
        if isinstance(choice, Cached):
            LOG.info("hook_cache_hit")
        return choice

    def after_tool(self, ctx: TaskContext, observation: Observation) -> Observation:
        for hook in self.entries:
            text = hook.after_tool(ctx, observation)
            if not isinstance(text, str):
                raise TypeError("Invalid tool result")
            if text != observation.result:
                observation = replace(observation, result=text)
        return observation

    def on_task_end(self, ctx: TaskContext, result: "Result") -> None:
        # Finish all cleanup even if one observer fails after an action completed.
        for hook in self.entries:
            try:
                hook.on_task_end(ctx, result)
            except Exception:
                LOG.error("hook_cleanup_failed")
