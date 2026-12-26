"""Typed lifecycle extension points for trusted, in-process code."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .observability import LOG
from .providers import Decision, Observation, Request
from .tools import ToolCall

if TYPE_CHECKING:
    from .core import Result

Approval = Callable[[ToolCall], bool]


@dataclass(frozen=True)
class Allow:
    pass


@dataclass(frozen=True)
class Deny:
    pass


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

    def on_task_start(self, question: str) -> ToolCall | None:
        return None

    def before_model(self, request: Request) -> Request:
        return request

    def after_model(self, reply: Decision, *, last: bool) -> Decision | None:
        """Returning None requests a fresh decision within the remaining budget."""
        return reply

    def before_tool(self, call: ToolCall, observations: tuple[Observation, ...]) -> Verdict:
        return Allow()

    def after_tool(self, observation: Observation) -> str:
        return observation.result

    def on_task_end(self, result: "Result") -> None:
        pass


class Hooks:
    def __init__(self, entries: Sequence[Hook]) -> None:
        self.entries = tuple(entries)
        LOG.info("hooks_ready", extra={"rows": len(entries)})

    def on_task_start(self, question: str) -> ToolCall | None:
        initial = None
        for hook in self.entries:
            call = hook.on_task_start(question)
            if call is not None:
                if initial is not None or not isinstance(call, ToolCall):
                    raise ValueError("Conflicting initial action")
                initial = call
        return initial

    def before_model(self, request: Request) -> Request:
        for hook in self.entries:
            request = hook.before_model(request)
            if not isinstance(request, Request):
                raise TypeError("Invalid request")
        return request

    def after_model(self, reply: Decision, *, last: bool) -> Decision | None:
        for hook in self.entries:
            decision = hook.after_model(reply, last=last)
            if decision is None:
                return None
            reply = decision
        return reply

    def before_tool(
        self, call: ToolCall, observations: tuple[Observation, ...], approve: Approval | None
    ) -> Allow | Cached | Deny | FinishTools:
        choice: Allow | Cached = Allow()
        ask = finish = False
        for hook in self.entries:
            verdict = hook.before_tool(call, observations)
            if isinstance(verdict, Deny):
                LOG.warning("hook_denied")
                return verdict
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
        if finish:
            return FinishTools()
        if ask:
            LOG.info("approval_requested")
            if approve is None or approve(call) is not True:
                LOG.warning("approval_denied")
                return Deny()
            LOG.info("approval_granted")
        if isinstance(choice, Cached):
            LOG.info("hook_cache_hit")
        return choice

    def after_tool(self, observation: Observation) -> Observation:
        for hook in self.entries:
            text = hook.after_tool(observation)
            if not isinstance(text, str):
                raise TypeError("Invalid tool result")
            if text != observation.result:
                observation = replace(observation, result=text)
        return observation

    def on_task_end(self, result: "Result") -> None:
        # Finish all cleanup even if one observer fails after an action completed.
        for hook in self.entries:
            try:
                hook.on_task_end(result)
            except Exception:
                LOG.error("hook_cleanup_failed")
