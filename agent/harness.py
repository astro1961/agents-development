"""Bind a profile and its private history to one in-memory session."""

from .config import Profile
from .providers import Observation, Request, Turn
from .tools import Registry, Tool, ToolCall, ToolSpec


class Session:
    def __init__(self, profile: Profile, registry: Registry) -> None:
        self._profile = profile
        self._registry = registry
        self._tools = registry.allowed(profile.tools)
        self._history: tuple[Turn, ...] = ()

    @property
    def profile(self) -> Profile:
        return self._profile

    @property
    def tools(self) -> tuple[ToolSpec, ...]:
        return self._tools

    def reset(self) -> None:
        self._history = ()

    def request(self, question: str, observations: tuple[Observation, ...]) -> Request:
        return Request(
            self.profile.instructions, self._history, question, self._tools, observations
        )

    def resolve(self, call: ToolCall) -> Tool:
        return self._registry.resolve(call, self.profile.tools)

    def remember(self, question: str, answer: str) -> None:
        size = self.profile.limits.history_turns
        if size:
            self._history = (*self._history, Turn(question, answer))[-size:]
