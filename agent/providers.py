"""Provider boundary. No transport or vendor-specific formats in the engine."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from .config import Model
from .tools import ToolCall, ToolSpec


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str


@dataclass(frozen=True)
class Observation:
    call: ToolCall
    result: str
    batch: int | None = field(default=None, compare=False)
    error: bool = False


@dataclass(frozen=True)
class Request:
    instructions: str
    history: tuple[Turn, ...]
    question: str
    tools: tuple[ToolSpec, ...]
    observations: tuple[Observation, ...]
    final_only: bool = False
    model: Model = Model()
    demo_query: Callable[[str], "Answer | ToolCall"] | None = field(
        default=None, repr=False, compare=False
    )


@dataclass(frozen=True)
class Answer:
    text: str


@dataclass(frozen=True)
class ToolBatch:
    calls: tuple[ToolCall, ...]


Decision = Answer | ToolCall | ToolBatch


@dataclass(frozen=True)
class ModelResponse:
    decision: Decision | None
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = "stop"
    reasoning_chars: int = 0


class ProviderFailure(Exception):
    def __init__(self, status: str) -> None:
        self.status = status


class Provider(Protocol):
    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        """Return the next decision within the remaining task budget in seconds."""
        ...
