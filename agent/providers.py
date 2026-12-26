"""Provider boundary. No transport or vendor-specific formats in the engine."""

from dataclasses import dataclass
from typing import Protocol

from .tools import ToolCall, ToolSpec


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str


@dataclass(frozen=True)
class Observation:
    call: ToolCall
    result: str


@dataclass(frozen=True)
class Request:
    instructions: str
    history: tuple[Turn, ...]
    question: str
    tools: tuple[ToolSpec, ...]
    observations: tuple[Observation, ...]
    final_only: bool = False


@dataclass(frozen=True)
class Answer:
    text: str


class ProviderFailure(Exception):
    def __init__(self, status: str) -> None:
        self.status = status


class Provider(Protocol):
    def complete(self, request: Request, *, timeout: float) -> Answer | ToolCall:
        """Return one decision within the remaining task budget in seconds."""
        ...
