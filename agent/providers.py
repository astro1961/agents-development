"""Provider boundary. No transport or vendor-specific formats in the engine."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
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

    def fit_context(self, limit: int) -> tuple["Request", int]:
        """Count model input characters after hooks. Drop only whole history pairs."""
        size = len(self.instructions) + len(self.question)
        for tool in self.tools:
            size += len(tool.name) + len(tool.description)
            size += len(json.dumps(tool.schema(), ensure_ascii=False))
        for item in self.observations:
            call = item.call
            size += len(call.name) + len(call.call_id or "") + len(item.result)
            size += len(json.dumps(dict(call.arguments), ensure_ascii=False))
        if size > limit:
            raise ProviderFailure("context_limit")
        for index in range(len(self.history) - 1, -1, -1):
            pair = self.history[index]
            length = len(pair.question) + len(pair.answer)
            if size + length > limit:
                return replace(self, history=self.history[index + 1 :]), size
            size += length
        return self, size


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
