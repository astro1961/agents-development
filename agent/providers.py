"""Provider boundary. No transport or vendor-specific formats in the engine."""

import json
import re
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

    require_history: bool = False

    def select_history(self, capacity: int, costs: list[int]) -> tuple["Request", int]:
        """Preserve chronology. Prefer term overlap, then recent complete turns."""
        if sum(costs) <= capacity:
            return self, sum(costs)
        if self.require_history:
            raise ProviderFailure("context_limit")

        def words(text: str) -> set[str]:
            return set(re.findall(r"[^\W_]{3,}|[0-9]+", text.casefold()))

        query = words(self.question)

        def score(i: int) -> tuple[int, int]:
            turn = self.history[i]
            return len(query & words(turn.question + " " + turn.answer)), i

        selected = []
        used = 0
        for i in sorted(range(len(costs)), key=score, reverse=True):
            if used + costs[i] <= capacity:
                selected.append(i)
                used += costs[i]
        return replace(self, history=tuple(self.history[i] for i in sorted(selected))), used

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
        costs = [len(pair.question) + len(pair.answer) for pair in self.history]
        fitted, used = self.select_history(limit - size, costs)
        return fitted, size + used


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
    def __init__(
        self,
        status: str,
        *,
        usage: dict[str, int] | None = None,
        reasoning_chars: int = 0,
    ) -> None:
        super().__init__(status)
        self.status = status
        self.usage = dict(usage) if usage else {}
        self.reasoning_chars = reasoning_chars


class Provider(Protocol):
    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        """Return the next decision within the remaining task budget in seconds."""
        ...
