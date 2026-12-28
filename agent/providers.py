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

        selected: list[int] = []
        used = 0
        last_idx = len(costs) - 1
        if last_idx >= 0 and costs[last_idx] <= capacity:
            selected.append(last_idx)
            used += costs[last_idx]
        for i in sorted(range(len(costs)), key=score, reverse=True):
            if i == last_idx and last_idx in selected:
                continue
            if used + costs[i] <= capacity:
                selected.append(i)
                used += costs[i]
        return replace(self, history=tuple(self.history[i] for i in sorted(selected))), used

    def fit_context(self, limit: int) -> tuple["Request", int]:
        """Count model input characters after hooks. Trim older observations, then history pairs."""
        base_size = len(self.instructions) + len(self.question)
        for tool in self.tools:
            base_size += len(tool.name) + len(tool.description)
            base_size += len(json.dumps(tool.schema(), ensure_ascii=False))

        def _obs_cost(item: Observation) -> int:
            call = item.call
            return (
                len(call.name)
                + len(call.call_id or "")
                + len(item.result)
                + len(json.dumps(dict(call.arguments), ensure_ascii=False))
            )

        def _compact_obs(item: Observation, *, head_len: int, tail_len: int) -> str:
            text = item.result
            marker = f"\n… [сокращено по лимиту контекста; повтори {item.call.name}] …\n"
            min_gain = head_len + tail_len + len(marker) + 20
            if len(text) <= min_gain:
                return text
            head = text[:head_len].rstrip()
            tail = text[-tail_len:].lstrip()
            non_empty = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if non_empty and non_empty[-1] not in tail:
                last_line = non_empty[-1][:tail_len]
                tail = (
                    tail[: max(0, tail_len - len(last_line) - 1)].rstrip() + "\n" + last_line
                ).strip()
            compacted = head + marker + tail
            return compacted if len(compacted) < len(text) else text

        observations = list(self.observations)
        size = base_size + sum(_obs_cost(item) for item in observations)
        if size > limit and len(observations) > 1:
            # Keep the most recent observation intact; preserve head + tail of older ones.
            for head_len, tail_len in ((120, 120), (60, 80)):
                for idx in range(len(observations) - 1):
                    if size <= limit:
                        break
                    obs = observations[idx]
                    compacted = _compact_obs(obs, head_len=head_len, tail_len=tail_len)
                    if len(compacted) < len(obs.result):
                        size -= len(obs.result) - len(compacted)
                        observations[idx] = replace(obs, result=compacted)
                if size <= limit:
                    break
        if size > limit:
            raise ProviderFailure("context_limit")
        trimmed = (
            replace(self, observations=tuple(observations))
            if tuple(observations) != self.observations
            else self
        )
        costs = [len(pair.question) + len(pair.answer) for pair in trimmed.history]
        fitted, used = trimmed.select_history(limit - size, costs)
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
