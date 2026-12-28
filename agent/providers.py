"""Provider boundary: unified chat messages, requests, and context trimming."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

from .config import Model
from .tools import ToolCall, ToolSpec


@dataclass(frozen=True)
class Turn:
    """User/assistant text pair stored in on-disk Markdown session archives."""

    question: str
    answer: str


@dataclass(frozen=True)
class Message:
    """Single message in the live session transcript."""

    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str = ""
    tool_name: str = ""
    error: bool = False


def _message_cost(msg: Message) -> int:
    cost = len(msg.content) + len(msg.tool_call_id) + len(msg.tool_name)
    for call in msg.tool_calls:
        args = dict(call.arguments) if isinstance(call.arguments, Mapping) else {}
        cost += (
            len(call.name)
            + len(call.call_id or "")
            + len(json.dumps(args, ensure_ascii=False, default=str))
        )
    return cost


def _compact_tool_text(text: str, tool_name: str, *, head_len: int, tail_len: int) -> str:
    label = tool_name or "инструмент"
    marker = f"\n… [сокращено по лимиту контекста; повтори {label}] …\n"
    min_gain = head_len + tail_len + len(marker) + 20
    if len(text) <= min_gain:
        return text
    head = text[:head_len].rstrip()
    tail = text[-tail_len:].lstrip()
    non_empty = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if non_empty and non_empty[-1] not in tail:
        last_line = non_empty[-1][:tail_len]
        tail = (tail[: max(0, tail_len - len(last_line) - 1)].rstrip() + "\n" + last_line).strip()
    compacted = head + marker + tail
    return compacted if len(compacted) < len(text) else text


def group_turns(messages: tuple[Message, ...] | list[Message]) -> list[list[Message]]:
    """Split messages into atomic turn groups starting at each user message."""
    groups: list[list[Message]] = []
    for msg in messages:
        if msg.role == "user" or not groups:
            groups.append([msg])
        else:
            groups[-1].append(msg)
    return groups


@dataclass(frozen=True)
class Request:
    instructions: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...] = ()
    final_only: bool = False
    model: Model = Model()
    demo_query: Callable[[str], "Answer | ToolCall"] | None = field(
        default=None, repr=False, compare=False
    )

    def fit_context(self, limit: int) -> tuple["Request", int]:
        """Trim old tool results to head+tail stubs, then drop oldest complete turns."""
        base_size = len(self.instructions)
        for tool in self.tools:
            base_size += len(tool.name) + len(tool.description)
            base_size += len(json.dumps(tool.schema(), ensure_ascii=False))

        msgs = list(self.messages)
        size = base_size + sum(_message_cost(m) for m in msgs)
        if size <= limit:
            return self, size

        # 1. Compact older tool outputs (preserve the most recent tool message intact).
        tool_indices = [i for i, m in enumerate(msgs) if m.role == "tool"]
        if len(tool_indices) > 1:
            for head_len, tail_len in ((160, 160), (80, 100)):
                for idx in tool_indices[:-1]:
                    if size <= limit:
                        break
                    msg = msgs[idx]
                    compacted = _compact_tool_text(
                        msg.content, msg.tool_name, head_len=head_len, tail_len=tail_len
                    )
                    if len(compacted) < len(msg.content):
                        size -= len(msg.content) - len(compacted)
                        msgs[idx] = replace(msg, content=compacted)
                if size <= limit:
                    break

        # 2. Drop oldest complete turns while keeping at least the latest turn.
        if size > limit:
            groups = group_turns(msgs)
            while len(groups) > 1 and size > limit:
                dropped = groups.pop(0)
                size -= sum(_message_cost(m) for m in dropped)
            msgs = [m for g in groups for m in g]

        # 3. Last resort: compact even the latest tool message if it alone overflows.
        if size > limit and msgs:
            for idx in range(len(msgs)):
                if size <= limit:
                    break
                msg = msgs[idx]
                if msg.role == "tool":
                    compacted = _compact_tool_text(
                        msg.content, msg.tool_name, head_len=120, tail_len=120
                    )
                    if len(compacted) < len(msg.content):
                        size -= len(msg.content) - len(compacted)
                        msgs[idx] = replace(msg, content=compacted)

        if size > limit:
            raise ProviderFailure("context_limit")
        trimmed = replace(self, messages=tuple(msgs)) if tuple(msgs) != self.messages else self
        return trimmed, size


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
    def complete(self, request: Request, *, timeout: float) -> ModelResponse | Decision: ...
