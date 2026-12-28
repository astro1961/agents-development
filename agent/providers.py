"""Provider boundary: unified chat messages, requests, and context trimming."""

import json
import re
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


def message_cost(msg: Message) -> int:
    cost = len(msg.content) + len(msg.tool_call_id) + len(msg.tool_name)
    for call in msg.tool_calls:
        args = dict(call.arguments) if isinstance(call.arguments, Mapping) else {}
        cost += (
            len(call.name)
            + len(call.call_id or "")
            + len(call.google_thought_signature or "")
            + len(json.dumps(args, ensure_ascii=False, default=str))
        )
    return cost


_NUMBERED = re.compile(r"^([1-9][0-9]{0,6}): (.*)$", re.MULTILINE)
_WORD = re.compile(r"\w{3,}")


def _fold_runs(text: str) -> str:
    """Encode consecutive identical numbered file rows without changing their contents."""
    prefix, opening, rest = text.partition("\n<file_data>\n")
    body, closing, suffix = rest.rpartition("\n</file_data>")
    if not opening or not closing:
        return text
    rows = body.split("\n")
    out: list[str] = []
    i = 0
    while i < len(rows):
        row = rows[i]
        i += 1
        if match := _NUMBERED.fullmatch(row):
            first = last = int(match[1])
            value = match[2]
            start = i - 1
            while i < len(rows) and rows[i] == f"{last + 1}: {value}":
                last += 1
                i += 1
            if last > first:
                folded = f"{first}–{last} (одинаковые): {value}"
                if len(folded) < sum(len(s) + 1 for s in rows[start:i]) - 1:
                    out.append(folded)
                else:
                    out.extend(rows[start:i])
                continue
        out.append(row)
    return prefix + opening + "\n".join(out) + closing + suffix


def fold_file_repeats(messages: list[Message]) -> int:
    """Compact in place before losing any evidence. Return the exact character saving."""
    saved = 0
    for index, msg in enumerate(messages):
        if msg.role == "tool" and msg.tool_name == "file_read" and not msg.error:
            text = _fold_runs(msg.content)
            if len(text) < len(msg.content):
                messages[index] = replace(msg, content=text)
                saved += len(msg.content) - len(text)
    return saved


def _file_excerpt(text: str, question: str, head: str, tail: str) -> str:
    """Use spare tail space for one complete line, preferring matches to the question."""
    closing = text.rfind("\n</file_data>")
    if closing < 0 or "<file_data>" not in head:
        return tail
    # Protect the last file row and the end of the untrusted-data block.
    keep = max(80, len(text) - text.rfind("\n", 0, closing))
    room = len(tail) - keep - len("\n…\n")
    if room <= 0:
        return tail
    terms = set(_WORD.findall(question.casefold()))
    best: tuple[int, int] | None = None
    selected = ""
    for match in _NUMBERED.finditer(text):
        if match.start() < len(head) or match.end() > len(text) - keep:
            continue
        if len(match[0]) > room or not match[2].strip():
            continue
        overlap = len(terms.intersection(_WORD.findall(match[2].casefold())))
        score = (overlap, -abs(match.start() + match.end() - len(text)))
        if best is None or score > best:
            best, selected = score, match[0]
    return selected + "\n…\n" + tail[-keep:].lstrip() if selected else tail


def compact_tool_text(
    text: str, tool_name: str, *, head_len: int, tail_len: int, question: str = ""
) -> str:
    label = tool_name or "инструмент"
    marker = f"\n… [сокращено по лимиту контекста; повтори {label}] …\n"
    min_gain = head_len + tail_len + len(marker) + 20
    if len(text) <= min_gain:
        return text
    stripped = text.rstrip()
    head = text[:head_len].rstrip()
    tail = stripped[-tail_len:].lstrip()
    if tool_name == "file_read" and marker not in text:
        tail = _file_excerpt(stripped, question, head, tail)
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
        """Fold repeated file lines before shortening results or dropping whole turns."""
        base_size = len(self.instructions)
        for tool in self.tools:
            base_size += len(tool.name) + len(tool.description)
            base_size += len(json.dumps(tool.schema(), ensure_ascii=False))

        msgs = list(self.messages)
        size = base_size + sum(message_cost(m) for m in msgs)
        if size <= limit:
            return self, size
        size -= fold_file_repeats(msgs)
        question = next((m.content for m in reversed(msgs) if m.role == "user"), "")

        # 1. Compact older tool outputs (preserve the most recent tool message intact).
        tool_indices = [i for i, m in enumerate(msgs) if m.role == "tool"]
        if len(tool_indices) > 1:
            for head_len, tail_len in ((160, 160), (80, 100)):
                for idx in tool_indices[:-1]:
                    if size <= limit:
                        break
                    msg = msgs[idx]
                    compacted = compact_tool_text(
                        msg.content,
                        msg.tool_name,
                        head_len=head_len,
                        tail_len=tail_len,
                        question=question,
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
                size -= sum(message_cost(m) for m in dropped)
            msgs = [m for g in groups for m in g]

        # 3. Last resort: compact even the latest tool message if it alone overflows.
        if size > limit and msgs:
            for idx in range(len(msgs)):
                if size <= limit:
                    break
                msg = msgs[idx]
                if msg.role == "tool":
                    compacted = compact_tool_text(
                        msg.content, msg.tool_name, head_len=120, tail_len=120, question=question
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
