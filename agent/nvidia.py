"""NVIDIA NIM Chat Completions adapter."""

import json
import time
from collections.abc import Callable
from http.client import HTTPResponse, HTTPSConnection
from typing import Any

from .config import DEFAULT_MODEL
from .observability import LOG
from .providers import Answer, Decision, ProviderFailure, Request, ResponseInfo, ToolBatch
from .tools import ToolCall

MODEL = DEFAULT_MODEL


def _tool_messages(request: Request) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    reserved = {o.call.call_id for o in request.observations}
    used: set[str] = set()
    for i, item in enumerate(request.observations):
        call = item.call
        identifier = call.call_id
        if not identifier or identifier in used:
            identifier = f"local_{i + 1}"
            while identifier in reserved or identifier in used:
                identifier += "_"
        used.add(identifier)
        if item.batch is None or i == 0 or request.observations[i - 1].batch != item.batch:
            actions: list[dict[str, Any]] = []
            messages.append({"role": "assistant", "content": None, "tool_calls": actions})
        function = {"name": call.name, "arguments": json.dumps(dict(call.arguments))}
        actions.append({"id": identifier, "type": "function", "function": function})
        messages.append({"role": "tool", "tool_call_id": identifier, "content": item.result})
    return messages


def payload(request: Request) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": request.instructions}]
    for turn in request.history:
        messages.append({"role": "user", "content": turn.question})
        messages.append({"role": "assistant", "content": turn.answer})
    messages.append({"role": "user", "content": request.question})
    messages.extend(_tool_messages(request))
    model = request.model
    body: dict[str, Any] = {
        "model": model.name,
        "messages": messages,
        "max_tokens": model.max_tokens,
    }
    if model.temperature is not None:
        body["temperature"] = model.temperature
    thinking = (
        model.final_thinking
        if request.final_only and model.final_thinking is not None
        else model.thinking
    )
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": {
                        "type": "object",
                        "properties": {key: {"type": "string"} for key in spec.parameters},
                        "required": list(spec.parameters),
                        "additionalProperties": False,
                    },
                },
            }
            for spec in request.tools
        ]
    return body


def _call(call: dict[str, Any]) -> ToolCall:
    function = call["function"]
    name, identifier = function["name"], call.get("id")
    args = json.loads(function["arguments"])
    if (
        call["type"] != "function"
        or not isinstance(args, dict)
        or not isinstance(name, str)
        or not name.strip()
        or (identifier is not None and (not isinstance(identifier, str) or not identifier.strip()))
    ):
        raise ProviderFailure("invalid_response")
    return ToolCall(name, args, identifier)


def _reasoning_size(message: dict[str, Any]) -> int:
    value = message.get("reasoning_content")
    return len(value) if isinstance(value, str) else 0


def decode(
    raw: bytes,
    record: Callable[[dict[str, int]], None] | None = None,
    *,
    report: Callable[[ResponseInfo], None] | None = None,
    reasoning_chars: int = 0,
) -> Decision:
    try:
        data = json.loads(raw)
        usage = data.get("usage") or {}
        counts = {
            k: usage[k]
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            if type(usage.get(k)) is int and usage[k] >= 0
        }
        details = usage.get("completion_tokens_details") or {}
        tokens = details.get("reasoning_tokens")
        if type(tokens) is int and tokens >= 0:
            counts["reasoning_tokens"] = tokens
        choice = data["choices"][0]
        message = choice.get("message") or {}
        reason = choice["finish_reason"]
        reasoning_chars += _reasoning_size(message)
        if reasoning_chars:
            counts["reasoning_chars"] = reasoning_chars
        if record:
            record(counts)
        if counts:
            LOG.info("nvidia_usage", extra=counts)
        if report and reason in ("stop", "tool_calls", "length"):
            report(ResponseInfo(reason, counts))
        if reason == "length":
            raise ProviderFailure("output_limit")
        calls = message.get("tool_calls")
        if not calls and reason == "stop":
            answer = message["content"]
            if isinstance(answer, str) and answer.strip():
                return Answer(answer)
        if reason == "tool_calls" and isinstance(calls, list) and calls:
            batch = tuple(_call(call) for call in calls)
            ids = [call.call_id for call in batch if call.call_id]
            if len(set(ids)) != len(ids):
                raise ProviderFailure("invalid_response")
            return batch[0] if len(batch) == 1 else ToolBatch(batch)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        pass
    raise ProviderFailure("invalid_response")


def read_stream(
    response: HTTPResponse,
    emit: Callable[[str], None],
    usage: Callable[[dict[str, int]], None],
    deadline: float,
    *,
    report: Callable[[ResponseInfo], None] | None = None,
) -> Decision:
    content: list[str] = []
    fragments: dict[int, dict[str, Any]] = {}
    reasoning_chars = 0
    finish = None
    counts: dict[str, int] = {}
    remaining = 1048576
    try:
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError
            line = response.readline(remaining + 1)
            remaining -= len(line)
            if not line or remaining < 0:
                raise ProviderFailure("invalid_response")
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            if "error" in event:
                raise ProviderFailure("provider_error")
            if event.get("usage"):
                counts = event["usage"]
            if not event.get("choices"):
                continue
            choice = event["choices"][0]
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            reasoning_chars += _reasoning_size(delta)
            if text := delta.get("content"):
                if not isinstance(text, str):
                    raise ProviderFailure("invalid_response")
                content.append(text)
                emit(text)
            for call in delta.get("tool_calls") or ():
                index = call.get("index", 0)
                if (
                    type(index) is not int
                    or index < 0
                    or call.get("type", "function") != "function"
                ):
                    raise ProviderFailure("invalid_response")
                entry = fragments.setdefault(
                    index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                entry["id"] += call.get("id") or ""
                function = call.get("function") or {}
                for key in ("name", "arguments"):
                    entry["function"][key] += function.get(key) or ""
        message: dict[str, Any] = {"content": "".join(content)}
        if fragments:
            calls = [fragments[i] for i in range(len(fragments))]
            for fragment in calls:
                if not fragment["id"]:
                    fragment["id"] = None
            message["tool_calls"] = calls
        result = {"choices": [{"message": message, "finish_reason": finish}], "usage": counts}
        return decode(
            json.dumps(result).encode(), usage, report=report, reasoning_chars=reasoning_chars
        )
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        raise ProviderFailure("invalid_response") from None


class NVIDIAProvider:
    def __init__(
        self,
        key: str,
        *,
        emit: Callable[[str], None] | None = None,
        usage: Callable[[dict[str, int]], None] = lambda _: None,
    ) -> None:
        self._key = key
        self.emit = emit
        self.usage = usage
        self.last_response: ResponseInfo | None = None

    def _record(self, info: ResponseInfo) -> None:
        self.last_response = info

    def complete(self, request: Request, *, timeout: float) -> Decision:
        self.last_response = None
        start = time.monotonic()
        conn = HTTPSConnection("integrate.api.nvidia.com", timeout=timeout)
        status = 0
        LOG.info("nvidia_request")
        try:
            body = payload(request)
            if self.emit:
                body.update(stream=True, stream_options={"include_usage": True})
            conn.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(body).encode(),
                {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
            )
            response = conn.getresponse()
            status = response.status
            if status in (401, 403):
                raise ProviderFailure("auth_error")
            if status == 429:
                raise ProviderFailure("rate_limit")
            if status in (408, 504):
                raise TimeoutError
            if status != 200:
                raise ProviderFailure("provider_error")
            if self.emit:
                return read_stream(
                    response, self.emit, self.usage, start + timeout, report=self._record
                )
            raw = response.read(1048577)
            if len(raw) > 1048576:
                raise ProviderFailure("invalid_response")
            return decode(raw, self.usage, report=self._record)
        finally:
            conn.close()
            LOG.info(
                "nvidia_finished",
                extra={"status": status, "duration_ms": int((time.monotonic() - start) * 1000)},
            )
