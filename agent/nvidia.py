"""NVIDIA NIM Chat Completions adapter."""

import json
import time
from collections.abc import Callable
from http.client import HTTPResponse, HTTPSConnection
from typing import Any

from .observability import LOG
from .providers import Answer, ProviderFailure, Request
from .tools import ToolCall

MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"


def payload(request: Request) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": request.instructions}]
    for turn in request.history:
        messages.append({"role": "user", "content": turn.question})
        messages.append({"role": "assistant", "content": turn.answer})
    messages.append({"role": "user", "content": request.question})
    for item in request.observations:
        call = item.call
        function = {"name": call.name, "arguments": json.dumps(dict(call.arguments))}
        action = {"id": call.call_id, "type": "function", "function": function}
        messages.append({"role": "assistant", "content": None, "tool_calls": [action]})
        messages.append({"role": "tool", "tool_call_id": call.call_id, "content": item.result})
    body: dict[str, Any] = {"model": MODEL, "messages": messages, "max_tokens": 2048}
    if request.final_only:
        body["chat_template_kwargs"] = {"enable_thinking": False}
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


def decode(raw: bytes, record: Callable[[dict[str, int]], None] | None = None) -> Answer | ToolCall:
    try:
        data = json.loads(raw)
        usage = data.get("usage") or {}
        counts = {
            k: usage[k]
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            if type(usage.get(k)) is int and usage[k] >= 0
        }
        if record:
            record(counts)
        if counts:
            LOG.info("nvidia_usage", extra=counts)
        choice = data["choices"][0]
        message = choice["message"]
        calls = message.get("tool_calls")
        if not calls and choice["finish_reason"] == "stop":
            answer = message["content"]
            if isinstance(answer, str) and answer.strip():
                return Answer(answer)
        if choice["finish_reason"] == "tool_calls" and isinstance(calls, list):
            (call,) = calls
            function = call["function"]
            name, identifier = function["name"], call["id"]
            args = json.loads(function["arguments"])
            if (
                call["type"] == "function"
                and isinstance(args, dict)
                and isinstance(name, str)
                and name
                and isinstance(identifier, str)
                and identifier
            ):
                return ToolCall(name, args, identifier)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        pass
    raise ProviderFailure("invalid_response")


def read_stream(
    response: HTTPResponse,
    emit: Callable[[str], None],
    usage: Callable[[dict[str, int]], None],
    deadline: float,
) -> Answer | ToolCall:
    content: list[str] = []
    name = identifier = arguments = ""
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
            if text := delta.get("content"):
                if not isinstance(text, str):
                    raise ProviderFailure("invalid_response")
                content.append(text)
                emit(text)
            if calls := delta.get("tool_calls"):
                (call,) = calls
                if call.get("index", 0) != 0 or call.get("type", "function") != "function":
                    raise ProviderFailure("invalid_response")
                identifier += call.get("id") or ""
                function = call.get("function") or {}
                name += function.get("name") or ""
                arguments += function.get("arguments") or ""
        message: dict[str, Any] = {"content": "".join(content)}
        if identifier or name or arguments:
            message["tool_calls"] = [
                {
                    "type": "function",
                    "id": identifier,
                    "function": {"name": name, "arguments": arguments},
                }
            ]
        result = {"choices": [{"message": message, "finish_reason": finish}], "usage": counts}
        return decode(json.dumps(result).encode(), usage)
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

    def complete(self, request: Request, *, timeout: float) -> Answer | ToolCall:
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
                return read_stream(response, self.emit, self.usage, start + timeout)
            raw = response.read(1048577)
            if len(raw) > 1048576:
                raise ProviderFailure("invalid_response")
            return decode(raw, self.usage)
        finally:
            conn.close()
            LOG.info(
                "nvidia_finished",
                extra={"status": status, "duration_ms": int((time.monotonic() - start) * 1000)},
            )
