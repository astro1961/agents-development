"""OpenAI-compatible Chat Completions transport and NVIDIA NIM defaults."""

import json
import re
import time
from collections.abc import Callable
from dataclasses import replace
from http.client import HTTPConnection, HTTPResponse, HTTPSConnection
from typing import Any

from .config import DEFAULT_MODEL, Model, endpoint
from .credentials import CLOUDFLARE, NVIDIA, credential
from .observability import LOG
from .providers import Answer, ModelResponse, ProviderFailure, Request, ToolBatch
from .tools import ToolCall

MODEL = DEFAULT_MODEL
_READONLY_BATCH_TOOLS = frozenset(
    {"calculate", "search_demo_jobs", "memory_search", "web_search", "web_extract"}
)


def _tool_messages(request: Request) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    # Workers Llama can request a batch but rejects it in the next prompt.
    single = request.model.name == "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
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
        if (
            single
            or item.batch is None
            or i == 0
            or request.observations[i - 1].batch != item.batch
        ):
            actions: list[dict[str, Any]] = []
            # Workers AI requires a string even for a tool-only assistant message.
            messages.append({"role": "assistant", "content": "", "tool_calls": actions})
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
    if thinking is not None and thinking != "auto":
        if model.base_url is None:
            body["chat_template_kwargs"] = {"enable_thinking": thinking not in (False, "off")}
        else:
            body["reasoning_effort"] = (
                "none" if thinking in (False, "off") else "medium" if thinking is True else thinking
            )
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.schema(),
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


def _normalize_batch(
    batch: tuple[ToolCall, ...], *, workers_ai: bool
) -> tuple[ToolCall, ...] | None:
    ids = [call.call_id for call in batch if call.call_id]
    if len(set(ids)) == len(ids):
        return batch
    if (
        not workers_ai
        or any(call.name not in _READONLY_BATCH_TOOLS for call in batch)
        or len({(c.name, json.dumps(dict(c.arguments), sort_keys=True)) for c in batch})
        != len(batch)
    ):
        return None
    seen: set[str] = set()
    cleaned: list[ToolCall] = []
    for call in batch:
        if call.call_id and call.call_id in seen:
            cleaned.append(replace(call, call_id=None))
        else:
            if call.call_id:
                seen.add(call.call_id)
            cleaned.append(call)
    return tuple(cleaned)


def decode(raw: bytes, *, reasoning_chars: int = 0, workers_ai: bool = False) -> ModelResponse:
    counts: dict[str, int] = {}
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
        if counts:
            LOG.info("model_usage", extra=counts)
        if reason == "length":
            return ModelResponse(None, counts, reason, reasoning_chars)
        calls = message.get("tool_calls")
        content = message.get("content")
        empty_text = content is None or (isinstance(content, str) and not content.strip())
        if not calls and reason == "stop":
            if isinstance(content, str) and content.strip():
                return ModelResponse(Answer(content), counts, reason, reasoning_chars)
        if (
            isinstance(calls, list)
            and calls
            and (reason == "tool_calls" or (reason == "stop" and empty_text))
        ):
            batch = tuple(_call(call) for call in calls)
            normalized = _normalize_batch(batch, workers_ai=workers_ai)
            if normalized is None:
                raise ProviderFailure(
                    "invalid_response", usage=counts, reasoning_chars=reasoning_chars
                )
            return ModelResponse(
                normalized[0] if len(normalized) == 1 else ToolBatch(normalized),
                counts,
                "tool_calls",
                reasoning_chars,
            )
    except ProviderFailure as exc:
        if counts and not exc.usage:
            raise ProviderFailure(
                exc.status, usage=counts, reasoning_chars=reasoning_chars
            ) from None
        raise
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        pass
    raise ProviderFailure("invalid_response", usage=counts, reasoning_chars=reasoning_chars)


def read_stream(
    response: HTTPResponse,
    emit: Callable[[str], None],
    deadline: float,
    *,
    workers_ai: bool = False,
) -> ModelResponse:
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
            text = delta.get("content")
            if workers_ai and type(text) is int:
                text = str(text)
            if text is not None and text != "":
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
            json.dumps(result).encode(),
            reasoning_chars=reasoning_chars,
            workers_ai=workers_ai,
        )
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        raise ProviderFailure("invalid_response") from None


class OpenAICompatibleProvider:
    def __init__(
        self,
        base_url: str,
        key: str = "",
        *,
        emit: Callable[[str], None] | None = None,
    ) -> None:
        self.url = endpoint(base_url)
        self._key = key
        self.emit = emit

    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        start = time.monotonic()
        transport = HTTPSConnection if self.url.scheme == "https" else HTTPConnection
        conn = transport(self.url.netloc, timeout=timeout)
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        status = 0
        LOG.info("model_request")
        try:
            body = payload(request)
            if self.emit:
                body.update(stream=True, stream_options={"include_usage": True})
            conn.request(
                "POST",
                self.url.path.rstrip("/") + "/chat/completions",
                json.dumps(body).encode(),
                headers,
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
                    response,
                    self.emit,
                    start + timeout,
                    workers_ai=self.url.hostname == "api.cloudflare.com",
                )
            raw = response.read(1048577)
            if len(raw) > 1048576:
                raise ProviderFailure("invalid_response")
            return decode(raw, workers_ai=self.url.hostname == "api.cloudflare.com")
        finally:
            conn.close()
            LOG.info(
                "model_finished",
                extra={"status": status, "duration_ms": int((time.monotonic() - start) * 1000)},
            )


class NVIDIAProvider(OpenAICompatibleProvider):
    def __init__(self, key: str, *, emit: Callable[[str], None] | None = None) -> None:
        super().__init__(NVIDIA, key, emit=emit)


def compatible_provider(
    model: Model, *, emit: Callable[[str], None] | None = None
) -> OpenAICompatibleProvider | None:
    if not model.base_url:
        raise ValueError("Missing base_url")
    url = model.base_url
    key = credential(url, model.api_key_env) if model.api_key_env else ""
    if model.api_key_env and not key:
        return None
    if url == CLOUDFLARE:
        account = credential(url, "CLOUDFLARE_ACCOUNT_ID")
        if not re.fullmatch("[a-fA-F0-9]{32}", account) or not key:
            return None
        url = url.format(account_id=account)
    return OpenAICompatibleProvider(url, key, emit=emit)
