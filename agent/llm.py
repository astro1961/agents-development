"""OpenAI-compatible Chat Completions transport and NVIDIA NIM defaults."""

import json
import re
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from http.client import (
    BadStatusLine,
    HTTPConnection,
    HTTPException,
    HTTPResponse,
    HTTPSConnection,
    RemoteDisconnected,
)
from typing import Any

from .config import Model, endpoint, load_registry
from .credentials import credential, normalize_url
from .observability import LOG
from .ollama import Ollama
from .providers import Answer, EmptyCompletion, ModelResponse, ProviderFailure, Request, ToolBatch
from .tools import LAYOUT_TOOLS, ToolCall, unique_fields

_READONLY_BATCH_TOOLS = frozenset(
    {"calculate", "search_demo_jobs", "memory_search", "web_search", "web_extract"}
)


def _wire_arguments(call: ToolCall) -> str:
    args: dict[str, object] = dict(call.arguments)
    spec = args.get("spec")
    if call.name in LAYOUT_TOOLS and isinstance(spec, str):
        try:
            value = json.loads(spec, object_pairs_hook=unique_fields)
            if isinstance(value, dict):
                args["spec"] = value
        except (ValueError, RecursionError):
            pass  # A rejected tool call may still be in the transcript.
    return json.dumps(args, ensure_ascii=False)


def _serialize_messages(request: Request) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": request.instructions}]
    # Workers Llama can request a batch but rejects multi-call tool turns in follow-up prompts.
    single = request.model.name == "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    src = request.messages
    i = 0
    while i < len(src):
        msg = src[i]
        if msg.role == "user":
            messages.append({"role": "user", "content": msg.content})
            i += 1
            continue
        if msg.role == "assistant" and msg.tool_calls:
            # Collect following tool messages matching this assistant tool_calls turn.
            j = i + 1
            tool_replies: list[tuple[str, str]] = []
            while j < len(src) and src[j].role == "tool":
                tool_replies.append((src[j].tool_call_id, src[j].content))
                j += 1
            if single and len(msg.tool_calls) > 1:
                by_id = dict(tool_replies)
                for idx, call in enumerate(msg.tool_calls):
                    cid = call.call_id or f"call_{i}_{idx}"
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.content if idx == 0 else "",
                            "tool_calls": [
                                {
                                    "id": cid,
                                    "type": "function",
                                    "function": {
                                        "name": call.name,
                                        "arguments": _wire_arguments(call),
                                    },
                                }
                            ],
                        }
                    )
                    messages.append(
                        {"role": "tool", "tool_call_id": cid, "content": by_id.get(cid, "")}
                    )
            else:
                actions: list[dict[str, Any]] = [
                    {
                        "id": call.call_id or f"call_{i}_{idx}",
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": _wire_arguments(call),
                        },
                    }
                    for idx, call in enumerate(msg.tool_calls)
                ]
                gemini_url = load_registry().providers["gemini"].base_url or ""
                if request.model.base_url and normalize_url(
                    request.model.base_url
                ) == normalize_url(gemini_url):
                    for action, call in zip(actions, msg.tool_calls, strict=True):
                        if call.google_thought_signature:
                            action["extra_content"] = {
                                "google": {"thought_signature": call.google_thought_signature}
                            }
                messages.append(
                    {"role": "assistant", "content": msg.content, "tool_calls": actions}
                )
                for cid, content in tool_replies:
                    messages.append({"role": "tool", "tool_call_id": cid, "content": content})
            i = j
            continue
        if msg.role == "assistant":
            messages.append({"role": "assistant", "content": msg.content})
            i += 1
            continue
        messages.append(
            {
                "role": "tool",
                "tool_call_id": msg.tool_call_id or f"tool_{i}",
                "content": msg.content,
            }
        )
        i += 1
    return messages


def _base_payload(request: Request) -> dict[str, Any]:
    messages = _serialize_messages(request)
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
    return body


def payload(request: Request) -> dict[str, Any]:
    body = _base_payload(request)
    if request.tools:
        body["tools"] = [tool.function_definition() for tool in request.tools]
    return body


def payload_size(request: Request) -> int:
    """UTF-8 size of payload(request) before adding transport-specific fields."""
    body = _base_payload(request)
    extra = 0
    if request.tools:
        # Let JSON encode all separators. Each zero stands for one byte of its definition.
        body["tools"] = [0] * len(request.tools)
        extra = sum(tool.function_bytes - 1 for tool in request.tools)
    return len(json.dumps(body, ensure_ascii=False).encode("utf-8")) + extra


def _call(call: dict[str, Any]) -> ToolCall:
    function = call["function"]
    name, identifier = function["name"], call.get("id")
    layout = isinstance(name, str) and name in LAYOUT_TOOLS
    args = json.loads(function["arguments"], object_pairs_hook=unique_fields if layout else None)
    if (
        call["type"] != "function"
        or not isinstance(args, dict)
        or not isinstance(name, str)
        or not name.strip()
        or (identifier is not None and (not isinstance(identifier, str) or not identifier.strip()))
    ):
        raise ProviderFailure("invalid_response")
    if layout and isinstance(args.get("spec"), dict):
        # Keep internal calls scalar so approval, validation and recovery share one format.
        args["spec"] = json.dumps(
            args["spec"], ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
    signature = ((call.get("extra_content") or {}).get("google") or {}).get("thought_signature")
    return ToolCall(name, args, identifier, signature if isinstance(signature, str) else None)


def _reasoning_text(message: dict[str, Any]) -> str:
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _reasoning_size(message: dict[str, Any]) -> int:
    return len(_reasoning_text(message))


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


def _parse_usage(raw_usage: object) -> dict[str, int]:
    if not isinstance(raw_usage, dict):
        return {}
    counts = {
        k: raw_usage[k]
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        if type(raw_usage.get(k)) is int and raw_usage[k] >= 0
    }
    details = raw_usage.get("completion_tokens_details")
    if isinstance(details, dict):
        tokens = details.get("reasoning_tokens")
        if type(tokens) is int and tokens >= 0:
            counts["reasoning_tokens"] = tokens
    return counts


def _set_timeout(sock: object, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    if isinstance(sock, socket.socket):
        sock.settimeout(remaining)


def _read_body(response: HTTPResponse, sock: object, deadline: float) -> bytes:
    if not isinstance(response, HTTPResponse):
        raw = response.read(1048577)
        if len(raw) > 1048576:
            raise ProviderFailure("invalid_response")
        return raw
    buf = bytearray()
    while len(buf) <= 1048576:
        _set_timeout(sock, deadline)
        chunk = response.read1(min(65536, 1048577 - len(buf)))
        if not chunk:
            break
        buf.extend(chunk)
    if len(buf) > 1048576:
        raise ProviderFailure("invalid_response")
    return bytes(buf)


def _drain_stream_tail(response: HTTPResponse, sock: object, deadline: float) -> bool:
    if response.isclosed():
        return True
    drain_deadline = min(deadline, time.monotonic() + 0.1)
    drained = 0
    try:
        while not response.isclosed() and drained < 4096:
            remaining = drain_deadline - time.monotonic()
            if remaining <= 0:
                return False
            if isinstance(sock, socket.socket):
                sock.settimeout(remaining)
            chunk = response.read1(4096 - drained)
            if not chunk:
                break
            drained += len(chunk)
        return response.isclosed()
    except (TimeoutError, OSError, HTTPException):
        return False


def _iter_sse_lines(
    response: HTTPResponse, sock: object, deadline: float, limit: int
) -> Iterator[bytes]:
    remaining = limit
    if isinstance(response, HTTPResponse):
        buf = bytearray()
        while True:
            nl = buf.find(b"\n")
            if nl != -1:
                line = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                yield line
                continue
            _set_timeout(sock, deadline)
            chunk = response.read1(min(65536, remaining + 1))
            if not chunk:
                if buf:
                    yield bytes(buf)
                return
            remaining -= len(chunk)
            if remaining < 0:
                raise ProviderFailure("invalid_response")
            buf.extend(chunk)
    else:
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError
            line = response.readline(remaining + 1)
            remaining -= len(line)
            if not line:
                return
            if remaining < 0:
                raise ProviderFailure("invalid_response")
            yield line


@dataclass
class _ResponseInfo:
    """Only local codes and counters cross the transport logging boundary."""

    stage: str = "send"
    code: str = "response_too_large"
    finish: str = "missing"
    has_content: bool = False
    proposed_calls: int = 0

    def observe_finish(self, value: object) -> None:
        if value is not None:
            self.finish = (
                value
                if isinstance(value, str)
                and value in {"stop", "tool_calls", "length", "content_filter", "function_call"}
                else "other"
            )

    def fields(self, code: str) -> dict[str, object]:
        return {
            "reason_code": code,
            "finish_reason": self.finish,
            "has_content": self.has_content,
            "proposed_calls": self.proposed_calls,
        }


def _decode_data(
    data: object, *, info: _ResponseInfo, reasoning_chars: int = 0, workers_ai: bool = False
) -> ModelResponse:
    counts: dict[str, int] = {}
    info.code = "invalid_structure"
    try:
        if not isinstance(data, dict):
            raise ValueError
        counts = _parse_usage(data.get("usage"))
        choice = data["choices"][0]
        message = choice.get("message") or {}
        reason = choice.get("finish_reason")
        info.observe_finish(reason)
        calls = message.get("tool_calls")
        content = message.get("content")
        info.has_content = isinstance(content, str) and bool(content.strip())
        info.proposed_calls = len(calls) if isinstance(calls, list) else 0
        reasoning_chars += _reasoning_size(message)
        if counts:
            LOG.info("model_usage", extra=counts)
        if reason == "length":
            return ModelResponse(None, counts, reason, reasoning_chars)
        if reason not in ("stop", "tool_calls"):
            info.code = "unknown_finish" if reason is not None else "missing_finish"
            raise ValueError
        info.code = "invalid_tool_call"
        empty_text = content is None or (isinstance(content, str) and not content.strip())
        if not calls and reason == "stop":
            if (
                empty_text
                and isinstance(choice.get("message"), dict)
                and (calls is None or calls == [])
            ):
                info.code = "empty_content"
                raise EmptyCompletion(counts, reasoning_chars)
            info.code = "invalid_content"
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
                info.code = "duplicate_call_id"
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


def decode(
    raw: bytes,
    *,
    reasoning_chars: int = 0,
    workers_ai: bool = False,
    info: _ResponseInfo | None = None,
) -> ModelResponse:
    info = info or _ResponseInfo()
    info.code = "invalid_json"
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        raise ProviderFailure("invalid_response", reasoning_chars=reasoning_chars) from None
    return _decode_data(data, info=info, reasoning_chars=reasoning_chars, workers_ai=workers_ai)


@dataclass(frozen=True)
class _WorkersDecimal:
    """Keep numeric content fragments verbatim without treating other fields as strings."""

    token: str


def read_stream(
    response: HTTPResponse,
    emit: Callable[[str], None] | None,
    deadline: float,
    *,
    workers_ai: bool = False,
    sock: object = None,
    emit_reasoning: Callable[[str], None] | None = None,
    info: _ResponseInfo | None = None,
) -> ModelResponse:
    info = info or _ResponseInfo()
    info.stage = "first_event"
    content: list[str] = []
    fragments: dict[int, dict[str, Any]] = {}
    by_id: dict[str, int] = {}
    next_index = 0
    reasoning_chars = 0
    finish = None
    counts: dict[str, int] = {}
    done = False
    try:
        for line in _iter_sse_lines(response, sock, deadline, 1048576):
            if not line.startswith(b"data:"):
                continue
            info.stage = "stream"
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            info.code = "invalid_sse"
            event = json.loads(raw, parse_float=_WorkersDecimal if workers_ai else float)
            if not isinstance(event, dict):
                raise ProviderFailure(
                    "invalid_response", usage=counts, reasoning_chars=reasoning_chars
                )
            if event.get("usage"):
                counts.update(_parse_usage(event["usage"]))
            if event.get("error") is not None:
                raise ProviderFailure(
                    "provider_error", usage=counts, reasoning_chars=reasoning_chars
                )
            if not event.get("choices"):
                continue
            choice = event["choices"][0]
            finish = choice.get("finish_reason") or finish
            info.observe_finish(finish)
            delta = choice.get("delta") or {}
            if reasoning := _reasoning_text(delta):
                reasoning_chars += len(reasoning)
                if emit_reasoning is not None:
                    emit_reasoning(reasoning)
            text = delta.get("content")
            if workers_ai and type(text) is int:
                text = str(text)
            elif isinstance(text, _WorkersDecimal):
                text = text.token
            if text is not None and text != "":
                if not isinstance(text, str):
                    raise ProviderFailure(
                        "invalid_response", usage=counts, reasoning_chars=reasoning_chars
                    )
                info.has_content |= bool(text.strip())
                content.append(text)
                if emit is not None:
                    emit(text)
            delta_calls = delta.get("tool_calls")
            if delta_calls is None:
                delta_calls = []
            elif not isinstance(delta_calls, list):
                info.code = "invalid_sse_tool_call"
                raise ProviderFailure(
                    "invalid_response", usage=counts, reasoning_chars=reasoning_chars
                )
            for pos, call in enumerate(delta_calls):
                info.code = "invalid_sse_tool_call"
                # Gemini can send parallel calls as separate events, each without index.
                # An explicit index still identifies argument fragments in OpenAI streams.
                cid = call.get("id") or ""
                index = call.get("index", pos)
                if "index" not in call and cid:
                    if cid in by_id:
                        index = by_id[cid]
                    elif index in fragments:
                        index = next_index
                elif "index" not in call and len(delta_calls) == 1 and len(fragments) > 1:
                    raise ProviderFailure("invalid_response")
                if (
                    type(index) is not int
                    or index < 0
                    or call.get("type", "function") != "function"
                ):
                    raise ProviderFailure(
                        "invalid_response", usage=counts, reasoning_chars=reasoning_chars
                    )
                next_index = max(next_index, index + 1)
                entry = fragments.setdefault(
                    index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                info.proposed_calls = len(fragments)
                if cid:
                    by_id[cid] = index
                    if entry["id"] != cid:
                        entry["id"] += cid
                if call.get("extra_content"):
                    entry["extra_content"] = call["extra_content"]
                function = call.get("function") or {}
                for key in ("name", "arguments"):
                    entry["function"][key] += function.get(key) or ""
            info.code = "response_too_large"
        if not done:
            info.code = "incomplete_sse"
            raise ProviderFailure("invalid_response", usage=counts, reasoning_chars=reasoning_chars)
        message: dict[str, Any] = {"content": "".join(content)}
        if fragments:
            calls = [fragments[i] for i in sorted(fragments)]
            for fragment in calls:
                if not fragment["id"]:
                    fragment["id"] = None
            message["tool_calls"] = calls
        result = {"choices": [{"message": message, "finish_reason": finish}], "usage": counts}
        return _decode_data(
            result, info=info, reasoning_chars=reasoning_chars, workers_ai=workers_ai
        )
    except ProviderFailure as exc:
        if (counts and not exc.usage) or (reasoning_chars and not exc.reasoning_chars):
            raise ProviderFailure(
                exc.status,
                usage=exc.usage or counts,
                reasoning_chars=exc.reasoning_chars or reasoning_chars,
            ) from None
        raise
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        raise ProviderFailure(
            "invalid_response", usage=counts, reasoning_chars=reasoning_chars
        ) from None


_MAX_RETRIES = 2
_RETRY_DELAYS = (0.4, 1.2)
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503})
_CLOUD_HEADERS_TIMEOUT = 45.0


def _retry_delay(response: HTTPResponse, attempt: int) -> float:
    default = _RETRY_DELAYS[min(attempt, len(_RETRY_DELAYS) - 1)]
    getheader = getattr(response, "getheader", None)
    if callable(getheader):
        raw = getheader("Retry-After")
        if isinstance(raw, str) and raw.strip():
            try:
                seconds = float(raw.strip())
                if 0.0 < seconds <= 10.0:
                    return seconds
            except ValueError:
                pass
    return default


class RequestCancellation:
    """One Cockpit worker. Only its active request may be interrupted by the UI."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._socket: socket.socket | None = None

    def check(self) -> None:
        if self.event.is_set():
            raise KeyboardInterrupt

    def track(self, sock: socket.socket | None) -> None:
        with self._lock:
            if sock is not None:
                self.check()
            self._socket = sock

    def cancel(self) -> None:
        with self._lock:
            self.event.set()
            if self._socket is not None:
                try:
                    self._socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # The worker already closed the response.


class OpenAICompatibleProvider:
    def __init__(
        self,
        base_url: str,
        key: str = "",
        *,
        emit: Callable[[str], None] | None = None,
        emit_reasoning: Callable[[str], None] | None = None,
    ) -> None:
        self.url = endpoint(base_url)
        self._key = key
        self.ollama: Ollama | None = None
        self.emit = emit
        self.emit_reasoning = emit_reasoning
        self._local = threading.local()
        self.cancellation: RequestCancellation | None = None

    def __copy__(self) -> "OpenAICompatibleProvider":
        copied = OpenAICompatibleProvider.__new__(OpenAICompatibleProvider)
        copied.url = self.url
        copied._key = self._key
        copied.ollama = self.ollama
        copied.emit = self.emit
        copied.emit_reasoning = self.emit_reasoning
        copied._local = threading.local()
        copied.cancellation = None
        return copied

    def close(self) -> None:
        conn: HTTPConnection | None = getattr(self._local, "conn", None)
        if conn is not None:
            self._local.conn = None
            conn.close()

    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        start = time.monotonic()
        if timeout <= 0:
            raise TimeoutError
        deadline = start + timeout
        cancel = self.cancellation
        if cancel:
            cancel.check()
        if self.ollama:
            if request.model.name != self.ollama.model.name:
                raise ProviderFailure("local_config")
            self.ollama.check(deadline, tools=bool(request.tools))
        transport = HTTPSConnection if self.url.scheme == "https" else HTTPConnection
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        path = self.url.path.rstrip("/") + "/chat/completions"
        body = payload(request)
        streaming = self.emit is not None or self.emit_reasoning is not None
        if streaming:
            body.update(stream=True, stream_options={"include_usage": True})
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        status = 0
        info = _ResponseInfo()
        outcome = "request_failed"

        def send(connection: HTTPConnection) -> HTTPResponse:
            if cancel:
                cancel.check()
            connection.request("POST", path, encoded, headers)
            info.stage = "headers"
            if cancel:
                # HTTPConnection may detach the socket after reading Connection: close.
                cancel.track(connection.sock)
            headers_deadline = (
                deadline
                if self.ollama
                else min(deadline, time.monotonic() + _CLOUD_HEADERS_TIMEOUT)
            )
            _set_timeout(connection.sock, headers_deadline)
            return connection.getresponse()

        LOG.info("model_request")
        try:
            for attempt in range(_MAX_RETRIES + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                conn_timeout = remaining if self.ollama else min(remaining, _CLOUD_HEADERS_TIMEOUT)
                status = 0
                info.stage = "send"
                cached: HTTPConnection | None = (
                    getattr(self._local, "conn", None) if attempt == 0 else None
                )
                reused = (
                    cached is not None
                    and type(cached) is transport
                    and isinstance(cached, HTTPConnection)
                    and cached.sock is not None
                )
                if reused:
                    assert cached is not None
                    self._local.conn = None
                    conn = cached
                    conn.timeout = conn_timeout
                    _set_timeout(conn.sock, min(deadline, time.monotonic() + conn_timeout))
                else:
                    if cached is not None:
                        self._local.conn = None
                        cached.close()
                    conn = transport(self.url.netloc, timeout=conn_timeout)
                keep_alive = False
                try:
                    try:
                        response = send(conn)
                    except (
                        RemoteDisconnected,
                        ConnectionResetError,
                        BrokenPipeError,
                        BadStatusLine,
                    ):
                        if not reused:
                            raise
                        conn.close()
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError from None
                        conn_timeout = (
                            remaining if self.ollama else min(remaining, _CLOUD_HEADERS_TIMEOUT)
                        )
                        info.stage = "send"
                        conn = transport(self.url.netloc, timeout=conn_timeout)
                        response = send(conn)
                    except TimeoutError:
                        if (
                            not self.ollama
                            and (reused or (info.stage == "headers" and attempt == 0))
                            and deadline - time.monotonic() > 5.0
                        ):
                            LOG.warning("model_retry", extra={"status": 0})
                            continue
                        raise
                    status = response.status
                    info.stage = "http"
                    _set_timeout(conn.sock, deadline)
                    if status in _RETRYABLE_STATUS and attempt < _MAX_RETRIES:
                        delay = _retry_delay(response, attempt)
                        if deadline - time.monotonic() > delay + 0.5:
                            LOG.warning("model_retry", extra={"status": status})
                            conn.close()
                            info.stage = "backoff"
                            if cancel:
                                cancel.track(None)
                                cancel.event.wait(delay)
                                cancel.check()
                            else:
                                time.sleep(delay)
                            continue
                    if self.ollama and status == 404:
                        raise ProviderFailure("local_model_missing")
                    if self.ollama and status in (401, 403):
                        raise ProviderFailure("local_auth")
                    if status in (401, 403):
                        raise ProviderFailure("auth_error")
                    if status == 429:
                        raise ProviderFailure("rate_limit")
                    if status in (408, 504):
                        raise TimeoutError
                    if status != 200:
                        raise ProviderFailure("provider_error")
                    workers_ai = self.url.hostname == "api.cloudflare.com"
                    tail_ok = True
                    if streaming:
                        result = read_stream(
                            response,
                            self.emit,
                            deadline,
                            workers_ai=workers_ai,
                            sock=conn.sock,
                            emit_reasoning=self.emit_reasoning,
                            info=info,
                        )
                        if isinstance(response, HTTPResponse) and not response.will_close:
                            tail_ok = _drain_stream_tail(response, conn.sock, deadline)
                    else:
                        info.stage = "body"
                        raw = _read_body(response, conn.sock, deadline)
                        result = decode(raw, workers_ai=workers_ai, info=info)
                    keep_alive = (
                        tail_ok
                        and isinstance(conn, HTTPConnection)
                        and isinstance(response, HTTPResponse)
                        and response.isclosed()
                        and not response.will_close
                        and conn.sock is not None
                    )
                    outcome = "ok"
                    return result
                finally:
                    if cancel:
                        cancel.track(None)
                    if keep_alive and not (cancel and cancel.event.is_set()):
                        self._local.conn = conn
                    else:
                        conn.close()
                    if cancel:
                        cancel.check()
            raise ProviderFailure("provider_error")
        except KeyboardInterrupt:
            outcome = "cancelled"
            raise
        except ProviderFailure as exc:
            if exc.status == "invalid_response":
                outcome = info.code
                LOG.warning("invalid_response", extra=info.fields(outcome))
            raise
        except TimeoutError:
            outcome = "timeout_" + info.stage
            raise
        except (HTTPException, OSError):
            if self.ollama:
                raise ProviderFailure("local_unavailable") from None
            raise
        finally:
            LOG.info(
                "model_finished",
                extra={
                    "status": status,
                    "duration_ms": int((time.monotonic() - start) * 1000),
                    **info.fields(outcome),
                },
            )


class NVIDIAProvider(OpenAICompatibleProvider):
    def __init__(
        self,
        key: str,
        *,
        emit: Callable[[str], None] | None = None,
        emit_reasoning: Callable[[str], None] | None = None,
    ) -> None:
        base_url = load_registry().providers["nvidia"].base_url or ""
        super().__init__(base_url, key, emit=emit, emit_reasoning=emit_reasoning)


def compatible_provider(
    model: Model,
    *,
    emit: Callable[[str], None] | None = None,
    emit_reasoning: Callable[[str], None] | None = None,
) -> OpenAICompatibleProvider | None:
    if not model.base_url:
        raise ValueError("Missing base_url")
    if model.ollama:
        server = Ollama(model)
        client = OpenAICompatibleProvider(
            server.url.geturl(), server.key, emit=emit, emit_reasoning=emit_reasoning
        )
        client.ollama = server
        return client
    url = model.base_url
    key = credential(url, model.api_key_env) if model.api_key_env else ""
    if model.api_key_env and not key:
        return None
    if model.account_id_env and "{account_id}" in url:
        account = credential(url, model.account_id_env)
        if not re.fullmatch("[a-fA-F0-9]{32}", account) or not key:
            return None
        url = url.format(account_id=account)
    return OpenAICompatibleProvider(url, key, emit=emit, emit_reasoning=emit_reasoning)
