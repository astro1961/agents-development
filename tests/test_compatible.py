import io
import json
import os
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import Mock, patch

from agent.chat import chat_loop
from agent.cli import execute
from agent.config import Model, load_profile, model_preset
from agent.llm import OpenAICompatibleProvider, payload, read_stream
from agent.providers import Answer, Message, ProviderFailure, Request
from agent.runtime import open_session
from agent.tools import ToolCall


class CompatibleTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(root), NVIDIA_API_KEY="unrelated"))
        self.path = root / "client.toml"

    def test_workers_decimal_fragments_preserve_the_original_digits(self) -> None:
        def stream(token: bytes) -> Mock:
            resp = Mock()
            data = (
                b'data: {"choices":[{"delta":{"content":"llama-"}}]}\n'
                b'data: {"choices":[{"delta":{"content":' + token + b'},"finish_reason":"stop"}]}\n'
                b"data: [DONE]\n"
            )
            resp.readline = io.BytesIO(data).readline
            return resp

        for token in (b"3.3", b"0.10000000000000001", b"1.2300", b"9e-5"):
            parts: list[str] = []
            result = read_stream(stream(token), parts.append, float("inf"), workers_ai=True)
            self.assertEqual(result.decision, Answer("llama-" + token.decode()))
            self.assertEqual(parts, ["llama-", token.decode()])
            with self.assertRaises(ProviderFailure):
                read_stream(stream(token), None, float("inf"))
        for invalid in (b"true", b"[]", b"NaN", b"Infinity"):
            with self.assertRaises(ProviderFailure):
                read_stream(stream(invalid), None, float("inf"), workers_ai=True)

    def test_loopback_http_tool_roundtrip_and_stream(self) -> None:
        requests: list[tuple[str, str | None, bytes]] = []

        class Server(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                data = self.rfile.read(int(self.headers["Content-Length"]))
                requests.append((self.path, self.headers.get("Authorization"), data))
                body = json.loads(data)
                if body.get("stream"):
                    event = {"choices": [{"delta": {"content": "Привет"}, "finish_reason": "stop"}]}
                    raw = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
                else:
                    if body["messages"][-1]["role"] == "user":
                        call = {
                            "id": "a",
                            "type": "function",
                            "function": {"name": "calculate", "arguments": '{"expression":"3*4"}'},
                        }
                        item = {"finish_reason": "tool_calls", "message": {"tool_calls": [call]}}
                    else:
                        item = {
                            "finish_reason": "stop",
                            "message": {"content": body["messages"][-1]["content"]},
                        }
                    raw = json.dumps({"choices": [item]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = self.enterContext(HTTPServer(("127.0.0.1", 0), Server))
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 1)
        self.addCleanup(server.shutdown)
        self.path.write_text(
            f"""provider = "openai_compatible"
instructions = "Отвечай кратко."
tools = ["calculate"]
[model]
name = "qwen3:4b"
base_url = "http://127.0.0.1:{server.server_port}/api/v1/"
temperature = 0
[limits]
argument_retries = 1
timeout_seconds = 60
"""
        )
        result = execute(["--profile", str(self.path), "Умножь 3 на 4"])
        self.assertEqual((result.answer, result.steps, result.tool_calls), ("12", 2, 1))
        output = io.StringIO()
        with (
            open_session(load_profile(self.path)) as session,
            patch("agent.credentials.credential", side_effect=AssertionError),
            patch("sys.stdin", io.StringIO("Привет\n/exit\n")),
            redirect_stdout(output),
        ):
            self.assertEqual(chat_loop(session, {}), 0)
        self.assertIn("Привет", output.getvalue())
        self.assertEqual(len(requests), 3)
        replay = json.loads(requests[1][2])["messages"][-2]
        self.assertEqual(replay["content"], "")
        self.assertEqual(replay["tool_calls"][0]["id"], "a")
        for path, auth, data in requests:
            self.assertEqual(path, "/api/v1/chat/completions")
            self.assertIsNone(auth)
            self.assertEqual(json.loads(data)["model"], "qwen3:4b")
            self.assertNotIn("reasoning_effort", json.loads(data))

    def test_workers_llama_replays_parallel_calls_one_pair_at_a_time(self) -> None:
        model = model_preset("cloudflare").model
        calls = tuple(ToolCall("calculate", {"expression": f"{i}+1"}, f"c{i}") for i in range(2))
        msgs = (
            Message("user", "q"),
            Message("assistant", "", tool_calls=calls),
            Message("tool", "1", tool_call_id="c0", tool_name="calculate"),
            Message("tool", "2", tool_call_id="c1", tool_name="calculate"),
        )
        messages = payload(Request("role", msgs, (), model=model))["messages"]
        self.assertEqual([row["role"] for row in messages[2:]], ["assistant", "tool"] * 2)
        for call, result in zip(messages[2::2], messages[3::2], strict=True):
            self.assertEqual(len(call["tool_calls"]), 1)
            self.assertEqual(call["tool_calls"][0]["id"], result["tool_call_id"])

    @patch("agent.llm.HTTPSConnection")
    def test_workers_stream_keeps_numeric_chunks_including_zero(self, connection: Mock) -> None:
        reply = connection.return_value.getresponse.return_value
        reply.status = 200
        parts: list[str] = []
        chunks = [{"choices": [{"delta": {"content": value}}]} for value in (10, ",", 0, 5)] + [
            {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n" for chunk in chunks) + "data: [DONE]\n"
        req_on = Request("role", (Message("user", "q"),), model=model_preset("cloudflare").model)
        req_off = Request("role", (Message("user", "q"),))
        client = OpenAICompatibleProvider("https://example.org/v1", emit=parts.append)
        reply.readline = io.BytesIO(body.encode()).readline
        self.assertEqual(client.complete(req_on, timeout=1).decision, Answer("10,05"))
        self.assertEqual("".join(parts), "10,05")
        reply.readline = io.BytesIO(body.encode()).readline
        with self.assertRaises(ProviderFailure):
            OpenAICompatibleProvider("https://example.org/v1", emit=parts.append).complete(
                req_off, timeout=1
            )

    def test_only_configured_key_is_used(self) -> None:
        self.path.write_text("""provider="openai_compatible"
instructions="local"
tools=[]
[model]
name="test"
base_url="https://api.example.org/v1"
api_key_env="TEST_PROVIDER_API_KEY"
""")
        args = ["--profile", str(self.path), "Question"]
        with patch("agent.llm.HTTPSConnection") as connection:
            with patch.dict(os.environ, TEST_PROVIDER_API_KEY=""):
                self.assertEqual(execute(args).status, "missing_key")
            connection.assert_not_called()
            client = connection.return_value
            client.getresponse.return_value.status = 401
            with patch.dict(os.environ, TEST_PROVIDER_API_KEY="demo-key"):
                self.assertEqual(execute(args).status, "auth_error")
            self.assertEqual(client.request.call_args.args[3]["Authorization"], "Bearer demo-key")

    def test_endpoint_and_thinking_modes(self) -> None:
        for url in (
            "http://example.org",
            "https://a:b@domain.test",
            "https://x/y?q",
            "https://x/#frag",
            "file:///tmp/api",
            "http://127.0.0.1:65536",
        ):
            with self.assertRaises(ValueError):
                Model(name="test", base_url=url)
        with self.assertRaises(ValueError):
            Model(name="test", thinking="max")
        preset = model_preset("local")
        for level in ("low", "medium", "high"):
            model = replace(preset.model, thinking=level, final_thinking="off")
            req = Request("", (Message("user", "q"),), (), model=model)
            self.assertEqual(payload(req)["reasoning_effort"], level)
            self.assertEqual(payload(replace(req, final_only=True))["reasoning_effort"], "none")
            native = payload(
                replace(
                    req, model=Model(name="test", thinking=level, thinking_style="chat_template")
                )
            )
            self.assertTrue(native["chat_template_kwargs"]["enable_thinking"])

    def test_workers_duplicate_ids_and_stop_tool_call_and_error_usage(self) -> None:
        from agent.llm import decode
        from agent.providers import ToolBatch

        distinct_dup = json.dumps(
            {
                "usage": {"prompt_tokens": 300, "completion_tokens": 85, "total_tokens": 385},
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "same_id",
                                    "type": "function",
                                    "function": {
                                        "name": "calculate",
                                        "arguments": '{"expression":"10-3"}',
                                    },
                                },
                                {
                                    "id": "same_id",
                                    "type": "function",
                                    "function": {
                                        "name": "calculate",
                                        "arguments": '{"expression":"20-5"}',
                                    },
                                },
                            ],
                        },
                    }
                ],
            }
        ).encode()
        # Workers AI normalizes distinct safe calls with duplicate IDs.
        workers_resp = decode(distinct_dup, workers_ai=True)
        self.assertIsInstance(workers_resp.decision, ToolBatch)
        assert isinstance(workers_resp.decision, ToolBatch)
        self.assertEqual(workers_resp.decision.calls[0].call_id, "same_id")
        self.assertIsNone(workers_resp.decision.calls[1].call_id)
        # Non-Workers AI keeps strict rejection AND preserves measured usage on error.
        with self.assertRaises(ProviderFailure) as err:
            decode(distinct_dup, workers_ai=False)
        self.assertEqual(err.exception.status, "invalid_response")
        self.assertEqual(err.exception.usage["total_tokens"], 385)
        # Identical duplicate calls on Workers AI are still rejected.
        identical_dup = distinct_dup.replace(b"20-5", b"10-3")
        with self.assertRaises(ProviderFailure) as same_err:
            decode(identical_dup, workers_ai=True)
        self.assertEqual(same_err.exception.usage["total_tokens"], 385)
        # Narrow stop + empty content + valid tool call is normalized.
        stop_call = json.dumps(
            {
                "usage": {"total_tokens": 50},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "calculate",
                                        "arguments": '{"expression":"2+2"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
        ).encode()
        resp = decode(stop_call)
        self.assertEqual(resp.decision, ToolCall("calculate", {"expression": "2+2"}, "c1"))
        # Ambiguous stop with both non-empty content and tool_calls stays rejected.
        ambiguous = stop_call.replace(b'"content": ""', b'"content": "answer"')
        with self.assertRaises(ProviderFailure) as amb_err:
            decode(ambiguous)
        self.assertEqual(amb_err.exception.usage["total_tokens"], 50)

    def test_stream_null_error_sparse_indices_usage_on_error_and_wall_clock_timeout(self) -> None:
        import time

        from agent.llm import read_stream
        from agent.providers import ToolBatch

        # 1. "error": null is tolerated, sparse 1-based tool indices work cleanly.
        chunks = [
            {
                "error": None,
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 1,
                                    "id": "a",
                                    "function": {
                                        "name": "calculate",
                                        "arguments": '{"expression":',
                                    },
                                },
                                {
                                    "index": 3,
                                    "id": "b",
                                    "function": {
                                        "name": "calculate",
                                        "arguments": '{"expression":"2+2"}',
                                    },
                                },
                            ]
                        }
                    }
                ],
            },
            {
                "error": None,
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [{"index": 1, "function": {"arguments": '"1+1"}'}}]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        ]
        body = "".join(f"data: {json.dumps(c)}\n" for c in chunks) + "data: [DONE]\n"
        resp_mock = Mock()
        resp_mock.readline = io.BytesIO(body.encode()).readline
        parsed = read_stream(resp_mock, lambda _: None, float("inf"))
        self.assertIsInstance(parsed.decision, ToolBatch)
        assert isinstance(parsed.decision, ToolBatch)
        self.assertEqual([c.call_id for c in parsed.decision.calls], ["a", "b"])
        self.assertEqual(parsed.usage["total_tokens"], 15)

        # 2. Stream failure after usage/reasoning preserves both on ProviderFailure.
        partial = (
            'data: {"choices":[{"delta":{"reasoning_content":"think"}}],'
            '"usage":{"prompt_tokens":20,"completion_tokens":7,"total_tokens":27}}\n'
            'data: {"error":{"message":"boom"}}\n'
        )
        err_mock = Mock()
        err_mock.readline = io.BytesIO(partial.encode()).readline
        with self.assertRaises(ProviderFailure) as stream_err:
            read_stream(err_mock, lambda _: None, float("inf"))
        self.assertEqual(stream_err.exception.status, "provider_error")
        self.assertEqual(stream_err.exception.usage["total_tokens"], 27)
        self.assertEqual(stream_err.exception.reasoning_chars, 5)

        # 3. Wall-clock timeout is enforced against a slow trickling HTTP server.
        class TrickleServer(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for _ in range(20):
                        self.wfile.write(b"x")
                        self.wfile.flush()
                        time.sleep(0.08)
                except OSError:
                    pass

        server = self.enterContext(HTTPServer(("127.0.0.1", 0), TrickleServer))
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/v1"
        req = Request("sys", (Message("user", "q"),))
        for emit in (None, lambda _: None):
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                OpenAICompatibleProvider(url, emit=emit).complete(req, timeout=0.25)
            self.assertLess(time.monotonic() - t0, 1.0)

    def test_keep_alive_reuses_connection_and_utf8_cyrillic_not_escaped(self) -> None:
        raw_bodies: list[bytes] = []
        handled: list[int] = []

        from socket import socket
        from typing import Any

        class KeepAliveServer(HTTPServer):
            def __init__(
                self, addr: tuple[str, int], handler: type[BaseHTTPRequestHandler]
            ) -> None:
                super().__init__(addr, handler)
                self.accepts = 0

            def get_request(self) -> tuple[socket, Any]:
                self.accepts += 1
                return super().get_request()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                raw_bodies.append(self.rfile.read(int(self.headers["Content-Length"])))
                handled.append(1)
                reply = json.dumps(
                    {"choices": [{"finish_reason": "stop", "message": {"content": "Привет"}}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(reply)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(reply)

        server = self.enterContext(KeepAliveServer(("127.0.0.1", 0), Handler))
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        client = OpenAICompatibleProvider(f"http://127.0.0.1:{server.server_port}/v1")
        req = Request("инструкция", (Message("user", "Привет мир"),))
        try:
            self.assertEqual(client.complete(req, timeout=2).decision, Answer("Привет"))
            self.assertEqual(client.complete(req, timeout=2).decision, Answer("Привет"))
        finally:
            client.close()
        self.assertEqual(len(handled), 2)
        self.assertEqual(server.accepts, 1)
        self.assertIn("Привет мир".encode(), raw_bodies[0])
        self.assertNotIn(b"\\u041f", raw_bodies[0])

    def test_streaming_chunked_keep_alive_and_undrained_fallback(self) -> None:
        import time
        from socket import socket
        from typing import Any

        class CountingServer(HTTPServer):
            def __init__(
                self, addr: tuple[str, int], handler: type[BaseHTTPRequestHandler]
            ) -> None:
                super().__init__(addr, handler)
                self.accepts = 0

            def get_request(self) -> tuple[socket, Any]:
                self.accepts += 1
                return super().get_request()

        def chunk(data: bytes) -> bytes:
            return f"{len(data):x}\r\n".encode() + data + b"\r\n"

        hold_tail = False
        step = 0

        class ChunkedSSEHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                nonlocal step
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                step += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                if step % 2 == 1:
                    ev = {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "calculate",
                                                "arguments": '{"expression":"36*7"}',
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    }
                    payload_bytes = f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode()
                else:
                    ev = {
                        "choices": [{"delta": {"content": "252"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
                    }
                    payload_bytes = f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode()
                try:
                    self.wfile.write(chunk(payload_bytes))
                    self.wfile.flush()
                    if hold_tail and step % 2 == 1:
                        time.sleep(0.25)
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

        server = self.enterContext(CountingServer(("127.0.0.1", 0), ChunkedSSEHandler))
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/v1"
        req = Request("sys", (Message("user", "36*7"),))

        # 1. Clean chunked SSE drains terminator and reuses the single HTTP/1.1 connection.
        emitted: list[str] = []
        client = OpenAICompatibleProvider(url, emit=emitted.append)
        try:
            r1 = client.complete(req, timeout=2)
            r2 = client.complete(req, timeout=2)
        finally:
            client.close()
        self.assertEqual(r1.decision, ToolCall("calculate", {"expression": "36*7"}, "call_1"))
        self.assertEqual(r2.decision, Answer("252"))
        self.assertEqual("".join(emitted), "252")
        self.assertEqual(server.accepts, 1)

        # 2. If terminator stalls after [DONE], close conn cleanly (never ResponseNotReady).
        hold_tail = True
        server.accepts = 0
        emitted.clear()
        client2 = OpenAICompatibleProvider(url, emit=emitted.append)
        try:
            r3 = client2.complete(req, timeout=2)
            r4 = client2.complete(req, timeout=2)
        finally:
            client2.close()
        self.assertEqual(r3.decision, ToolCall("calculate", {"expression": "36*7"}, "call_1"))
        self.assertEqual(r4.decision, Answer("252"))
        self.assertEqual(server.accepts, 2)

    def test_reasoning_streams_when_answer_is_buffered(self) -> None:
        class ReasoningSSEHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert body.get("stream") is True
                events = [
                    {"choices": [{"delta": {"reasoning_content": "Считаю."}}]},
                    {"choices": [{"delta": {"content": "Ответ [1]"}, "finish_reason": "stop"}]},
                ]
                raw = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
                encoded = raw.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = self.enterContext(HTTPServer(("127.0.0.1", 0), ReasoningSSEHandler))
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        thoughts: list[str] = []
        client = OpenAICompatibleProvider(
            f"http://127.0.0.1:{server.server_port}/v1",
            emit=None,
            emit_reasoning=thoughts.append,
        )
        try:
            resp = client.complete(Request("sys", (Message("user", "q"),)), timeout=2)
        finally:
            client.close()
        self.assertEqual(resp.decision, Answer("Ответ [1]"))
        self.assertEqual("".join(thoughts), "Считаю.")
        self.assertEqual(resp.reasoning_chars, len("Считаю."))
