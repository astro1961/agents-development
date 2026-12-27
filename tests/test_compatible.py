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
from agent.config import DEFAULT_PROFILE, Model, load_profile
from agent.nvidia import OpenAICompatibleProvider, payload
from agent.providers import Answer, Observation, ProviderFailure, Request
from agent.runtime import open_session
from agent.tools import ToolCall


class CompatibleTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(root), NVIDIA_API_KEY="unrelated"))
        self.path = root / "client.toml"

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
        template = DEFAULT_PROFILE.with_name("local.toml").read_text()
        self.path.write_text(template.replace("11434/v1", f"{server.server_port}/api/v1/"))
        result = execute(["--profile", str(self.path), "Умножь 3 на 4"])
        self.assertEqual((result.answer, result.steps, result.tool_calls), ("12", 2, 1))
        output = io.StringIO()
        with (
            open_session(load_profile(self.path)) as session,
            patch("agent.chat.api_key", side_effect=AssertionError),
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
        model = Model(name="@cf/meta/llama-3.3-70b-instruct-fp8-fast")
        observations = tuple(
            Observation(ToolCall("calculate", {"expression": f"{i}+1"}, f"c{i}"), str(i + 1), 1)
            for i in range(2)
        )
        messages = payload(Request("role", (), "q", (), observations, model=model))["messages"]
        self.assertEqual([row["role"] for row in messages[2:]], ["assistant", "tool"] * 2)
        for call, result in zip(messages[2::2], messages[3::2], strict=True):
            self.assertEqual(len(call["tool_calls"]), 1)
            self.assertEqual(call["tool_calls"][0]["id"], result["tool_call_id"])

    @patch("agent.nvidia.HTTPSConnection")
    def test_workers_stream_keeps_numeric_chunks_including_zero(self, connection: Mock) -> None:
        reply = connection.return_value.getresponse.return_value
        reply.status = 200
        parts: list[str] = []
        chunks = [{"choices": [{"delta": {"content": value}}]} for value in (10, ",", 0, 5)] + [
            {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n" for chunk in chunks) + "data: [DONE]\n"
        req = Request("role", (), "q", (), ())
        client = OpenAICompatibleProvider(
            "https://api.cloudflare.com/client/v4/accounts/demo/ai/v1", emit=parts.append
        )
        reply.readline = io.BytesIO(body.encode()).readline
        self.assertEqual(client.complete(req, timeout=1).decision, Answer("10,05"))
        self.assertEqual("".join(parts), "10,05")
        reply.readline = io.BytesIO(body.encode()).readline
        with self.assertRaises(ProviderFailure):
            OpenAICompatibleProvider("https://example.org/v1", emit=parts.append).complete(
                req, timeout=1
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
        with patch("agent.nvidia.HTTPSConnection") as connection:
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
                Model(base_url=url)
        with self.assertRaises(ValueError):
            Model(thinking="max")
        profile = load_profile(DEFAULT_PROFILE.with_name("local.toml"))
        for level in ("low", "medium", "high"):
            model = replace(profile.model, thinking=level, final_thinking="off")
            req = Request("", (), "q", (), (), model=model)
            self.assertEqual(payload(req)["reasoning_effort"], level)
            self.assertEqual(payload(replace(req, final_only=True))["reasoning_effort"], "none")
            native = payload(replace(req, model=Model(thinking=level)))
            self.assertTrue(native["chat_template_kwargs"]["enable_thinking"])
