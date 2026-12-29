"""Exercise the actual CLI and OpenAI transport against a private Ollama fixture."""

import io
import json
import os
import threading
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from agent.cli import smith_main
from agent.config import LocalConfigError, apply_model, load_profile
from agent.core import run_task
from agent.llm import compatible_provider
from agent.providers import Answer, Message, Request
from agent.runtime import open_session
from agent.storage import load_settings
from agent.tools import ToolCall


class LocalTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(folder))
        self.enterContext(
            patch.dict(os.environ, {"HOME": folder, "AGENT_HOME": folder}, clear=True)
        )
        self.requests: list[tuple[str, dict[str, Any], str | None]] = []
        self.responses: dict[str, Any] = {
            "/api/tags": {"models": [{"name": "test:8b"}, {"name": "tiny:latest"}]},
            "/api/show": {
                "capabilities": ["completion", "tools"],
                "model_info": {"general.architecture": "qwen3", "qwen3.context_length": 32768},
            },
            "/api/ps": {"models": [{"name": "test:8b", "context_length": 8192}]},
        }
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(
                    self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"
                )
                fixture.requests.append((self.path, body, self.headers.get("Authorization")))
                obj = fixture.responses.get(self.path, 404)
                stream = body.get("stream")
                if self.path == "/v1/chat/completions":
                    tool = body["messages"][-1]["role"] != "tool" and body.get("tools")
                    part = "delta" if stream else "message"
                    msg: dict[str, Any] = {"content": "42"}
                    if tool:
                        call = {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "calculate", "arguments": '{"expression":"6*7"}'},
                        }
                        msg = {"tool_calls": [call]}
                    obj = {
                        "choices": [{part: msg, "finish_reason": "tool_calls" if tool else "stop"}],
                        "usage": {
                            "prompt_tokens": 202,
                            "completion_tokens": 7,
                            "total_tokens": 209,
                        },
                    }
                self.send_response(obj if isinstance(obj, int) else 200)
                self.send_header(
                    "Content-Type", "text/event-stream" if stream else "application/json"
                )
                self.end_headers()
                text = json.dumps(obj)
                if stream:
                    text = f"data: {text}\n\ndata: [DONE]\n\n"
                self.wfile.write(text.encode())

            do_GET = do_POST

        server = self.enterContext(HTTPServer(("127.0.0.1", 0), Handler))
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 1)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"
        os.environ.update(AGENT_LOCAL_URL=self.url, AGENT_LOCAL_MODEL="test:8b")

    def run_cli(self, *args: str, stdin: str = "", expected: int = 0) -> str:
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), patch("sys.stdin", io.StringIO(stdin)):
            self.assertEqual(smith_main(args), expected, err.getvalue())
        self.assertEqual(err.getvalue(), "")
        return out.getvalue()

    def test_diagnostic_without_generation_or_user_data(self) -> None:
        obj = json.loads(self.run_cli("--json", "/local"))
        self.assertEqual((obj["status"], obj["steps"]), ("ok", 0))
        for label in ("test:8b", "tiny:latest", "8192", "32768", "4096", "инструмент"):
            self.assertIn(label, obj["answer"].lower())
        self.assertCountEqual([p for p, _, _ in self.requests], self.responses)
        for path, body, key in self.requests:
            self.assertEqual(body, {"model": "test:8b"} if path == "/api/show" else {})
            self.assertIsNone(key)
        self.assertFalse(load_settings("agent"))

    def test_actual_tool_exchange_and_token_accounting(self) -> None:
        os.environ["AGENT_LOCAL_URL"] = self.url + "/v1/"
        os.environ["GOOGLE_API_KEY"] = "cloud-synthetic"
        result = json.loads(self.run_cli("--model", "local", "--json", "calculate 6*7"))
        self.assertEqual((result["answer"], result["tool_calls"]), ("42", 1))
        self.assertEqual(result["usage"]["prompt_tokens"], 404)
        self.assertEqual(
            [p for p, _, _ in self.requests], ["/api/show"] + ["/v1/chat/completions"] * 2
        )
        self.assertTrue(all(not k for _, _, k in self.requests))
        last = self.requests[-1][1]
        self.assertEqual(last["model"], "test:8b")
        self.assertEqual(last["messages"][-1]["tool_call_id"], "call_1")
        self.assertEqual(last["max_tokens"], 4096)
        self.assertNotIn("cloud-synthetic", str(last))

    def test_local_chat_switch_and_restore_without_cloud_fallback(self) -> None:
        text = self.run_cli(
            "chat", "--model", "local", stdin="/model local:tiny\nПривет\n/context\n/exit\n"
        )
        self.assertIn("tiny", text)
        self.assertIn("4298", text)
        self.assertEqual(load_settings("agent").get("model"), "local:tiny")
        self.run_cli("--json", "hello")
        self.assertEqual(self.requests[-1][1]["model"], "tiny")
        self.responses["/api/show"] = 404
        os.environ["NVIDIA_API_KEY"] = "fixture-cloud"
        with patch("agent.runtime.NVIDIAProvider") as cloud:
            result = json.loads(self.run_cli("--json", "hello", expected=1))
        cloud.assert_not_called()
        self.assertEqual(result["status"], "local_model_missing")

    def test_metadata_failure_never_sends_prompt(self) -> None:
        for reply, expected in (
            (401, "local_auth"),
            (302, "local_api_error"),
            (404, "local_model_missing"),
            ([], "local_api_error"),
            ({}, "local_api_error"),
            ({"capabilities": ["completion"]}, "local_no_tools"),
            ({"capabilities": ["tools"], "remote_host": "https://example.org"}, "local_remote"),
        ):
            with self.subTest(reply=reply):
                self.responses["/api/show"] = reply
                result = json.loads(
                    self.run_cli("--model", "local", "--json", "private prompt", expected=1)
                )
                self.assertEqual(result["status"], expected)
        self.assertNotIn("private prompt", str(self.requests))
        self.assertNotIn("/v1/chat", str(self.requests))

    def test_stream_with_key_and_no_sensitive_logging(self) -> None:
        os.environ["AGENT_LOCAL_API_KEY"] = "local-test-secret"
        model = load_profile(model="local").model
        provider = compatible_provider(model, emit=lambda _: None)
        assert provider
        self.addCleanup(provider.close)
        result = provider.complete(
            Request("sys", (Message("user", "hello"),), model=model), timeout=3
        )
        self.assertEqual(result.decision, Answer("42"))
        self.assertEqual(result.usage["total_tokens"], 209)
        self.run_cli("--json", "/local")
        self.assertTrue(all(k == "Bearer local-test-secret" for _, _, k in self.requests))
        log = Path(".local/state/agents-development/logs/agent.jsonl").read_text()
        for private in ("local-test-secret", "test:8b", self.url):
            self.assertNotIn(private, log)

    def test_local_reserve_does_not_shrink_other_presets(self) -> None:
        os.environ["AGENT_LOCAL_MAX_TOKENS"] = "256"
        base = load_profile()
        strict = replace(base, model=replace(base.model, max_tokens=1024))
        local = apply_model(strict, "local")
        self.assertEqual(local.model.max_tokens, 256)
        self.assertEqual(apply_model(local, "gemini").model.max_tokens, 1024)
        with open_session(strict, chat=True) as session:
            session.set_model(local.provider, local.model, local.model_key)
            self.assertEqual(apply_model(session.profile, "gemini").model.max_tokens, 1024)

    def test_stream_tool_and_effective_reserve(self) -> None:
        os.environ["AGENT_LOCAL_MAX_TOKENS"] = "512"
        profile = load_profile(model="local:test:8b")
        provider = compatible_provider(profile.model, emit=lambda text: None)
        assert provider
        self.addCleanup(provider.close)
        with open_session(profile, chat=True) as session:
            result = run_task("calculate", session, provider)
            self.assertEqual((result.status, result.answer, result.tool_calls), ("ok", "42", 1))
            self.assertEqual(session.last_local_usage, (202, 512))
            self.assertIn("714", session.local("/context") or "")
            self.assertEqual(self.requests[-1][1]["max_tokens"], 512)
            self.assertTrue(self.requests[-1][1]["stream_options"]["include_usage"])
            session.reset()
            self.assertIsNone(session.last_local_usage)
            session.begin_task("request")
            spec = next(t for t in session.tools if t.name == "web_search")
            call = ToolCall("web_search", {"query": "test"})
            self.assertEqual(session.guard.check(call, spec), "ask")
            self.assertEqual(session.guard.check(call, spec, direct=True), "allow")

    def test_window_warning_and_no_fictitious_running_context(self) -> None:
        self.responses["/api/ps"]["models"][0]["context_length"] = 4200
        text = self.run_cli("chat", "--model", "local", stdin="calculate\n/local\n/exit\n")
        self.assertIn("4298", text)
        self.assertIn("/compact", text)
        self.responses["/api/ps"] = 404
        report = json.loads(self.run_cli("--json", "/local"))
        self.assertIn("Окно в памяти: нет данных", report["answer"])
        self.assertIn("32768", report["answer"])

    def test_missing_model_reports_installed_options_and_failed_switch_is_not_saved(self) -> None:
        self.responses["/api/show"] = 404
        self.responses["/api/tags"]["models"].extend(
            [
                {"name": "not-local:cloud"},
                {"name": "local-alias", "remote_model": "other"},
                {"name": "bad\nname"},
            ]
        )
        result = json.loads(self.run_cli("--json", "/local", expected=1))
        self.assertEqual(result["status"], "local_model_missing")
        self.assertIn("tiny:latest", result["answer"])
        self.assertNotIn("not-local", result["answer"])
        self.assertNotIn("local-alias", result["answer"])
        text = self.run_cli("chat", "--model", "local", stdin="/model local:missing\n/exit\n")
        self.assertIn("остаётся local", text)
        self.assertNotIn("model", load_settings("agent"))
        self.assertNotIn("/v1/chat", str(self.requests))

    def test_connection_error_and_invalid_overrides_never_fall_back(self) -> None:
        with patch("agent.ollama.HTTPConnection.request", side_effect=ConnectionRefusedError):
            result = json.loads(self.run_cli("--json", "/local", expected=1))
            self.assertEqual(result["status"], "local_unavailable")
        for value in ("0", "-1", "4097", "not-a-number"):
            os.environ["AGENT_LOCAL_MAX_TOKENS"] = value
            result = json.loads(self.run_cli("--model", "local", "--json", "hello", expected=1))
            self.assertEqual(result["status"], "local_config")
        self.assertFalse(self.requests)

    def test_proxy_key_is_bound_and_never_follows_a_redirect(self) -> None:
        os.environ["AGENT_LOCAL_API_KEY"] = "only-for-this-server"
        model = load_profile(model="local").model
        self.responses["/api/tags"] = 302
        diag = json.loads(self.run_cli("--json", "/local", expected=1))
        self.assertEqual(diag["status"], "local_api_error")
        self.assertEqual(len(self.requests), 1)
        os.environ["AGENT_LOCAL_URL"] = "https://new.example.org/prefix/v1/"
        with self.assertRaises(LocalConfigError):
            compatible_provider(model)
        self.assertEqual(
            load_profile(model="local").model.base_url, "https://new.example.org/prefix/v1"
        )
        del os.environ["AGENT_LOCAL_URL"]
        with self.assertRaises(LocalConfigError):
            compatible_provider(load_profile(model="local").model)

    def test_cloud_tags_and_insecure_urls_rejected_only_for_local(self) -> None:
        for url in ("http://192.0.2.1:11434", "https://a:b@host", "http://127.0.0.1/?q=v"):
            os.environ["AGENT_LOCAL_URL"] = url
            with self.assertRaises(ValueError):
                load_profile(model="local")
            self.assertEqual(load_profile(model="gemini").model_key, "gemini")
        os.environ["AGENT_LOCAL_URL"] = self.url
        for name in ("local:demo:cloud", "local:name-cloud", "local:../test", "local:"):
            with self.assertRaises(ValueError):
                load_profile(model=name)
        self.assertFalse(self.requests)
