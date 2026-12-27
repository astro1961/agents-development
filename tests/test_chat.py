import io
import json
import os
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from agent.chat import Stats, api_key, safe
from agent.cli import main
from agent.nvidia import read_stream
from agent.observability import LOG_PATH
from agent.providers import Answer, ProviderFailure
from agent.tools import ToolCall


def stream(*events: object) -> Mock:
    response = Mock()
    response.readline.side_effect = [
        *(b"data: " + json.dumps(event).encode() + b"\n" for event in events),
        b"data: [DONE]\n",
    ]
    return response


class ChatTests(unittest.TestCase):
    def test_reply_and_usage(self) -> None:
        stats = Stats()
        parts: list[str] = []
        for i in (10, 25):
            response = stream(
                {"choices": [{"delta": {"content": "При"}}]},
                {"choices": [{"delta": {"content": "вет"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": i, "completion_tokens": 4}},
            )
            result = read_stream(response, parts.append, float("inf"))
            stats.record(result.usage)
            self.assertEqual(result.decision, Answer("Привет"))
        self.assertEqual(parts, ["При", "вет"] * 2)
        self.assertEqual((stats.context, stats.incoming, stats.outgoing), (25, 35, 8))

    def test_split_tool_call(self) -> None:
        first = {
            "index": 0,
            "id": "one",
            "function": {"name": "calculate", "arguments": '{"expression":'},
        }
        second = {"index": 0, "function": {"arguments": '"2*3"}'}}
        response = stream(
            {"choices": [{"delta": {"tool_calls": [first]}}]},
            {"choices": [{"delta": {"tool_calls": [second]}, "finish_reason": "tool_calls"}]},
        )
        result = read_stream(response, Mock(), float("inf")).decision
        self.assertIsInstance(result, ToolCall)
        assert isinstance(result, ToolCall)
        self.assertEqual(result.call_id, "one")
        self.assertEqual(result.arguments, {"expression": "2*3"})

    def test_incomplete_stream(self) -> None:
        response = Mock()
        response.readline.return_value = b""
        with self.assertRaises(ProviderFailure):
            read_stream(response, Mock(), float("inf"))
        with self.assertRaises(TimeoutError):
            read_stream(response, Mock(), 0)
        self.assertEqual(safe("a\x1b[2J\rb"), "a[2Jb")

    def test_guided_demo_runs_engine_offline(self) -> None:
        with (
            tempfile.TemporaryDirectory() as folder,
            chdir(folder),
            redirect_stdout(io.StringIO()) as out,
            patch("agent.chat.api_key") as key,
            patch("agent.nvidia.HTTPSConnection") as http,
        ):
            self.assertEqual(main(["chat", "--demo"]), 0)
            logs = LOG_PATH.read_text()
        key.assert_not_called()
        http.assert_not_called()
        text = out.getvalue()
        self.assertIn("04 / 04", text)
        self.assertIn("1.25", text)
        self.assertIn("Совпадений нет", text)
        self.assertEqual(text.count("✓ calculate"), 2)
        self.assertEqual(text.count("✓ search_demo_jobs"), 2)
        self.assertIn("walkthrough_finished", logs)
        self.assertNotIn("вакансии Rust", logs)
        self.assertNotIn("Тестовая компания", logs)

    def test_commands(self) -> None:
        output = io.StringIO()
        commands = "12 * 7\n/tools\n/stats\n/new\n/stats\n/exit\n"
        with patch("sys.stdin", io.StringIO(commands)), redirect_stdout(output):
            self.assertEqual(main(["chat", "--profile", "agent/default.toml"]), 0)
        self.assertIn("84", output.getvalue())
        self.assertIn("search_demo_jobs", output.getvalue())
        self.assertIn("пары: 1/4", output.getvalue())
        self.assertIn("пары: 0/4", output.getvalue())

    def test_key_priority(self) -> None:
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, HOME=folder, NVIDIA_API_KEY=""),
        ):
            path = Path(folder) / ".hermes"
            path.mkdir()
            (path / ".env").write_text("export NVIDIA_API_KEY='file-test' # comment\n")
            self.assertEqual(api_key(), "file-test")
            os.environ["NVIDIA_API_KEY"] = "env-test"
            self.assertEqual(api_key(), "env-test")
