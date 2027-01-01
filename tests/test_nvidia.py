import json
import os
import unittest
from unittest.mock import Mock, patch

from agent.cli import execute
from agent.config import model_preset

ARGS = ["--model", "nvidia", "Умножь 12 на 7"]


def action(identifier: str) -> bytes:
    call = {
        "type": "function",
        "id": identifier,
        "function": {"name": "calculate", "arguments": '{"expression":"12 * 7"}'},
    }
    return json.dumps(
        {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [call]}}]}
    ).encode()


@patch.dict(os.environ, NVIDIA_API_KEY="test-placeholder")
@patch("agent.llm.HTTPSConnection")
class NvidiaTests(unittest.TestCase):
    def test_roundtrip(self, connection: Mock) -> None:
        client = connection.return_value
        response = client.getresponse.return_value
        response.status = 200
        response.read.side_effect = [
            action("first"),
            json.dumps(
                {
                    "choices": [{"finish_reason": "stop", "message": {"content": "Ответ 84"}}],
                    "usage": {"total_tokens": 123},
                }
            ).encode(),
        ]
        with self.assertLogs("agent", level="INFO") as logs:
            result = execute(ARGS)
        self.assertEqual((result.answer, result.tool_calls), ("Ответ 84", 1))
        self.assertTrue(any(getattr(r, "total_tokens", 0) == 123 for r in logs.records))
        self.assertNotIn("test-placeholder", str(logs.output))
        body = json.loads(client.request.call_args.args[2])
        self.assertEqual(body["model"], model_preset("nvidia").model.name)
        calc_tool = next(t for t in body["tools"] if t["function"]["name"] == "calculate")
        self.assertEqual(calc_tool["function"]["parameters"]["required"], ["expression"])
        self.assertEqual(body["messages"][-2]["tool_calls"][0]["id"], "first")
        self.assertEqual(
            body["messages"][-1], {"role": "tool", "tool_call_id": "first", "content": "84"}
        )

    def test_repeat(self, connection: Mock) -> None:
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.side_effect = [
            action("one"),
            action("two"),
            json.dumps(
                {"choices": [{"finish_reason": "stop", "message": {"content": "Итог 84"}}]}
            ).encode(),
        ]
        res = execute(ARGS)
        self.assertEqual((res.status, res.answer, res.tool_calls), ("ok", "Итог 84", 1))

    def test_errors(self, connection: Mock) -> None:
        response = connection.return_value.getresponse.return_value
        response.read.return_value = b"broken"
        for code, expected in [
            (401, "auth_error"),
            (429, "rate_limit"),
            (500, "provider_error"),
            (504, "timeout"),
            (200, "invalid_response"),
        ]:
            response.status = code
            self.assertEqual(execute(ARGS).status, expected)
        connection.return_value.request.side_effect = TimeoutError
        self.assertEqual(execute(ARGS).status, "timeout")

    def test_missing_key(self, connection: Mock) -> None:
        del os.environ["NVIDIA_API_KEY"]
        self.assertEqual(execute(ARGS).status, "missing_key")
        connection.assert_not_called()
