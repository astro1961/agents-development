import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.chat import _is_sensitive_history_line
from agent.config import load_profile
from agent.credentials import credential
from agent.hirify import HirifyError
from agent.runtime import open_session
from agent.storage import isolated_home


def response(data: object, status: int = 200) -> Mock:
    res = Mock(status=status)
    res.read1.side_effect = [json.dumps({"ok": True, "data": data}).encode(), b""]
    return res


CARDS = [{"vacancy_id": 42, "title": "Python engineer", "skills": ["SQL"], "slug": "python"}]


class HirifyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(isolated_home(Path(self.enterContext(TemporaryDirectory()))))
        self.key = self.enterContext(
            patch("agent.hirify.credential", return_value="fake-test-value")
        )
        self.transport = self.enterContext(patch("agent.hirify.HTTPSConnection"))
        self.conn = self.transport.return_value
        self.session = self.enterContext(open_session(load_profile(), chat=True))

    def test_search_and_read_require_explicit_commands_and_never_repeat(self) -> None:
        self.conn.getresponse.side_effect = [
            response(CARDS),
            response({"vacancy_id": 42, "description": "Build APIs"}),
        ]
        found = self.session.local("/jobs Python & SQL")
        self.assertIn("Python engineer", found or "")
        self.assertEqual(found, self.session.local("/jobs Python & SQL"))
        self.assertEqual(self.transport.call_args.args[0], "api.hirify.me")
        method, path = self.conn.request.call_args.args
        self.assertEqual(method, "GET")
        self.assertTrue(path.startswith("/api/agent/vacancies?"))
        self.assertIn("search=Python+%26+SQL", path)
        self.assertNotIn("fake-test-value", path)
        self.assertEqual(
            self.conn.request.call_args.kwargs["headers"]["Authorization"], "Bearer fake-test-value"
        )
        with self.assertRaises(HirifyError):
            self.session.local("/job 42 открыть")
        self.assertIn("лимит", self.session.local("/job 42") or "")
        self.assertEqual(self.conn.request.call_count, 1)
        self.assertIn("Build APIs", self.session.local("/job 42 открыть") or "")
        self.assertEqual(self.conn.request.call_args.args, ("GET", "/api/agent/vacancies/42"))
        self.assertIn("Build APIs", self.session.local("/job 42") or "")
        self.assertEqual(self.conn.request.call_count, 2)
        self.assertFalse(any("job" in t.name for t in self.session.tools))
        self.assertEqual(self.session.history_size, 0)
        self.assertNotIn("Build APIs", str(self.session.request()))
        self.assertTrue(_is_sensitive_history_line("/jobs Python"))
        self.session.reset()
        with self.assertRaises(HirifyError):
            self.session.local("/job 42")
        self.assertEqual(self.conn.request.call_count, 2)

    def test_no_network_on_invalid_input_or_missing_key(self) -> None:
        for cmd in (
            "/jobs",
            "/jobs token=synthetic_marker",
            "/job 12",
            "/job 42/reveal",
            "/job 1 открыть",
        ):
            with self.subTest(cmd=cmd), self.assertRaises(HirifyError):
                self.session.local(cmd)
        self.key.return_value = ""
        with self.assertRaises(HirifyError):
            self.session.local("/jobs Python")
        self.transport.assert_not_called()
        with patch.dict("os.environ", HIRIFY_AGENT_KEY="fake-test-value"):
            self.assertFalse(credential("https://elsewhere.example/v1", "HIRIFY_AGENT_KEY"))

    def test_error_redirect_and_timeout_are_never_retried_or_exposed(self) -> None:
        for result in (
            response("private info", 302),
            response("private info", 429),
            TimeoutError(),
            response({"bad": True}),
        ):
            self.session.reset()
            self.conn.reset_mock()
            self.conn.getresponse.side_effect = [result]
            for _ in range(2):
                with self.assertRaises(HirifyError) as error:
                    self.session.local("/jobs Python")
                self.assertNotIn("private info", str(error.exception))
            self.assertEqual(self.conn.request.call_count, 1)
            self.conn.close.assert_called_once()

    def test_size_limit_and_sensitive_query_or_response(self) -> None:
        with self.assertRaises(HirifyError):
            self.session.local("/jobs HIRIFY_AGENT_KEY=made-up")
        with self.assertRaises(HirifyError):
            self.session.local("/jobs fake-test-value")
        self.transport.assert_not_called()
        for data in ("fake-test-value", "x" * 524288):
            self.session.reset()
            self.conn.getresponse.return_value = response([{"vacancy_id": 10, "title": data}])
            with self.assertRaises(HirifyError):
                self.session.local("/jobs Python")

    def test_long_description_marks_truncation_and_drops_control_characters(self) -> None:
        self.conn.getresponse.side_effect = [
            response(CARDS),
            response({"description": "\x1b]52;fake\x07" + "x" * 5400}),
        ]
        self.session.local("/jobs SQL")
        self.session.local("/job 42")
        text = self.session.local("/job 42 открыть") or ""
        self.assertNotIn("\x1b", text)
        self.assertNotIn("\x07", text)
        self.assertTrue(text.endswith("… [обрезано]"))

    def test_cancel_and_mismatched_read(self) -> None:
        self.conn.getresponse.side_effect = [
            response(CARDS),
            response({"vacancy_id": 77, "description": "wrong"}),
        ]
        self.session.local("/jobs SQL")
        self.session.local("/job 42")
        self.session.local("/job отмена")
        with self.assertRaises(HirifyError):
            self.session.local("/job 42 открыть")
        self.assertEqual(self.conn.request.call_count, 1)
        self.session.local("/job 42")
        with self.assertRaises(HirifyError):
            self.session.local("/job 42 открыть")
        self.assertEqual(self.conn.request.call_count, 2)
