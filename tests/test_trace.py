import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.config import load_profile
from agent.core import run_task
from agent.demo import DemoProvider
from agent.providers import Answer, ModelResponse, ProviderFailure, ToolBatch
from agent.runtime import open_session
from agent.tools import ToolCall


class TraceTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(root), AGENT_TRACE="1"))
        self.profile = load_profile()
        self.runs = root / "profiles" / self.profile.profile_id / "runs"

    def test_opt_in_and_distinct_private_files(self) -> None:
        with patch.dict(os.environ, AGENT_TRACE="0"), open_session(self.profile) as session:
            run_task("2+2", session, DemoProvider())
        self.assertFalse(self.runs.exists())
        with open_session(self.profile) as session:
            run_task("  ", session, DemoProvider())
            self.assertFalse(self.runs.exists())
            for question in ("2+2", "3/0"):
                run_task(question, session, DemoProvider())
        paths = list(self.runs.glob("*/trajectory.json"))
        self.assertEqual(len(paths), 2)
        self.assertEqual(
            {json.loads(p.read_text())["status"] for p in paths}, {"ok", "invalid_arguments"}
        )
        for path in paths:
            self.assertEqual(S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(S_IMODE(path.parent.stat().st_mode), 0o700)
            self.assertEqual(json.loads(path.read_text())["id"], path.parent.name)

    def test_retry_batch_usage_and_no_private_text(self) -> None:
        profile = replace(self.profile, limits=replace(self.profile.limits, argument_retries=1))
        provider = Mock()
        provider.complete.side_effect = [
            ToolCall("calculate", {"private_field": "private_value"}),
            ModelResponse(
                ToolBatch(
                    (
                        ToolCall("calculate", {"expression": "812*102"}),
                        ToolCall("search_demo_jobs", {"query": "token=private_key"}),
                    )
                ),
                {"total_tokens": 80, "private_usage": 4},
                "tool_calls",
                14,
            ),
            Answer("private_answer"),
        ]
        # A random trace UUID may itself contain the numeric privacy marker.
        with (
            patch("agent.trace.uuid4", return_value=Mock(hex="b" * 32)),
            open_session(profile) as session,
        ):
            result = run_task("private_question", session, provider)
        self.assertEqual(result.status, "ok")
        raw = next(self.runs.glob("*/trajectory.json")).read_text()
        for value in ("private", "812", "82824", "Совпадений", "token="):
            self.assertNotIn(value, raw)
        data = json.loads(raw)
        events = data["events"]
        self.assertEqual([e["step"] for e in events], [1, 1, 2, 2, 2, 3])
        self.assertEqual(events[1]["status"], "invalid_arguments")
        self.assertEqual(events[1]["extra_arguments"], 1)
        self.assertEqual(events[2]["reasoning_chars"], 14)
        self.assertEqual(events[2]["usage"], {"total_tokens": 80})
        self.assertEqual(events[3]["arguments"], {"expression": "[redacted]"})
        self.assertEqual(events[4]["tool"], "search_demo_jobs")
        self.assertTrue(all(e["duration_ms"] >= 0 for e in events))
        self.assertEqual(data["tool_calls"], 2)

    def test_denial_failed_model_and_malicious_metadata(self) -> None:
        profile = replace(self.profile, confirm_tools=frozenset({"calculate"}))
        provider = Mock()
        provider.complete.side_effect = [
            ToolCall("calculate", {"expression": "4*3"}),
            ToolCall("private_unknown", {}),
            ProviderFailure("private_error"),
            ModelResponse(None, {"completion_tokens": 100}, "length", 90),
        ]
        with open_session(profile) as session:
            for _ in range(4):
                run_task("request", session, provider)
        files = [path.read_text() for path in self.runs.glob("*/trajectory.json")]
        self.assertNotIn("private", "".join(files))
        states = {json.loads(raw)["events"][-1]["status"] for raw in files}
        self.assertEqual(states, {"forbidden_tool", "unknown_tool", "error", "output_limit"})

    def test_symlink_refused_without_losing_result(self) -> None:
        self.runs.parent.mkdir(parents=True)
        self.runs.symlink_to(self.runs.parent)
        with open_session(self.profile) as session, self.assertLogs("agent", "WARNING") as log:
            result = run_task("20+2", session, DemoProvider())
        self.assertEqual(result.answer, "22")
        self.assertIn("trace_write_failed", log.output[0])
        self.assertFalse(list(self.runs.glob("*/trajectory.json")))

    def test_trace_retention_prunes_oldest_runs(self) -> None:
        with patch.dict(os.environ, AGENT_TRACE_MAX_RUNS="2"), open_session(self.profile) as sess:
            for q in ("1+1", "2+2", "3+3", "4+4"):
                run_task(q, sess, DemoProvider())
        self.assertEqual(len(list(self.runs.glob("*/trajectory.json"))), 2)
