import os
import shutil
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.budget import Budget
from agent.config import load_profile
from agent.core import run_task
from agent.demo import DemoProvider
from agent.improve import DEMO_BUNDLE
from agent.providers import Answer, ModelResponse
from agent.runtime import open_session
from agent.tools import ToolCall


class DelegateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.root / "home")))
        self.bundle = shutil.copytree(DEMO_BUNDLE, self.root / "profile")
        self.profile = load_profile(self.bundle)

    def test_delegated_calculation_and_limits(self) -> None:
        question = "/delegate analyst 12*7"
        with open_session(self.profile) as session:
            result = run_task(question, session, DemoProvider())
            self.assertEqual((result.steps, result.tool_calls), (3, 2))
            self.assertEqual(result.answer, "84")
            self.assertEqual(session.history_size, 1)
            limited = run_task(question, session, DemoProvider(), budget=Budget(2, 2))
            self.assertEqual(
                (limited.status, limited.steps, limited.tool_calls), ("budget_limit", 1, 1)
            )
            self.assertEqual(
                run_task(question, session, DemoProvider(), budget=Budget(5, 1)).status,
                "budget_limit",
            )

    def test_no_history_and_counts_include_child(self) -> None:
        model = Mock()
        model.complete.side_effect = [
            ModelResponse(
                ToolCall("delegate", {"agent": "analyst", "task": "report"}), {"total_tokens": 4}
            ),
            ModelResponse(Answer("child"), {"total_tokens": 10}),
            ModelResponse(Answer("parent"), {"total_tokens": 3}),
        ]
        with open_session(self.profile) as session:
            session.remember("old", "private-history")
            result = run_task("test", session, model)
            child = model.complete.call_args_list[1].args[0]
            self.assertEqual(child.history, ())
            self.assertNotIn("private-history", str(child))
            self.assertEqual(
                {t.name for t in child.tools},
                {"calculate"},
            )
            self.assertEqual(result.usage, {"total_tokens": 17})
            self.assertEqual((result.steps, result.tool_calls), (3, 1))

    def test_confirmation_is_not_bypassed(self) -> None:
        profile = replace(self.profile, confirm_tools=frozenset({"calculate"}))
        with open_session(profile) as session:
            result = run_task("/delegate analyst 12*7", session, DemoProvider())
            self.assertEqual((result.status, result.tool_calls), ("forbidden_tool", 1))

    def test_child_cannot_expand_access_or_choose_provider(self) -> None:
        for config in (
            'tools=["delegate"]',
            'tools=["web_search"]',
            'tools=["memory_search"]',
            'tools=["search_demo_jobs"]',
            'tools=[]\nprovider="demo"',
            "tools=[]\n[limits]\nmax_steps=50",
        ):
            path = self.bundle / "subagents/analyst.toml"
            path.write_text('instructions="q"\n' + config)
            with self.assertRaises(ValueError), open_session(self.profile):
                pass
