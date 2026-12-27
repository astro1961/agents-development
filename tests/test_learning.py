import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.budget import Budget
from agent.config import load_profile
from agent.core import run_task
from agent.demo import DemoProvider
from agent.improve import DEMO_BUNDLE, DEMO_TASK, INV, ArithmeticExercise, improve
from agent.learning import Reflector
from agent.probe import Probe
from agent.providers import Answer
from agent.runtime import open_session
from agent.tools import ToolCall


class LearningTests(unittest.TestCase):
    def setUp(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(home)))
        self.profile = load_profile(DEMO_BUNDLE)
        self.library = Reflector(self.profile)

    def test_only_verified_fragments_are_retrieved_by_editor(self) -> None:
        exp = Probe(
            DEMO_BUNDLE,
            DEMO_TASK,
            Budget(22, 12),
            require=("19", "84"),
            executor=lambda _: ArithmeticExercise(),
        )
        runs, accepted = improve(exp)
        self.assertEqual(len(accepted), 2)
        text = self.library.index.read_text()
        self.assertIn(runs[0].trace_id, text)
        self.assertIn(runs[-1].trace_id, text)
        self.assertNotIn(DEMO_TASK, text)
        self.assertEqual(self.library.save(runs, accepted), 0)
        self.assertIn(INV.text, self.library.relevant("схема", runs[0]))
        self.assertEqual(
            self.library.relevant("несвязанный", replace(runs[0], evidence=frozenset())), ""
        )
        with open_session(self.profile) as session:
            self.assertNotIn(INV.text, session.request("q").instructions)
        self.assertEqual(self.library.save([runs[0], runs[1], runs[0]], accepted), 0)

    def test_draft_is_local_and_does_not_promote_on_tie(self) -> None:
        with open_session(self.profile, chat=True) as session:
            model = Mock()
            model.complete.side_effect = [
                ToolCall("calculate", {"expression": "bad"}),
                ToolCall("calculate", {"expression": "2+3"}),
                Answer("private-result"),
            ]
            run_task("private-question", session, model)
            listing = session.local("/drafts") or ""
            key = listing.split()[0]
            self.assertIn(INV.text, listing)
            self.assertNotIn("private-", listing)
            self.assertIn("не подтверждён", session.local(f"/probe {key} 2+3") or "")
            self.assertFalse(self.library.index.exists())
            self.assertIn("Укажите", session.local("/probe ../bad q") or "")
            self.assertEqual(model.complete.call_count, 3)

    def test_private_session_and_below_threshold_do_not_stage(self) -> None:
        with open_session(self.profile, chat=True) as session:
            run_task("2+3", session, DemoProvider())
            session.local("/private")
            run_task(DEMO_TASK, session, ArithmeticExercise())
            self.assertEqual(session.local("/drafts"), "Черновиков нет.")

    def test_staging_deduplication_corrupt_tolerance_and_case_commands(self) -> None:
        with open_session(self.profile, chat=True) as session:
            for _ in range(2):
                model = Mock()
                model.complete.side_effect = [
                    ToolCall("calculate", {"expression": "bad"}),
                    ToolCall("calculate", {"expression": "2+3"}),
                    Answer("ok"),
                ]
                run_task("вопрос", session, model)
            staging = self.library.root / "staging"
            self.assertEqual(len(list(staging.glob("*.json"))), 1)
            (staging / "corrupt.json").write_text("{broken")
            listing = session.local("/DRAFTS") or ""
            self.assertIn(INV.text, listing)
