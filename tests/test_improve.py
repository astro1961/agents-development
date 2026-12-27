import json
import os
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.budget import Budget
from agent.config import load_profile
from agent.improve import DEMO_BUNDLE, DEMO_TASK, DOM, INV, Patch, ShopExercise, compose, improve
from agent.probe import Probe
from agent.providers import Answer, ModelResponse


class ImproveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.root)))
        self.exp = Probe(
            DEMO_BUNDLE,
            DEMO_TASK,
            Budget(20, 10),
            require=["ozon", "wildberries"],
            executor=lambda _: ShopExercise(),
        )

    def test_contrasts_and_immutable_profile(self) -> None:
        runs, edits = improve(self.exp)
        self.assertEqual(set(edits), {"inv", "dom"})
        self.assertEqual([r.metrics["coverage"] for r in runs], [50, 50, 100, 100])
        self.assertEqual([r.metrics["retries"] for r in runs], [1, 0, 1, 0])
        self.assertIn("15 450,50 ₽", runs[-1].result.answer or "")
        target = self.exp.path / "Hprime/bundle"
        self.assertIn(INV.text, load_profile(target).instructions)
        self.assertNotIn(INV.text, load_profile(DEMO_BUNDLE).instructions)
        self.assertEqual(
            (target / "harness.toml").read_bytes(), (DEMO_BUNDLE / "harness.toml").read_bytes()
        )

    def test_llm_composer_cannot_invent_edits(self) -> None:
        editor = replace(load_profile(), provider="nvidia")
        llm = Mock()
        proposal = ModelResponse(Answer(json.dumps({"inv": asdict(INV), "dom": asdict(DOM)})))
        llm.complete.side_effect = [proposal, ModelResponse(Answer('{"use":["inv"]}'))]
        with patch("agent.improve.provider_for", return_value=llm):
            runs, edits = improve(self.exp, editor)
        self.assertEqual(edits, {"inv": INV})
        self.assertEqual(runs[-1].metrics["coverage"], 50)
        self.assertEqual(llm.complete.call_count, 2)
        self.assertEqual(llm.complete.call_args.args[0].tools, ())
        self.assertEqual(self.exp.budget.steps, 20 - 2 - sum(r.result.steps for r in runs))

    def test_no_evidence_no_promotion(self) -> None:
        _, edits = improve(self.exp, draft={"inv": Patch("guardrails.md", "Ничего нового.")})
        self.assertFalse(edits)
        self.assertFalse((self.exp.path / "Hprime").exists())

    def test_unverified_final_is_never_exported(self) -> None:
        self.exp.budget = Budget(9, 10)
        runs, edits = improve(self.exp)
        self.assertEqual(runs[-1].result.status, "budget_limit")
        self.assertFalse(edits)
        self.assertFalse((self.exp.path / "Hprime/bundle").exists())

    def test_edits_cannot_widen_permissions(self) -> None:
        for path in (
            "harness.toml",
            "hooks.toml",
            "../system.md",
            "skills/x/run.py",
            "subagents/a.toml",
            "/system.md",
            "memory/../system.md",
        ):
            with self.assertRaises(ValueError):
                Patch(path, "text")
        with self.assertRaises(ValueError):
            Patch("system.md", "token=sample")
        copied = compose(DEMO_BUNDLE, self.root / "clean", [])
        (copied / "memory/link.md").symlink_to(DEMO_BUNDLE / "system.md")
        with self.assertRaises(ValueError):
            compose(copied, self.root / "changed", [INV])
