import json
import os
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.budget import Budget
from agent.config import load_profile
from agent.improve import (
    DEMO_BUNDLE,
    DEMO_TASK,
    DOM,
    INV,
    ArithmeticExercise,
    Patch,
    compose,
    improve,
    improved,
)
from agent.probe import Probe, Run
from agent.providers import Answer, ModelResponse


class ImproveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.root)))
        self.exp = Probe(
            DEMO_BUNDLE,
            DEMO_TASK,
            Budget(20, 10),
            require=["19", "84"],
            executor=lambda _: ArithmeticExercise(),
        )

    def test_contrasts_and_immutable_profile(self) -> None:
        runs, edits = improve(self.exp)
        self.assertEqual(set(edits), {"inv", "dom"})
        self.assertEqual([r.metrics["coverage"] for r in runs], [50, 50, 100, 100])
        self.assertEqual([r.metrics["retries"] for r in runs], [1, 0, 1, 0])
        self.assertEqual(runs[-1].result.answer, "19\n84")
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

    def test_coverage_cannot_trade_one_required_fact_for_another(self) -> None:
        base = self.exp.run("base", DEMO_BUNDLE)
        other = replace(base, matched=frozenset({1}), metrics={**base.metrics, "retries": 0})
        self.assertFalse(improved(base, other))
        fewer_calls = replace(
            base,
            tool_counts=(("calculate", 1),),
            metrics={**base.metrics, "retries": 0},
        )
        two_calls = replace(base, tool_counts=(("calculate", 2),))
        self.assertFalse(improved(two_calls, fewer_calls))

    def test_combination_must_retain_each_selected_gain(self) -> None:
        original = self.exp.run

        def regress(name: str, path: Path) -> Run:
            result = original(name, path)
            if name == "Hprime":
                return replace(
                    result, matched=frozenset({0}), metrics={**result.metrics, "coverage": 50}
                )
            return result

        with patch.object(self.exp, "run", side_effect=regress):
            runs, edits = improve(self.exp)
        self.assertTrue(improved(runs[0], runs[-1]))
        self.assertFalse(edits)
        self.assertFalse((self.exp.path / "Hprime/bundle").exists())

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
            "memory/SOUL.md",
            "memory/USER.md",
            "memory/MEMORY.md",
            "memory/soul.md",
        ):
            with self.assertRaises(ValueError):
                Patch(path, "text")
        with self.assertRaises(ValueError):
            Patch("system.md", "token=sample")
        copied = compose(DEMO_BUNDLE, self.root / "clean", [])
        (copied / "memory/link.md").symlink_to(DEMO_BUNDLE / "system.md")
        with self.assertRaises(ValueError):
            compose(copied, self.root / "changed", [INV])

    def test_unimprovable_early_exit_and_oversized_patch_guard(self) -> None:
        from agent.providers import ModelResponse, ProviderFailure

        # output_limit on baseline must exit early without invoking Editor.
        editor_calls = Mock()
        exp = Probe(
            DEMO_BUNDLE,
            DEMO_TASK,
            Budget(8, 4),
            executor=lambda _: Mock(
                complete=Mock(return_value=ModelResponse(None, finish_reason="length"))
            ),
        )
        with patch("agent.improve.provider_for", editor_calls):
            runs, accepted = improve(exp, load_profile())
        self.assertEqual((len(runs), accepted), (1, {}))
        editor_calls.assert_not_called()

        # Malformed Editor JSON raises ProviderFailure("invalid_response"), not ValueError.
        exp2 = Probe(DEMO_BUNDLE, DEMO_TASK, Budget(8, 4), executor=lambda _: ArithmeticExercise())
        bad_editor = Mock()
        bad_editor.complete.return_value = ModelResponse(Answer('{"bad": 1}'))
        with (
            patch("agent.improve.provider_for", return_value=bad_editor),
            self.assertRaises(ProviderFailure) as err,
        ):
            improve(exp2, load_profile())
        self.assertEqual(err.exception.status, "invalid_response")

        # Oversized component patch is rejected in compose().
        big = compose(DEMO_BUNDLE, self.root / "bigbase", [])
        (big / "guardrails.md").write_text("x" * 7900)
        with self.assertRaises(ValueError):
            compose(big, self.root / "overflow", [Patch("guardrails.md", "y" * 200)])
