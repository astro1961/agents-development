import json
import os
import shutil
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import Mock, patch

from agent.budget import Budget
from agent.cli import main
from agent.config import DEFAULT_PROFILE, Profile
from agent.demo import DemoProvider
from agent.probe import Probe, diff_runs
from agent.providers import Answer, ModelResponse, Request
from agent.storage import profile_path


class ProbeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.root / "home")))
        self.bundle = shutil.copytree(
            DEFAULT_PROFILE.parents[1] / "harnesses/assistant", self.root / "profile"
        )

    def test_concurrent_homes_and_shared_limits(self) -> None:
        gate = Barrier(2)
        seen = set()

        def execute(profile: Profile) -> DemoProvider:
            path = profile_path(profile.profile_id)
            seen.add(path)
            gate.wait(timeout=3)
            return DemoProvider()

        budget = Budget(5, 1)
        exp = Probe(self.bundle, "3+5", budget, executor=execute)
        runs = exp.compare({"one": self.bundle, "two": self.bundle})
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(not p.exists() for p in seen))
        self.assertEqual({r.result.status for r in runs}, {"budget_limit", "ok"})
        self.assertEqual((budget.steps, budget.calls), (2, 0))
        self.assertEqual(len(list(exp.path.glob("*/trajectory.json"))), 2)
        self.assertFalse((exp.path.parents[1] / "MEMORY.md").exists())

    def test_compare_and_redaction(self) -> None:
        class Reply:
            def complete(self, request: Request, *, timeout: float) -> ModelResponse:
                return ModelResponse(Answer("private-answer covered"), {"total_tokens": 9})

        exp = Probe(
            self.bundle,
            "private-question",
            Budget(4, 0),
            require=("covered", "missing"),
            executor=lambda _: Reply(),
            workers=1,
        )
        first, second = exp.compare({"base": self.bundle, "other": self.bundle})
        exp.report([first, second])
        self.assertEqual(first.metrics["coverage"], 50)
        self.assertEqual(diff_runs(first, second)["tokens"], 0)
        for path in exp.path.rglob("*.json"):
            self.assertNotIn("private-", path.read_text())

    def test_only_host_citations_count_and_titles_do_not_add_coverage(self) -> None:
        (self.bundle / "harness.toml").write_text('toolsets=["web"]\ntools=[]\n')
        remote = Mock()
        remote.complete.return_value = Answer("Факт [1].")
        exp = Probe(
            self.bundle,
            "/search пример",
            Budget(4, 2),
            require=["только заголовок"],
            executor=lambda _: remote,
        )
        item = {"title": "только заголовок", "url": "https://example.org", "content": "ответ"}
        with patch("agent.web._tavily", return_value=[item]):
            result = exp.run("verified", self.bundle)
        self.assertEqual(result.metrics["citations"], 1)
        self.assertEqual(result.metrics["coverage"], 0)
        exp.question = "пример"
        remote.complete.return_value = Answer(
            "https://example.org/index/[42]\n\nИсточники\n```\n[1] Выдумка\n```"
        )
        fake = exp.run("unverified", self.bundle)
        self.assertEqual(fake.result.status, "ok")
        self.assertEqual(fake.metrics["citations"], 0)

    def test_limits_timeout_and_protected_config(self) -> None:
        exp = Probe(self.bundle, "1+2", Budget(1, 1, 0))
        self.assertEqual(exp.run("H0", self.bundle).result.status, "timeout")
        path = self.bundle / "harness.toml"
        path.write_text(path.read_text() + "\n# changed\n")
        with self.assertRaises(ValueError):
            exp.run("H1", self.bundle)
        with self.assertRaises(ValueError):
            exp.run("../x", self.bundle)

    def test_cli_json(self) -> None:
        output = StringIO()
        with patch("sys.stdout", output):
            code = main(
                [
                    "probe",
                    "--json",
                    "--profile",
                    str(self.bundle),
                    "--candidate",
                    str(self.bundle),
                    "6*7",
                ]
            )
        self.assertEqual(code, 0)
        data = json.loads(output.getvalue())
        self.assertEqual(len(data["runs"]), 2)
        self.assertIsNone(data["runs"][0]["metrics"]["tokens"])
        self.assertIsNone(data["runs"][0]["metrics"]["coverage"])
        from agent.probe import contains_term

        self.assertFalse(contains_term("дата 2026-5", "-5"))
        self.assertTrue(contains_term("разность: -5", "-5"))

    def test_numeric_boundary_rejects_1984_for_19_and_84(self) -> None:
        exp = Probe(
            self.bundle,
            "q",
            Budget(4, 0),
            require=("19", "84"),
            executor=lambda _: Mock(complete=Mock(return_value=ModelResponse(Answer("1984")))),
            workers=1,
        )
        run = exp.run("concat", self.bundle)
        self.assertEqual(run.metrics["coverage"], 0)
        self.assertEqual(run.matched, frozenset())
