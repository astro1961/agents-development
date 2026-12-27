import io
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.budget import Budget
from agent.cli import main
from agent.config import Profile, load_profile
from agent.providers import Answer, ModelResponse, Request
from agent.study import Study, chunks, consensus


class StudyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.root)))

    def test_shapes_with_same_engine(self) -> None:
        for name, expected in {
            "direct": 1,
            "plan": 2,
            "reflect": 2,
            "vote": 3,
            "roles": 4,
            "debate": 7,
            "mixture": 7,
            "tree": 7,
            "graph": 5,
        }.items():
            with self.subTest(name=name):
                output = Study([load_profile()], Budget(14, 7)).run("2+3", name)
                self.assertEqual(output.answer, "5")
                self.assertEqual(len(output.stages), expected)
                self.assertEqual(output.metrics()["steps"], 2 * expected)

    def test_no_consensus_and_verifier(self) -> None:
        self.assertIsNone(consensus(["yes", "no", "unknown"]))
        self.assertEqual(consensus([" A ", "a", "b"]), " A ")
        output = Study([load_profile()], Budget(15, 8)).run(
            "2+3", "tree", verify=lambda a: a == "5"
        )
        self.assertEqual((output.answer, len(output.stages)), ("5", 6))
        failed = Study([load_profile()], Budget(15, 8)).run("2+3", "graph", verify=lambda a: False)
        self.assertEqual(failed.status, "verification_failed")
        self.assertIsNone(failed.answer)

    def test_distinct_models_and_document_links(self) -> None:
        class Reader:
            def __init__(self, name: str) -> None:
                self.name = name

            def complete(self, request: Request, *, timeout: float) -> ModelResponse:
                prior = request.history[0].answer if request.history else ""
                if "Свяжи факты" in request.instructions:
                    return ModelResponse(Answer(prior))
                return ModelResponse(Answer(self.name + " " + str("Маяк" in prior)))

        def client(p: Profile) -> Reader:
            return Reader(p.profile_id)

        profiles = [replace(load_profile(), profile_id=role) for role in ("left", "right")]
        document = "a" * 2900 + "Маяк" + "b" * 900
        self.assertEqual(len(chunks(document)), 2)
        study = Study(profiles, Budget(4, 0), executor=client)
        output = study.run("тема", "document", document=document)
        self.assertEqual(json.loads(output.answer or ""), ["left True", "right True"])
        self.assertEqual(study.run("q", "roles").status, "budget_limit")

    def test_json_report_never_contains_task_or_response(self) -> None:
        out = io.StringIO()
        with patch("sys.stdout", out):
            result = main(["study", "--json", "--strategy", "vote", "--repeat", "2", "791*9"])
        self.assertEqual(result, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["answers"], ["7119", "7119"])
        stored = json.loads(Path(data["path"]).read_text())
        self.assertNotIn("answers", stored)
        self.assertNotIn("791*9", str(stored))
        self.assertEqual(len(stored["runs"]), 2)
