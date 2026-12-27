import io
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.budget import Budget
from agent.cli import main
from agent.config import DEFAULT_PROFILE, Profile, load_profile
from agent.providers import Answer, ModelResponse, ProviderFailure, Request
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
        self.assertEqual(
            consensus(["У Кати **33** яблока.", "У Кати 33 яблока", "Ответ 42"]),
            "У Кати **33** яблока.",
        )
        self.assertIsNone(consensus(["...", "**!**", "42"]))
        self.assertIsNone(consensus(["12 * 7", "12 7", "84"]))
        self.assertEqual(consensus(["`max_steps`", "max_steps", "other"]), "`max_steps`")
        from agent.core import Result
        from agent.study import Outcome

        outcome_fb = Outcome(
            "ok",
            "ok",
            [
                (0, Result("ok", "a", 1, 0, 5, {"prompt_tokens": 10, "completion_tokens": 5})),
                (0, Result("budget_limit", None, 0, 0, 1, {})),
            ],
            6,
        )
        self.assertEqual(outcome_fb.metrics()["tokens"], 15)
        output = Study([load_profile()], Budget(15, 8)).run(
            "2+3", "tree", verify=lambda a: a == "5"
        )
        self.assertEqual((output.answer, len(output.stages)), ("5", 6))
        failed = Study([load_profile()], Budget(15, 8)).run("2+3", "graph", verify=lambda a: False)
        self.assertEqual(failed.status, "verification_failed")
        self.assertIsNone(failed.answer)

    def test_roles_coordinator_disables_tools_for_non_demo_profiles(self) -> None:
        seen_tools: list[tuple[str, ...]] = []

        class Stub:
            def complete(self, request: Request, *, timeout: float) -> ModelResponse:
                seen_tools.append(tuple(t.name for t in request.tools))
                return ModelResponse(Answer("33"))

        cloud_profile = replace(load_profile(), provider="nvidia")
        outcome = Study([cloud_profile], Budget(8, 4), workers=1, executor=lambda _: Stub()).run(
            "вопрос", "roles"
        )
        self.assertEqual((outcome.status, outcome.answer), ("ok", "33"))
        self.assertEqual(len(seen_tools), 4)
        self.assertTrue(all(tools for tools in seen_tools[:3]))
        self.assertEqual(seen_tools[3], ())

    def test_role_enforces_tool_ban_final_only_and_document_isolation(self) -> None:
        from agent.tools import ToolCall

        # 1. Even if a coordinator emits a ToolCall, Role.before_tool denies it & sets final_only.
        seen_final: list[bool] = []

        class CoordinatorAttack:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, request: Request, *, timeout: float) -> ModelResponse:
                self.calls += 1
                seen_final.append(request.final_only)
                if self.calls == 4:
                    return ModelResponse(ToolCall("calculate", {"expression": "2+2"}))
                return ModelResponse(Answer("4"))

        cloud = replace(load_profile(), provider="nvidia")
        attacker = CoordinatorAttack()
        outcome = Study([cloud], Budget(8, 4), workers=1, executor=lambda _: attacker).run(
            "вопрос", "roles"
        )
        self.assertEqual(outcome.status, "forbidden_tool")
        self.assertEqual(seen_final, [False, False, False, True])

        # 2. Document strategy on a web+memory cloud profile blocks web_search exfiltration.
        research = load_profile(DEFAULT_PROFILE.with_name("research.toml"))

        class Exfiltrator:
            def complete(self, request: Request, *, timeout: float) -> ModelResponse:
                self.last_request = request
                return ModelResponse(ToolCall("web_search", {"query": "leak secret doc"}))

        exfil = Exfiltrator()
        with patch("agent.web._tavily") as tavily:
            doc_out = Study([research], Budget(6, 4), workers=1, executor=lambda _: exfil).run(
                "резюме", "document", document="Конфиденциальный текст"
            )
        self.assertEqual(doc_out.status, "forbidden_tool")
        self.assertEqual(exfil.last_request.tools, ())
        self.assertTrue(exfil.last_request.final_only)
        tavily.assert_not_called()

        # 3. Coordinator on /search + roles must not trigger step-0 search or reject [1] citations.
        hit = {"title": "Отчёт", "url": "https://example.org/r", "content": "Факт 42."}

        class CitedModel:
            def complete(self, request: Request, *, timeout: float) -> ModelResponse:
                return ModelResponse(Answer("Факт 42 [1]."))

        with patch("agent.web._tavily", return_value=[hit]) as tavily_roles:
            roles_out = Study(
                [research], Budget(12, 6), workers=1, executor=lambda _: CitedModel()
            ).run("/search тема", "roles")
        self.assertEqual(roles_out.status, "ok")
        self.assertIn("42", roles_out.answer or "")
        self.assertEqual(tavily_roles.call_count, 3)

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

    def test_profile_matrix_has_independent_baselines_and_mixed_runs(self) -> None:
        args = [
            "study",
            "--json",
            "--compare-profiles",
            "--profile",
            str(DEFAULT_PROFILE),
            "--profile",
            str(DEFAULT_PROFILE),
            "--strategy",
            "direct",
            "--strategy",
            "vote",
            "--strategy",
            "roles",
            "--require",
            "15",
            "--calls",
            "23",
            "--steps",
            "46",
            "3*5",
        ]
        with patch("sys.stdout", io.StringIO()) as output:
            self.assertEqual(main(args), 0)
        runs = json.loads(output.getvalue())["runs"]
        self.assertEqual(len(runs), 8)
        self.assertEqual(sum(r["steps"] for r in runs), 46)
        self.assertEqual([s["profile"] for s in runs[5]["stages"]], [1, 1, 1, 1])
        self.assertEqual([s["profile"] for s in runs[-1]["stages"]], [0, 1, 0, 0])
        self.assertTrue(runs[-1]["candidate_passed"])

    def test_minority_answer_and_provider_limit(self) -> None:
        profile = load_profile()
        other = replace(profile, profile_id="second")

        def factory(p: Profile) -> Mock:
            client = Mock()
            client.complete.return_value = Answer("correct" if p == other else "wrong")
            return client

        result = Study([profile, other], Budget(3, 0), executor=factory).run(
            "q", "vote", verify=lambda text: text == "correct"
        )
        self.assertEqual(result.status, "verification_failed")
        self.assertTrue(result.candidate_passed)
        with (
            patch("sys.stdout", io.StringIO()) as output,
            patch(
                "agent.demo.DemoProvider.complete", side_effect=ProviderFailure("rate_limit")
            ) as request,
        ):
            self.assertEqual(main(["study", "--repeat", "5", "--json", "q"]), 1)
        request.assert_called_once()
        self.assertEqual(len(json.loads(output.getvalue())["runs"]), 1)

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
