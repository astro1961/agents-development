import io
import json
import os
import unittest
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent import __version__
from agent.config import load_profile
from agent.providers import Answer, ModelResponse, ProviderFailure, ToolBatch
from agent.tools import ToolCall
from evals.live_eval import SCENARIOS, _run_one
from evals.tool_eval import CASES, _periods, main, measure, measure_quality


class ToolEvalTests(unittest.TestCase):
    def test_smaller_russian_cap_applies_to_both_variants_only(self) -> None:
        profile = load_profile(model="nvidia")
        provider = Mock()
        provider.complete.return_value = Answer("Слово " * 160)
        rows = measure_quality(profile, provider, scenario="russian-pairs", pair=1, max_output=1024)
        self.assertEqual([row.steps[0].reserved_tokens for row in rows], [1024, 1024])
        self.assertTrue(all(row.passed for row in rows))
        for scenario, cap in (("fx-pairs", 512), ("russian-pairs", 0), ("russian-pairs", 2401)):
            with self.assertRaises(ValueError):
                measure_quality(profile, provider, scenario=scenario, max_output=cap)
        self.assertEqual(provider.complete.call_count, 2)

    def test_pair_selection_preserves_original_order_and_avoids_other_queries(self) -> None:
        profile = load_profile(model="gemini35")
        provider = Mock()
        provider.complete.return_value = Answer("{}")
        rows = measure_quality(profile, provider, scenario="fx-pairs", pair=2)
        self.assertEqual([row.trial for row in rows], [2, 2])
        self.assertEqual([row.variant for row in rows], ["explicit", "natural"])
        self.assertIn("2757200", provider.complete.call_args.args[0].messages[0].content)
        for pair in (0, 4):
            with self.assertRaises(ValueError):
                measure_quality(profile, provider, scenario="fx-pairs", pair=pair)
        self.assertEqual(provider.complete.call_count, 2)

    def test_nvidia_pairs_measure_length_script_and_truncation_without_text(self) -> None:
        provider = Mock()
        profile = load_profile(model="nvidia")
        provider.complete.side_effect = [
            ModelResponse(None, {"completion_tokens": 2400}, "length", 511),
            ModelResponse(
                Answer("Слово " * 151 + "пpимер marker"), {"completion_tokens": 200}, "stop", 0
            ),
            ProviderFailure("rate_limit"),
        ]
        rows = measure_quality(profile, provider, scenario="russian-pairs")
        self.assertEqual([row.status for row in rows], ["output_limit", "ok", "rate_limit"])
        self.assertEqual(
            [c.args[0].model.thinking for c in provider.complete.call_args_list],
            [True, False, False],
        )
        self.assertIsNone(rows[0].words)
        self.assertEqual(rows[0].reasoning_chars, 511)
        self.assertEqual((rows[1].words, rows[1].foreign_words), (153, 2))
        self.assertFalse(rows[1].passed)
        self.assertNotIn("marker", repr(rows))
        with self.assertRaises(ValueError):
            measure_quality(load_profile(model="gemini"), provider, scenario="russian-pairs")

    def test_fx_pairs_match_questions_isolate_history_and_alternate_order(self) -> None:
        provider = Mock()
        provider.complete.return_value = Answer("{}")
        rows = measure_quality(load_profile(model="gemini"), provider, scenario="fx-pairs")
        self.assertEqual(
            [row.variant for row in rows],
            ["natural", "explicit", "explicit", "natural", "natural", "explicit"],
        )
        requests = [c.args[0] for c in provider.complete.call_args_list]
        self.assertEqual(len({req.messages[0].content for req in requests}), 3)
        for i in (0, 2, 4):
            left, right = requests[i : i + 2]
            self.assertEqual(left.messages, right.messages)
            self.assertEqual(len(left.messages), 1)
            self.assertNotIn("calculate", left.messages[0].content)
            self.assertEqual([spec.name for spec in left.tools], ["calculate"])
            self.assertEqual(left.tools, right.tools)
            self.assertNotEqual(left.instructions, right.instructions)
        for row, req in zip(rows, requests, strict=True):
            self.assertEqual("calculate" in req.instructions, row.variant == "explicit")

    def test_quality_checks_use_fresh_sessions_and_only_synthetic_questions(self) -> None:
        profile = load_profile(model="gemini")
        provider = Mock()
        provider.complete.side_effect = [
            Answer(f"{profile.model.name}\n{__version__}"),
            ToolBatch(
                tuple(
                    ToolCall("calculate", {"expression": f"{n}/400"})
                    for n in (5000000, 7000000, 9000000)
                )
            ),
            Answer('{"5000000":12500,"7000000":17500,"9000000":22500}'),
            Answer("Сегодня мы обсудим удобный маршрут по городу. " * 24),
        ]
        records = measure_quality(profile, provider)
        self.assertEqual([r.case for r in records], ["identity", "fx", "russian"])
        self.assertTrue(all(r.passed for r in records))
        self.assertEqual([s.phase for s in records[1].steps], ["before_tool", "after_tool"])
        requests = [call.args[0] for call in provider.complete.call_args_list]
        self.assertEqual([len(req.messages) for req in requests], [1, 1, 5, 1])
        self.assertEqual(
            [[t.name for t in req.tools] for req in requests], [[], ["calculate"], [], []]
        )
        self.assertNotIn("calculate", requests[1].messages[0].content)
        for req in requests:
            self.assertNotIn("file_read", req.instructions)
            self.assertNotIn("user_memory_data", req.instructions)

    def test_correct_conversion_without_calculator_and_language_drift_fail(self) -> None:
        for actions in ([], [ToolCall("calculate", {"expression": "2+2"})]):
            provider = Mock()
            provider.complete.side_effect = [
                Answer("неизвестная модель 1.5 Pro"),
                *actions,
                Answer('{"5000000":12500,"7000000":17500,"9000000":22500}'),
                Answer("Пример текста про поездки. " * 40 + "помоwь"),
            ]
            identity, fx, language = measure_quality(load_profile(), provider)
            self.assertFalse(identity.passed)
            self.assertTrue(fx.checks["amounts"])
            self.assertFalse(fx.checks["calculated"])
            self.assertFalse(language.checks["russian_letters"])
            self.assertFalse(any(r.passed for r in (identity, fx, language)))

    def test_quality_stops_on_timeout_without_echoing_response(self) -> None:
        provider = Mock()
        provider.complete.side_effect = [Answer("private_marker"), ProviderFailure("timeout")]
        records = measure_quality(load_profile(), provider)
        self.assertEqual([r.status for r in records], ["ok", "timeout"])
        self.assertNotIn("private_marker", repr(records))

    def test_quality_cli_explicit_sse_models_and_missing_key(self) -> None:
        with (
            TemporaryDirectory() as home,
            patch.dict(os.environ, {"AGENT_HOME": home}, clear=True),
            patch("agent.llm.HTTPSConnection") as http,
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(["--model", "gemini", "--scenario", "quality"]), 2)
            self.assertEqual(json.loads(output.getvalue()), {"status": "missing_key"})
            http.assert_not_called()
            os.environ.update(
                GOOGLE_API_KEY="synthetic",
                NVIDIA_API_KEY="synthetic",
                ALIBABA_API_KEY="synthetic",
                CLOUDFLARE_API_TOKEN="synthetic",
                CLOUDFLARE_ACCOUNT_ID="a" * 32,
            )
            for name in ("gemini", "gemini35", "nvidia", "alibaba", "cloudflare"):
                with self.subTest(name=name):
                    http.reset_mock()
                    reply = http.return_value.getresponse.return_value
                    reply.status = 200
                    reply.readline.side_effect = [
                        b'data: {"choices":[{"delta":{"content":"private_marker"},'
                        b'"finish_reason":"stop"}]}\n',
                        b"data: [DONE]\n",
                    ] * 3
                    output = io.StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(main(["--model", name, "--scenario", "quality"]), 1)
                    report = json.loads(output.getvalue())
                    self.assertEqual((report["passed"], report["total"]), (0, 3))
                    self.assertNotIn("private_marker", output.getvalue())
                    self.assertEqual([row["status"] for row in report["turns"]], ["ok"] * 3)
                    calls = http.return_value.request.call_args_list
                    self.assertEqual(len(calls), 3)
                    for call in calls:
                        body = json.loads(call.args[2])
                        self.assertTrue(body["stream"])
                        self.assertEqual(body["model"], load_profile(model=name).model.name)
                        self.assertNotIn("private_marker", str(body))

    def test_live_scenarios_require_success_on_the_requested_file(self) -> None:
        case = next(s for s in SCENARIOS if s.name == "typo_doc_lookup")
        for path, expected in [
            ("", "FAIL"),
            ("Apps/app_01.txt", "FAIL"),
            ("missing.md", "FAIL"),
            ("Documents/guide/manual.md", "PASS"),
        ]:
            provider = Mock()
            plan: list[object] = [ToolCall("file_read", {"path": path})] if path else []
            provider.complete.side_effect = [*plan, Answer("4280")]
            self.assertEqual(_run_one(case, load_profile(), provider).verdict, expected)

    def test_strict_calls_and_token_accounting(self) -> None:
        profile = load_profile(model="gemini35")
        self.assertEqual(profile.model.name, "gemini-3.5-flash-lite")
        self.assertEqual(profile.model.base_url, load_profile(model="gemini").model.base_url)
        replies: list[object] = []
        for case in CASES:
            calls = tuple(
                ToolCall("calculate", {"expression": f"{x} - {y}"}) for x, y in case.values()
            )
            replies.append(ModelResponse(ToolBatch(calls), {"prompt_tokens": 115}))
            replies.append(Answer(json.dumps({k: x - y for k, (x, y) in case.items()})))
        provider = Mock()
        provider.complete.side_effect = replies
        records = measure(profile, provider)
        self.assertEqual(len(records), 3)
        for record in records:
            self.assertTrue(record.passed)
            before, after = record.steps
            self.assertEqual((before.phase, after.phase), ("before_tool", "after_tool"))
            self.assertEqual(before.required_context, 115 + profile.model.max_tokens)
            self.assertIsNone(after.required_context)
        for call in provider.complete.call_args_list:
            self.assertEqual([t.name for t in call.args[0].tools], ["calculate"])

    def test_no_false_success_on_missing_wrong_or_failed_calls(self) -> None:
        provider = Mock()
        provider.complete.side_effect = [
            Answer('{"2026-07":5276}'),
            ToolCall("calculate", {"expression": "1+1"}),
            Answer('{"2026-08":4955}'),
            ToolCall("calculate", {"expression": "1/0"}),
            Answer('{"2026-09":2333,"2026-10":6471}'),
        ]
        results = measure(load_profile(), provider)
        self.assertTrue(all(r.periods_ok and not r.passed for r in results))
        for answer in ['{"a":2,"b":1}', '{"a":1,"a":1,"b":2}', '{"a":true,"b":2}', "[1,2]"]:
            self.assertFalse(_periods(answer, {"a": 1, "b": 2}))

    def test_failure_after_tool_is_measured_without_repeating_request(self) -> None:
        provider = Mock()
        provider.complete.side_effect = [
            ToolCall("calculate", {"expression": "7411-2135"}),
            ProviderFailure("timeout"),
        ]
        records = measure(load_profile(), provider)
        self.assertEqual(len(records), 1)
        self.assertFalse(records[0].passed)
        self.assertEqual(records[0].steps[-1].phase, "after_tool")
        self.assertEqual(provider.complete.call_count, 2)
