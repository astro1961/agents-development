import json
import unittest
from unittest.mock import Mock

from agent.config import load_profile
from agent.providers import Answer, ModelResponse, ProviderFailure, ToolBatch
from agent.tools import ToolCall
from evals.live_eval import SCENARIOS, _run_one
from evals.tool_eval import CASES, _periods, measure


class ToolEvalTests(unittest.TestCase):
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
