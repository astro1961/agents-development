import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.config import load_profile
from agent.providers import Answer, ModelResponse, ProviderFailure, ToolBatch
from agent.tools import ToolCall
from evals.context_eval import run_context
from evals.live_eval import main


class ContextBenchmarkTests(unittest.TestCase):
    def test_real_file_observations_and_history_are_required(self) -> None:
        profile = load_profile()
        metrics = run_context(profile)
        self.assertEqual([m.calls for m in metrics], [7, 0, 0, 0, 1])
        self.assertEqual([m.facts_visible for m in metrics], [None, True, True, True, None])
        self.assertTrue(all(m.passed for m in metrics))
        self.assertEqual([len(m.request_chars) for m in metrics], [8, 1, 1, 1, 2])
        self.assertTrue(all(m.history_chars <= profile.limits.history_chars for m in metrics))
        self.assertLess(metrics[3].request_chars[0], metrics[1].request_chars[0])
        self.assertTrue(all(m.total_tokens is None for m in metrics))
        # If no observations survive, the offline provider cannot invent the expected answer.
        limits = replace(profile.limits, history_turns=0)
        missing = run_context(replace(profile, limits=limits))
        self.assertFalse(missing[1].answer_ok)
        self.assertFalse(missing[1].facts_visible)
        self.assertFalse(replace(missing[1], answer_ok=True).passed)
        self.assertFalse(missing[2].answer_ok)
        self.assertEqual(missing[3].status, "compact_skipped")
        self.assertTrue(missing[-1].passed)

    def test_fact_in_middle_is_visible_if_retained(self) -> None:
        profile = load_profile()
        limits = replace(profile.limits, history_chars=60000)
        retained = run_context(replace(profile, limits=limits), fact_line=50)
        self.assertTrue(all(m.passed for m in retained))
        # Even with ample history, seven repeated files should fit in less than
        # the size of one raw read, starting with the very first model turn.
        self.assertLess(max(retained[0].request_chars), limits.max_result_chars)
        for cap in (48000, 12000, 6000):
            for line in (1, 27, 50, 89, 100):
                with self.subTest(cap=cap, line=line):
                    limited = replace(profile.limits, history_chars=cap)
                    turns = run_context(replace(profile, limits=limited), fact_line=line)
                    self.assertTrue(all(t.passed for t in turns))
                    self.assertTrue(all(t.history_chars <= cap for t in turns))
                    self.assertLess(max(turns[0].request_chars), limits.max_result_chars)
                    self.assertLess(turns[1].request_chars[0], limits.max_result_chars)
        tiny = replace(profile.limits, history_chars=512)
        lost = run_context(replace(profile, limits=tiny), fact_line=50)
        self.assertFalse(lost[1].passed)
        self.assertLess(lost[1].request_chars[0], retained[1].request_chars[0])
        self.assertTrue(lost[-1].passed)

    def test_live_protocol_requires_correct_paths_fresh_values_and_complete_usage(self) -> None:
        provider = Mock()
        calls = tuple(ToolCall("file_read", {"path": f"{i}.txt"}) for i in (1, 2, 3, 4, 5, 6, 7, 6))
        provider.complete.side_effect = [
            ModelResponse(ToolBatch(calls), {"total_tokens": 50}),
            ModelResponse(Answer("Готово"), {"prompt_tokens": 81, "completion_tokens": 4}),
            ModelResponse(Answer("K1-4163"), {"prompt_tokens": 37}),
            Answer("K7-3650"),
            Answer("K1-4163 K7-3650"),
            ToolCall("file_read", {"path": "1.txt"}),
            Answer("K1-4163"),
        ]
        records = run_context(load_profile(), provider)
        self.assertTrue(records[0].answer_ok)
        self.assertFalse(records[0].tools_ok)
        self.assertEqual((records[0].calls, records[0].requested_calls), (7, 8))
        self.assertEqual(records[0].total_tokens, 135)
        self.assertIsNone(records[1].total_tokens)
        self.assertTrue(records[-1].tools_ok)
        self.assertFalse(records[-1].answer_ok)
        for sent in provider.complete.call_args_list:
            self.assertEqual([s.name for s in sent.args[0].tools], ["file_read"])

    def test_cli_offline_never_opens_provider_and_json_is_metadata_only(self) -> None:
        out = io.StringIO()
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, AGENT_LOG_PATH=str(Path(tmp) / "log.jsonl")),
            patch("evals.live_eval.provider_for") as factory,
            redirect_stdout(out),
        ):
            code = main(
                [
                    "--scenario",
                    "context",
                    "--offline",
                    "--model",
                    "gemini",
                    "--json",
                    "--history-chars",
                    "12000",
                    "--fact-line",
                    "100",
                ]
            )
            self.assertEqual(code, 0)
            factory.assert_not_called()
            self.assertNotIn("K1-", out.getvalue())
            report = json.loads(out.getvalue())
            self.assertEqual(report["passed"], 5)
            self.assertEqual(report["history_limit"], 12000)
            self.assertEqual(report["fact_line"], 100)
            self.assertIsNone(report["total_tokens"])
            self.assertEqual(
                report["request_chars"], sum(sum(row["request_chars"]) for row in report["turns"])
            )

    def test_cli_requires_compaction_and_explicit_live_selection(self) -> None:
        with (
            patch.dict(os.environ, MODEL=""),
            patch("evals.live_eval.provider_for") as factory,
            redirect_stderr(io.StringIO()),
        ):
            for flags in (
                [],
                ["--offline", "--history-chars", "0"],
                ["--offline", "--fact-line", "101"],
            ):
                with self.assertRaises(SystemExit) as raised:
                    main(["--scenario", "context", *flags])
                self.assertEqual(raised.exception.code, 2)
            factory.assert_not_called()

    def test_provider_failure_keeps_usage_and_stops_after_failed_setup(self) -> None:
        provider = Mock()
        provider.complete.side_effect = ProviderFailure("rate_limit", usage={"total_tokens": 9})
        out = io.StringIO()
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, AGENT_LOG_PATH=str(Path(tmp) / "log.jsonl")),
            patch("evals.live_eval.provider_for", return_value=provider),
            redirect_stdout(out),
        ):
            code = main(["--scenario", "context", "--model", "gemini", "--json"])
        self.assertEqual(code, 1)
        provider.close.assert_called_once_with()
        report = json.loads(out.getvalue())
        self.assertEqual(len(report["turns"]), 1)
        self.assertEqual(report["turns"][0]["status"], "rate_limit")
        self.assertEqual(report["total_tokens"], 9)
        self.assertEqual(report["passed"], 0)
