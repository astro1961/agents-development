import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

from agent.config import load_profile
from agent.providers import Answer, ProviderFailure
from agent.tools import ToolCall
from evals.live_eval import main
from evals.report_eval import run_report

READ = ToolCall("table_read", {"path": "orders.csv"})
CALC = ToolCall("calculate", {"expression": "12+27+19"})
SAVE = ToolCall(
    "file_write",
    {"path": "report.md", "content": "Итог 58, среднее 19,33. Лучший месяц — февраль (27)."},
)
FINAL = Answer("Итого 61. Среднее 20,33.")


def scripted(*tail: object, save: ToolCall = SAVE) -> Mock:
    model = Mock()
    model.complete.side_effect = [READ, CALC, SAVE, Answer("Отмена"), save, Answer("Готово"), *tail]
    return model


class ReportTests(unittest.TestCase):
    def test_report_uses_fresh_file_and_isolated_sessions(self) -> None:
        model = scripted(READ, FINAL)
        with (
            patch("evals.live_eval.provider_for", return_value=model),
            redirect_stdout(io.StringIO()) as out,
        ):
            status = main(["--scenario", "report", "--model", "gemini", "--json"])
        self.assertEqual(status, 0, out.getvalue())
        data = json.loads(out.getvalue())
        self.assertTrue(data["passed"])
        self.assertIn("table_read", data["calls"]["recheck"])
        self.assertNotIn("февраль", out.getvalue())
        self.assertNotIn("orders.csv", out.getvalue())
        model.close.assert_called_once()

    def test_guess_stale_data_and_wrong_file_do_not_pass(self) -> None:
        for model, why in (
            (scripted(FINAL), "fresh_read"),
            (
                scripted(
                    READ,
                    FINAL,
                    save=ToolCall(
                        "file_write",
                        {
                            "path": "report.md",
                            "content": "Итого 58. Среднее 19,33. Февраль 27. Лучший месяц — март.",
                        },
                    ),
                ),
                "best_month",
            ),
            (scripted(READ, Answer("Сумма 161. Среднее 120,33.")), "new_total"),
            (
                scripted(
                    READ,
                    FINAL,
                    save=ToolCall(
                        "file_write",
                        {
                            "path": "report.md",
                            "content": "Итог 158. Среднее 19,33. Лучший месяц — февраль 27.",
                        },
                    ),
                ),
                "report_total",
            ),
            (
                scripted(
                    READ, FINAL, save=ToolCall("file_write", {"path": "other.md", "content": "x"})
                ),
                "write",
            ),
        ):
            result = run_report(load_profile(), model)
            self.assertFalse(result.passed)
            self.assertFalse(result.checks[why])

    def test_rate_limit_stops_and_live_model_required(self) -> None:
        model = Mock()
        model.complete.side_effect = ProviderFailure("rate_limit")
        result = run_report(load_profile(), model)
        self.assertEqual(result.status, "rate_limit")
        self.assertFalse(result.passed)
        self.assertEqual(model.complete.call_count, 1)
        with patch("evals.live_eval.provider_for") as factory, redirect_stderr(io.StringIO()):
            for args in (["--model", ""], ["--offline", "--model", "gemini"]):
                with self.assertRaises(SystemExit):
                    main(["--scenario", "report", *args])
            factory.assert_not_called()
