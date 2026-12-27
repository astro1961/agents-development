import unittest
from dataclasses import replace
from unittest.mock import Mock

from agent.budget import Budget
from agent.config import Limits, demo_profile
from agent.core import run_task
from agent.hooks import Hook, TaskContext
from agent.providers import Answer, Observation, ProviderFailure, Request, Turn
from agent.runtime import open_session
from agent.tools import ToolCall, ToolSpec


class ContextTests(unittest.TestCase):
    def test_trim_oldest_complete_pairs_without_mutating_history(self) -> None:
        profile = replace(
            demo_profile(), tools=frozenset(), instructions="role", limits=Limits(context_chars=12)
        )
        with open_session(profile) as session:
            session.remember("old", "old")
            session.remember("new", "new")
            req = session.request("go")
            self.assertEqual(req.history, (Turn("new", "new"),))
            self.assertEqual(session.history_size, 2)
            self.assertIn("12/12", session.local("/context") or "")
            self.assertEqual(session.request("longer").history, ())
            session.reset()
            self.assertEqual(session.last_context_chars, 0)

    def test_select_relevant_turn_and_preserve_order_with_byte_budget(self) -> None:
        history = (Turn("Маяк", "пятница"), Turn("Отдых", "суббота"), Turn("Маяк", "среда"))
        bare = Request("role", (), "Маяк", (), ())
        request = replace(bare, history=history)
        fitted, _ = request.fit_context(30)
        self.assertEqual(fitted.history, (history[0], history[2]))
        budget = Budget(2, 0, tokens=10000)
        expected = replace(bare, history=(history[2],))
        _, full = budget.model(expected)
        cap = full - expected.model.max_tokens + 1
        fitted, reserved = Budget(1, 0, tokens=cap).model(request)
        self.assertEqual(
            (fitted.history, reserved, fitted.model.max_tokens), (expected.history, cap, 1)
        )
        with self.assertRaises(ProviderFailure):
            Budget(1, 0, tokens=cap).model(replace(request, require_history=True))

    def test_check_after_hook_before_provider(self) -> None:
        class Large(Hook):
            def before_model(self, ctx: TaskContext, request: Request) -> Request:
                return replace(request, instructions="x" * 500)

        with self.assertRaises(ValueError):
            Limits(context_chars=0)
        provider = Mock()
        profile = replace(demo_profile(), tools=frozenset(), limits=Limits(context_chars=500))
        with open_session(profile, hooks=(Large(),)) as session:
            result = run_task("q", session, provider)
        self.assertEqual((result.status, result.steps), ("context_limit", 0))
        provider.complete.assert_not_called()

    def test_schema_and_observations_are_counted(self) -> None:
        spec = ToolSpec("op", "описание", ("arg",))
        call = ToolCall("op", {"arg": "текст"})
        request = Request("i", (), "q", (spec,), (Observation(call, "ответ"),))
        _, size = request.fit_context(1000)
        self.assertGreater(size, len("iописаниеqopтекстответ"))
        with self.assertRaises(ProviderFailure):
            request.fit_context(size - 1)
        self.assertEqual(request.fit_context(size)[0], request)
        self.assertLess(replace(request, tools=()).fit_context(size)[1], size)
        self.assertLess(replace(request, observations=()).fit_context(size)[1], size)

    def test_tool_result_can_stop_following_step(self) -> None:
        base = demo_profile()
        with open_session(base) as session:
            _, minimum = session.request("2+2").fit_context(10000)
        profile = replace(base, limits=Limits(context_chars=minimum))
        provider = Mock()
        provider.complete.side_effect = [ToolCall("calculate", {"expression": "2+2"}), Answer("4")]
        with open_session(profile) as session:
            result = run_task("2+2", session, provider)
        self.assertEqual((result.status, result.steps, result.tool_calls), ("context_limit", 1, 1))
        provider.complete.assert_called_once()
