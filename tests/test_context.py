import unittest
from dataclasses import replace
from unittest.mock import Mock

from agent.budget import Budget
from agent.config import Limits, demo_profile
from agent.core import run_task
from agent.providers import Answer, Message, ProviderFailure, Request
from agent.runtime import open_session
from agent.tools import ToolCall, ToolSpec


class ContextTests(unittest.TestCase):
    def test_trim_oldest_complete_turns_without_mutating_transcript(self) -> None:
        profile = replace(
            demo_profile(), tools=frozenset(), instructions="role", limits=Limits(context_chars=12)
        )
        with open_session(profile) as session:
            session.remember("old", "old")
            session.remember("new", "new")
            req, size = session.request("go").fit_context(12)
            self.assertEqual([m.content for m in req.messages], ["new", "new", "go"])
            self.assertEqual(size, 12)
            self.assertEqual(session.history_size, 2)
            req_long, _ = session.request("longer").fit_context(12)
            self.assertEqual([m.content for m in req_long.messages], ["longer"])
            session.reset()
            self.assertEqual(session.last_context_chars, 0)

    def test_compact_older_tool_outputs_preserving_head_tail_and_latest_turn(self) -> None:
        c1 = ToolCall("file_read", {"path": "a.md"}, "c1")
        c2 = ToolCall("file_read", {"path": "b.md"}, "c2")
        big = "НАЧАЛО_А\n" + ("x" * 2000) + "\nВЫВОД: 4242"
        msgs = (
            Message("user", "проверь"),
            Message("assistant", "", tool_calls=(c1,)),
            Message("tool", big, tool_call_id="c1", tool_name="file_read"),
            Message("assistant", "", tool_calls=(c2,)),
            Message("tool", "короткий свежий ответ", tool_call_id="c2", tool_name="file_read"),
        )
        req = Request("sys", msgs)
        fitted, size = req.fit_context(900)
        self.assertLessEqual(size, 900)
        self.assertIn("НАЧАЛО_А", fitted.messages[2].content)
        self.assertIn("ВЫВОД: 4242", fitted.messages[2].content)
        self.assertIn("file_read", fitted.messages[2].content)
        self.assertEqual(fitted.messages[4].content, "короткий свежий ответ")

    def test_budget_drops_oldest_turn_under_token_cap(self) -> None:
        msgs = (
            Message("user", "старый вопрос"),
            Message("assistant", "старый ответ"),
            Message("user", "новый вопрос"),
        )
        req = Request("role", msgs)
        latest = Request("role", (msgs[-1],))
        _, full = Budget(2, 0, tokens=10000).model(latest)
        cap = full - latest.model.max_tokens + 1
        fitted, reserved = Budget(1, 0, tokens=cap).model(req)
        self.assertEqual(fitted.messages, (msgs[-1],))
        self.assertEqual((reserved, fitted.model.max_tokens), (cap, 1))

    def test_schema_and_tool_messages_are_counted(self) -> None:
        spec = ToolSpec("op", "описание", ("arg",))
        call = ToolCall("op", {"arg": "текст"}, "c1")
        msgs = (
            Message("user", "q"),
            Message("assistant", "", tool_calls=(call,)),
            Message("tool", "ответ", tool_call_id="c1", tool_name="op"),
        )
        req = Request("i", msgs, (spec,))
        _, size = req.fit_context(1000)
        self.assertGreater(size, len("iописаниеqopтекстответ"))
        with self.assertRaises(ProviderFailure):
            req.fit_context(size - 1)
        self.assertEqual(req.fit_context(size)[0], req)
        self.assertLess(replace(req, tools=()).fit_context(size)[1], size)

    def test_context_limit_before_provider_call(self) -> None:
        with self.assertRaises(ValueError):
            Limits(context_chars=0)
        provider = Mock()
        profile = replace(
            demo_profile(),
            tools=frozenset(),
            instructions="x" * 600,
            limits=Limits(context_chars=500),
        )
        with open_session(profile) as session:
            result = run_task("q", session, provider)
        self.assertEqual((result.status, result.steps), ("context_limit", 0))
        provider.complete.assert_not_called()

    def test_tool_result_can_trigger_final_only_or_context_limit(self) -> None:
        base = demo_profile()
        with open_session(base) as session:
            _, minimum = session.request("2+2").fit_context(10000)
        profile = replace(base, limits=Limits(context_chars=minimum))
        provider = Mock()
        provider.complete.side_effect = [ToolCall("calculate", {"expression": "2+2"}), Answer("4")]
        with open_session(profile) as session:
            result = run_task("2+2", session, provider)
        self.assertIn(result.status, ("ok", "context_limit"))
