import io
import json
import os
import unittest
from contextlib import chdir, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.chat import chat_loop
from agent.cli import main
from agent.config import Limits, Profile, demo_profile, load_profile
from agent.core import Result, run_task
from agent.demo import DemoProvider
from agent.harness import Session
from agent.hooks import AskUser, Cached, Deny, Hook, TaskContext, Verdict
from agent.policies import LanguageHook, detect_language
from agent.providers import Answer, Decision, Observation, Request, ToolBatch
from agent.runtime import open_session
from agent.tools import Registry, Tool, ToolCall, ToolSpec

PROFILE = Path(__file__).resolve().parents[1] / "agent" / "agent.toml"
CALL = ToolCall("calculate", {"expression": "4*3"})


class Trace(Hook):
    def __init__(self) -> None:
        self.events: list[str] = []

    def on_task_start(self, ctx: TaskContext) -> None:
        self.events.append("start")

    def before_model(self, ctx: TaskContext, request: Request) -> Request:
        self.events.append("request")
        return replace(request, instructions=request.instructions + " marker")

    def after_model(self, ctx: TaskContext, reply: Decision, *, last: bool) -> Decision:
        self.events.append("reply")
        return reply

    def before_tool(self, ctx: TaskContext, call: ToolCall) -> Verdict:
        self.events.append("check")
        return super().before_tool(ctx, call)

    def after_tool(self, ctx: TaskContext, observation: Observation) -> str:
        self.events.append("read")
        return observation.result.upper()

    def on_task_end(self, ctx: TaskContext, result: Result) -> None:
        self.events.append(result.status)


class Rule(Hook):
    def __init__(self, verdict: Verdict) -> None:
        self.verdict = verdict

    def before_tool(self, ctx: TaskContext, call: ToolCall) -> Verdict:
        return self.verdict


class HookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(chdir(self.root))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.root)))
        self.trace = Trace()
        self.work = Mock(return_value="data")
        self.tool = Tool(ToolSpec("calculate", "test", ("expression",)), self.work)
        self.profile = replace(demo_profile(), tools=frozenset({"calculate"}))
        self.provider = Mock()
        self.provider.complete.side_effect = [CALL, Answer("done")]

    def session(self, *hooks: Hook) -> Session:
        return Session(self.profile, Registry(self.tool), hooks=(*hooks, self.trace))

    def test_lifecycle_and_transformations(self) -> None:
        session = self.session()
        result = run_task("q", session, self.provider)
        self.assertEqual(result.answer, "done")
        self.assertEqual(
            self.trace.events,
            ["start", "request", "reply", "check", "read", "request", "reply", "ok"],
        )
        last = self.provider.complete.call_args.args[0]
        self.assertEqual(last.observations[0].result, "DATA")
        self.assertTrue(last.instructions.endswith(" marker"))
        self.work.assert_called_once()
        session.reset()
        self.assertEqual(self.trace.events.count("start"), 1)

    def test_cache_chains_after_tool_and_still_requires_consent(self) -> None:
        session = self.session(Rule(Cached("cached")), Rule(AskUser()), Rule(AskUser()))
        approve = Mock(return_value=True)
        result = run_task("q", session, self.provider, approve=approve)
        self.assertEqual((result.status, result.tool_calls), ("ok", 0))
        approve.assert_called_once_with(CALL)
        self.work.assert_not_called()
        req = self.provider.complete.call_args.args[0]
        self.assertEqual(req.observations[0].result, "CACHED")

    def test_denial_wins_over_cache_and_approval(self) -> None:
        approve = Mock(return_value=True)
        session = self.session(Rule(Cached("data")), Rule(AskUser()), Rule(Deny()))
        result = run_task("q", session, self.provider, approve=approve)
        self.assertEqual(result.status, "forbidden_tool")
        approve.assert_not_called()
        self.work.assert_not_called()
        self.assertEqual(self.trace.events[-1], "forbidden_tool")

    def test_cache_cannot_grant_access_or_overflow(self) -> None:
        for profile, status in (
            (replace(self.profile, tools=frozenset()), "forbidden_tool"),
            (
                replace(self.profile, limits=replace(self.profile.limits, max_result_chars=1)),
                "result_too_large",
            ),
        ):
            session = Session(profile, Registry(self.tool), hooks=[Rule(Cached("abc"))])
            self.assertEqual(run_task("4*3", session, DemoProvider()).status, status)
        self.work.assert_not_called()

    def test_profile_confirmation_per_call_and_fail_closed(self) -> None:
        path = self.root / "confirm.toml"
        path.write_text('instructions="test"\ntools=["calculate"]\nconfirm_tools=["calculate"]\n')
        with open_session(load_profile(path)) as session:
            self.assertIn("ApprovalHook", session.local("/hooks") or "")
            for consent in (False, True):
                result = run_task(
                    "4*3", session, DemoProvider(), approve=Mock(return_value=consent)
                )
                self.assertEqual(result.status, "ok" if consent else "forbidden_tool")
            self.assertEqual(run_task("4*3", session, DemoProvider()).status, "forbidden_tool")
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["--profile", str(path), "--json", "4*3"]), 1)
        self.assertEqual(json.loads(output.getvalue())["status"], "forbidden_tool")
        with (
            self.assertRaises(ValueError),
            open_session(replace(self.profile, confirm_tools=frozenset({"unknown"}))),
        ):
            pass

    def test_failures_end_once_and_do_not_leak(self) -> None:
        class Broken(Hook):
            def before_model(self, ctx: TaskContext, request: Request) -> Request:
                raise RuntimeError("synthetic private message")

            def on_task_end(self, ctx: TaskContext, result: Result) -> None:
                raise RuntimeError("synthetic private message")

        with self.assertLogs("agent", level="INFO") as log:
            result = run_task("test", self.session(Broken()), self.provider)
        self.assertEqual(result.status, "hook_error")
        self.assertEqual(self.trace.events, ["start", "hook_error"])
        self.provider.complete.assert_not_called()
        self.assertNotIn("synthetic private message", repr(log.output))

    def test_task_end_on_cancellation_and_empty_input(self) -> None:
        session = self.session()
        self.provider.complete.side_effect = KeyboardInterrupt
        self.assertEqual(run_task("test", session, self.provider).status, "cancelled")
        self.assertEqual(run_task(" ", session, self.provider).status, "empty_task")
        self.assertEqual(self.trace.events, ["start", "request", "cancelled"])

    def test_initial_search_obeys_hooks_before_network(self) -> None:
        with (
            open_session(load_profile(PROFILE), hooks=[Rule(Deny()), self.trace]) as session,
            patch("agent.web._tavily") as search,
        ):
            result = run_task("/search q", session, self.provider)
            self.assertEqual(result.status, "forbidden_tool")
            search.assert_not_called()
            self.provider.complete.assert_not_called()

    def test_each_batch_member_obeys_isolation_even_on_cache_hits(self) -> None:
        web = ToolCall("web_search", {"query": "test"})
        note = ToolCall("memory_search", {"query": "test"})
        skill = ToolCall("skill_load", {"name": "check-sources"})
        with open_session(load_profile(PROFILE), hooks=[Rule(Cached("data"))]) as session:
            for batch in ((note, web), (web, note), (web, skill)):
                self.provider.complete.side_effect = [ToolBatch(batch)]
                result = run_task("test", session, self.provider)
                self.assertEqual(result.status, "forbidden_tool")
                self.assertEqual(result.tool_calls, 0)
            self.provider.complete.side_effect = [Answer("fresh")]
            self.assertEqual(run_task("next", session, self.provider).answer, "fresh")
            self.assertIn(
                "web_search", {t.name for t in self.provider.complete.call_args.args[0].tools}
            )

    def test_cached_loop_stops(self) -> None:
        self.provider.complete.side_effect = [CALL] * 4
        result = run_task("q", self.session(Rule(Cached("done"))), self.provider)
        self.assertEqual((result.status, result.steps), ("no_progress", 2))

    def test_mixed_and_repeated_web_batch(self) -> None:
        first = ToolCall("web_search", {"query": "A"})
        second = ToolCall("web_search", {"query": "B"})
        extract = ToolCall("web_extract", {"source": "1"})
        with open_session(load_profile(PROFILE)) as session:
            self.provider.complete.side_effect = [
                first,
                ToolBatch((second, CALL)),
                Answer("Факт [1]"),
            ]
            with patch(
                "agent.web._tavily",
                return_value=[{"url": "https://example.org", "content": "hit"}],
            ):
                result = run_task("q", session, self.provider)
            self.assertEqual((result.status, result.tool_calls), ("ok", 3))
            names = {t.name for t in self.provider.complete.call_args.args[0].tools}
            self.assertNotIn("web_search", names)
            self.assertIn("web_extract", names)

            session.reset()
            self.provider.complete.side_effect = [
                first,
                ToolBatch((first, extract)),
                Answer("Факт [1]"),
            ]
            with patch(
                "agent.web._tavily",
                return_value=[{"url": "https://example.org", "content": "hit"}],
            ):
                result = run_task("q", session, self.provider)
            self.assertEqual((result.status, result.tool_calls), ("ok", 1))
            self.assertTrue(self.provider.complete.call_args.args[0].final_only)

    def test_rejected_shape_cannot_bypass_policy_and_retry_has_a_slot(self) -> None:
        profile = replace(
            self.profile, limits=replace(self.profile.limits, argument_retries=1, max_tool_calls=1)
        )
        for hook in (Rule(Deny()), Rule(AskUser())):
            self.provider.complete.side_effect = [ToolCall("calculate", {}), Answer("ignored")]
            with open_session(profile, hooks=[hook]) as session:
                result = run_task("q", session, self.provider)
                self.assertEqual((result.status, result.steps), ("forbidden_tool", 1))
        with open_session(profile) as session:
            self.provider.complete.side_effect = [
                ToolCall("calculate", {"expression": "bad"}),
                CALL,
                Answer("12"),
            ]
            result = run_task("q", session, self.provider)
            self.assertEqual((result.status, result.tool_calls), ("ok", 1))

    def test_wait_for_confirmation_does_not_use_execution_budget(self) -> None:
        now = 0

        def pause(call: ToolCall) -> bool:
            nonlocal now
            now += 90
            return True

        with patch("agent.core.time.monotonic", side_effect=lambda: now):
            result = run_task("q", self.session(Rule(AskUser())), self.provider, approve=pause)
        self.assertEqual((result.status, result.duration_ms), ("ok", 90000))

    def test_chat_waits_for_output_transform(self) -> None:
        class Transform(Hook):
            def after_model(self, ctx: TaskContext, reply: Decision, *, last: bool) -> Answer:
                return Answer("edited")

        out = io.StringIO()
        cloud_profile = Profile(
            instructions="test", tools=frozenset(), limits=Limits(), provider="nvidia"
        )
        with (
            open_session(cloud_profile, hooks=[Transform()]) as session,
            patch("agent.chat.api_key", return_value="placeholder"),
            patch("agent.chat.NVIDIAProvider") as model,
            patch("sys.stdin", io.StringIO("test\n/exit\n")),
            redirect_stdout(out),
        ):
            model.return_value.complete.return_value = Answer("original")
            self.assertEqual(chat_loop(session, {}), 0)
        self.assertIsNone(model.call_args.kwargs["emit"])
        self.assertIn("edited", out.getvalue())
        self.assertNotIn("original", out.getvalue())

    def test_soft_decline_is_local_to_one_task(self) -> None:
        session = self.session(Rule(AskUser()))
        result = run_task("q", session, self.provider, approve=lambda call: Deny("skip", False))
        self.assertEqual((result.status, result.tool_calls), ("ok", 0))
        next_request = self.provider.complete.call_args.args[0]
        self.assertFalse(next_request.tools)
        self.assertEqual(next_request.observations[0].result, "skip")
        self.provider.complete.side_effect = [CALL, CALL]
        result = run_task("q", session, self.provider, approve=lambda call: Deny("skip", False))
        self.assertEqual(result.status, "forbidden_tool")
        self.work.assert_not_called()
        self.provider.complete.side_effect = [CALL, Answer("ok")]
        self.assertEqual(
            run_task("next", session, self.provider, approve=lambda _: True).tool_calls, 1
        )

    def test_context_order_and_session_reset(self) -> None:
        snapshot = Mock()

        class Inspect(Hook):
            def before_model(self, ctx: TaskContext, request: Request) -> Request:
                snapshot.request(ctx, request)
                return request

            def after_model(self, ctx: TaskContext, reply: Decision, *, last: bool) -> Decision:
                snapshot.reply(ctx, reply)
                return reply

            def on_session_reset(self) -> None:
                snapshot.reset()

        hit = {"url": "https://example.org", "title": "test", "content": "hit"}
        with (
            open_session(load_profile(PROFILE), hooks=[Inspect()]) as session,
            patch("agent.web._tavily", return_value=[hit]),
        ):
            self.provider.complete.side_effect = [Answer("Факт [1]"), Answer("next")]
            run_task("/search sample", session, self.provider)
            ctx, request = snapshot.request.call_args.args
            self.assertIn("Сегодня", request.instructions)
            self.assertIn("Личные заметки", request.instructions)
            self.assertIn(hit["url"], snapshot.reply.call_args.args[1].text)
            self.assertEqual((ctx.step, ctx.tool_calls, len(ctx.observations)), (1, 1, 1))
            session.reset()
            snapshot.reset.assert_called_once()
            run_task("next", session, self.provider)
            self.assertIsNot(ctx, snapshot.request.call_args.args[0])

    def test_language_hook_matches_user_language_and_retries_once(self) -> None:
        self.assertEqual(detect_language("Как работает pathlib.Path.resolve и sales.csv?"), "ru")
        self.assertEqual(detect_language("What sci-fi comedy movies came out recently?"), "en")
        self.assertIsNone(detect_language("Переведи на английский: добрый день"))
        self.assertIsNone(detect_language("12 * 7"))

        profile = Profile(
            instructions="Base",
            tools=frozenset(),
            limits=Limits(max_steps=4, max_tool_calls=0),
            provider="nvidia",
        )
        with open_session(profile) as session:
            self.assertTrue(any(isinstance(h, LanguageHook) for h in session.hooks.entries))
            # Russian question + English drift -> 1 retry, then Russian answer accepted.
            llm = Mock()
            llm.complete.side_effect = [
                Answer("Here are some great sci-fi comedy movies you should watch today."),
                Answer("Вот отличные фантастические комедии последних лет."),
            ]
            res = run_task("Посоветуй фантастическую комедию", session, llm)
            self.assertEqual((res.status, res.steps), ("ok", 2))
            self.assertIn("фантастические комедии", res.answer or "")
            # First call must not bloat system instructions with dynamic per-turn language text.
            first_req = llm.complete.call_args_list[0].args[0]
            second_req = llm.complete.call_args_list[1].args[0]
            self.assertNotIn("Язык ответа", first_req.instructions)
            self.assertNotIn("Response language", first_req.instructions)
            self.assertTrue(second_req.final_only)
            self.assertIn("неверном языке", second_req.instructions)

            # English question + Russian drift -> 1 retry, then English answer accepted.
            session.reset()
            llm.complete.side_effect = [
                Answer("Вот отличный список фильмов, которые стоит посмотреть сегодня."),
                Answer("Here are three sci-fi comedies worth watching."),
            ]
            res_en = run_task("Recommend a funny sci-fi movie please", session, llm)
            self.assertEqual((res_en.status, res_en.steps), ("ok", 2))
            self.assertIn("sci-fi comedies", res_en.answer or "")

            # Short or code-heavy answer must not trigger false retries.
            session.reset()
            llm.complete.side_effect = [Answer("```python\nPath.resolve()\n```\nГотово.")]
            res_code = run_task("Как вызвать Path.resolve?", session, llm)
            self.assertEqual((res_code.status, res_code.steps), ("ok", 1))

            # Explicit translation request must not be blocked.
            session.reset()
            llm.complete.side_effect = [
                Answer("Good morning, how are you doing today, my dear friend?")
            ]
            res_tr = run_task("Переведи на английский: доброе утро, как дела", session, llm)
            self.assertEqual((res_tr.status, res_tr.steps), ("ok", 1))
