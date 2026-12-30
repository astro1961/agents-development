import unittest
from unittest.mock import Mock, patch

from agent.budget import Budget
from agent.config import Limits, Profile, demo_profile
from agent.core import Result, run_task
from agent.demo import DemoProvider, calculate, demo_registry
from agent.guard import Deny, TaskEvents
from agent.harness import Session
from agent.providers import Answer, Decision, ModelResponse, Request, ToolBatch
from agent.tools import ActionError, InvalidArguments, Registry, Tool, ToolCall, ToolSpec

CALL = ToolCall("lookup", {"query": "example"})


class Script:
    def __init__(self, *replies: Decision) -> None:
        self.replies = iter(replies)
        self.requests: list[Request] = []
        self.timeouts: list[float] = []

    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        self.requests.append(request)
        self.timeouts.append(timeout)
        return ModelResponse(next(self.replies))


class EngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.execute = Mock(return_value="sample")
        self.tool = Tool(ToolSpec("lookup", "Test", ("query",)), self.execute)
        self.registry = Registry(self.tool)
        self.session = self.new_session()

    def new_session(self, **limits: int) -> Session:
        return Session(Profile("test", frozenset({"lookup"}), Limits(**limits)), self.registry)

    def test_reserve_failure_closes_every_call_without_publishing_plan(self) -> None:
        batch = ToolBatch((CALL, ToolCall("lookup", {"query": "b"})))
        seen: list[object] = []
        result = run_task(
            "x",
            self.session,
            Script(batch),
            budget=Budget(3, 1),
            events=TaskEvents(on_plan=seen.append, on_plan_done=seen.append),
        )
        self.assertEqual((result.status, result.tool_calls), ("budget_limit", 0))
        self.assertEqual(seen, [])
        history = self.session.transcript.messages
        self.assertEqual(
            [m.tool_call_id for m in history[2:]], [c.call_id for c in history[1].tool_calls]
        )
        self.assertTrue(all(m.error for m in history[2:]))

    def test_cancel_second_batch_preserves_ids_and_only_closes_pending(self) -> None:
        first = ToolBatch(
            (ToolCall("lookup", {"query": "a"}, "same"), ToolCall("lookup", {"query": "b"}))
        )
        second = ToolBatch(
            (
                ToolCall("lookup", {"query": "c"}, "same"),
                ToolCall("lookup", {"query": "d"}, "call_2"),
                ToolCall("lookup", {"query": "e"}),
            )
        )
        self.execute.side_effect = ["a", "b", "c", KeyboardInterrupt()]
        seen: list[object] = []
        session = self.new_session(max_tool_calls=6, max_steps=5)
        budget = Budget(5, 6)
        result = run_task(
            "x",
            session,
            Script(first, second),
            budget=budget,
            events=TaskEvents(on_plan_done=seen.append),
        )
        self.assertEqual((result.status, result.tool_calls, budget.calls), ("cancelled", 4, 2))
        self.assertEqual(seen, [("done", "done"), ("done", "unconfirmed", "skipped")])
        ids = [c.call_id for m in session.transcript.messages for c in m.tool_calls]
        replies = [m for m in session.transcript.messages if m.role == "tool"]
        self.assertEqual(len(set(ids)), 5)
        self.assertEqual(ids, [m.tool_call_id for m in replies])
        self.assertEqual([m.content for m in replies], ["a", "b", "c", "Прервано.", "Прервано."])
        self.assertEqual([m.error for m in replies], [False] * 3 + [True] * 2)

    def test_plan_reports_executed_steps_without_arguments_or_extra_model_calls(self) -> None:
        events_seen: list[object] = []
        events = TaskEvents(on_plan=events_seen.append, on_plan_done=events_seen.append)
        other = ToolCall("lookup", {"query": "private"})
        self.execute.side_effect = ["sample", ActionError("failed")]
        model = Script(ToolBatch((CALL, CALL, other)), Answer("готово"))
        result = run_task("x", self.new_session(max_tool_calls=3), model, events=events)
        self.assertEqual((result.steps, result.tool_calls), (2, 2))
        self.assertEqual(
            events_seen, [("lookup", "lookup", "lookup"), ("done", "skipped", "failed")]
        )
        self.execute.side_effect = None
        events_seen.clear()
        run_task("x", self.session, Script(CALL, Answer("ok")), events=events)
        self.assertEqual(events_seen, [])

    def test_plan_closes_interrupted_and_denied_steps(self) -> None:
        calls = tuple(ToolCall("lookup", {"query": str(i)}) for i in range(3))
        order: list[object] = []
        events = TaskEvents(on_plan=order.append, on_plan_done=order.append)
        session = Session(
            Profile(
                "test",
                frozenset({"lookup"}),
                Limits(max_tool_calls=3),
                confirm_tools=frozenset({"lookup"}),
            ),
            self.registry,
        )

        def approve(_: ToolCall) -> bool:
            order.append("approve")
            return True

        self.execute.side_effect = ["first", KeyboardInterrupt()]
        res = run_task("x", session, Script(ToolBatch(calls)), approve=approve, events=events)
        self.assertEqual(res.status, "cancelled")
        self.assertEqual(
            order, [("lookup",) * 3, "approve", "approve", ("done", "unconfirmed", "skipped")]
        )
        self.assertEqual(self.execute.call_count, 2)
        order.clear()
        res = run_task(
            "x",
            session,
            Script(ToolBatch(calls), Answer("ok")),
            approve=lambda _: False,
            events=events,
        )
        self.assertEqual(res.tool_calls, 0)
        self.assertEqual(order, [("lookup",) * 3, ("skipped",) * 3])
        order.clear()
        res = run_task(
            "x",
            session,
            Script(ToolBatch(calls)),
            approve=Mock(side_effect=KeyboardInterrupt()),
            events=events,
        )
        self.assertEqual((res.status, res.tool_calls), ("cancelled", 0))
        self.assertEqual(order, [("lookup",) * 3, ("skipped",) * 3])

    def test_invalid_write_batch_never_reports_success_or_untrusted_names(self) -> None:
        writer = Tool(ToolSpec("write", "Save", ("text",), mutating=True), self.execute)
        session = Session(Profile("test", frozenset({"write"}), Limits()), Registry(writer))
        calls = (ToolCall("write", {"text": "private"}), ToolCall("fake\n✓ injected", {}))
        seen: list[object] = []
        result = run_task(
            "save",
            session,
            Script(ToolBatch(calls), Answer("ok")),
            events=TaskEvents(on_plan=seen.append, on_plan_done=seen.append),
        )
        self.assertEqual(seen, [("write", "?"), ("skipped", "skipped")])
        self.assertEqual(result.tool_calls, 0)
        self.execute.assert_not_called()

    def test_tool_result_is_returned_to_provider_and_persists_in_transcript(self) -> None:
        model = Script(CALL, Answer("answer"), Answer("follow-up"))
        result = run_task("question", self.session, model)
        self.assertEqual((result.status, result.answer), ("ok", "answer"))
        self.assertEqual((result.steps, result.tool_calls), (2, 1))
        first, second = model.requests
        self.assertEqual(first.instructions, "test")
        self.assertEqual(first.tools, (self.tool.spec,))
        self.assertEqual([m.role for m in first.messages], ["user"])
        self.assertEqual([m.role for m in second.messages], ["user", "assistant", "tool"])
        self.assertEqual(second.messages[-1].content, "sample")
        # Next turn naturally sees prior tool call + result + answer in messages[]!
        res2 = run_task("what did you read?", self.session, model)
        self.assertEqual(res2.status, "ok")
        third = model.requests[2]
        self.assertEqual(
            [m.role for m in third.messages],
            ["user", "assistant", "tool", "assistant", "user"],
        )
        self.assertEqual(third.messages[2].content, "sample")

    def test_history_is_bounded_and_isolated(self) -> None:
        session = self.new_session(history_turns=1)
        model = Script(Answer("1"), Answer("2"), Answer("3"), Answer("4"))
        run_task("one", session, model)
        run_task("two", session, model)
        run_task("three", session, model)
        run_task("four", self.session, model)
        self.assertEqual(session.history_size, 1)
        self.assertEqual(model.requests[3].messages[-1].content, "four")
        self.assertEqual(len(model.requests[3].messages), 1)
        self.execute.assert_not_called()

    def test_interrupted_turn_stays_in_transcript_for_next_turn_and_closes_dangling_calls(
        self,
    ) -> None:
        self.execute.side_effect = KeyboardInterrupt()
        res = run_task("first try", self.session, Script(CALL))
        self.assertEqual(res.status, "cancelled")
        # Dangling assistant tool_call was closed with a synthetic tool error message!
        self.assertEqual(
            [m.role for m in self.session.transcript.messages], ["user", "assistant", "tool"]
        )
        self.assertTrue(self.session.transcript.messages[-1].error)
        # Follow-up sees what happened on the cancelled turn automatically!
        follow = Script(Answer("Прошлый шаг был прерван."))
        res2 = run_task("что случилось?", self.session, follow)
        self.assertEqual(res2.status, "ok")
        self.assertEqual(follow.requests[0].messages[0].content, "first try")

    def test_restricted_profile_hides_and_returns_error_on_disallowed_tool(self) -> None:
        session = Session(Profile("restricted", frozenset(), Limits()), self.registry)
        model = Script(CALL, Answer("недоступно"))
        res = run_task("x", session, model)
        self.assertEqual((res.status, res.tool_calls), ("ok", 0))
        self.assertEqual(model.requests[0].tools, ())
        self.assertIn("не зарегистрирован", model.requests[1].messages[-1].content)
        self.execute.assert_not_called()

    def test_unknown_tool_and_invalid_arguments_return_recoverable_tool_errors(self) -> None:
        for call in (
            ToolCall("shell", {}),
            ToolCall("lookup", {}),
            ToolCall("lookup", {"query": " "}),
            ToolCall("lookup", {"query": "x", "extra": "bad"}),
        ):
            with self.subTest(call=call):
                sess = self.new_session()
                model = Script(call, Answer("исправлено"))
                res = run_task("x", sess, model)
                self.assertEqual((res.status, res.tool_calls), ("ok", 0))
                self.assertTrue(model.requests[1].messages[-1].error)
        self.execute.assert_not_called()

    def test_duplicate_registration_and_unknown_profile_tool(self) -> None:
        with self.assertRaises(ValueError):
            Registry(self.tool, self.tool)
        with self.assertRaises(ValueError):
            Session(Profile("p", frozenset({"missing"}), Limits()), self.registry)

    def test_step_limit_and_tool_limit_wrap_up(self) -> None:
        res_step = run_task("x", self.new_session(max_steps=1), Script(CALL))
        self.assertEqual(
            (res_step.status, res_step.steps, res_step.tool_calls), ("step_limit", 1, 0)
        )
        self.execute.assert_not_called()
        res_tool = run_task(
            "x", self.new_session(max_tool_calls=0), Script(CALL, Answer("без инструментов"))
        )
        self.assertEqual((res_tool.status, res_tool.tool_calls), ("ok", 0))
        self.execute.assert_not_called()

    def test_shared_budget_stops_on_exhausted_steps_or_calls(self) -> None:
        low_steps = Budget(steps=1, calls=4)
        res = run_task("x", self.session, Script(CALL), budget=low_steps)
        self.assertEqual((res.status, res.steps), ("budget_limit", 1))

        other = ToolCall("lookup", {"query": "other"})
        low_calls = Budget(steps=4, calls=1)
        res_batch = run_task("x", self.session, Script(ToolBatch((CALL, other))), budget=low_calls)
        self.assertEqual((res_batch.status, res_batch.tool_calls), ("budget_limit", 0))
        self.execute.assert_not_called()
        self.assertEqual((low_calls.steps, low_calls.calls), (3, 1))

    def test_mutating_tool_blocks_duplicate_call_before_second_execute(self) -> None:
        writer = Mock(return_value="created")
        tool = Tool(ToolSpec("write", "Create item", ("id",), mutating=True), writer)
        session = Session(Profile("test", frozenset({"write"}), Limits()), Registry(tool))
        call = ToolCall("write", {"id": "op-1"})
        padded = ToolCall("write", {"id": " op-1 "})
        res = run_task("x", session, Script(call, call, Answer("ok")))
        self.assertEqual((res.status, res.tool_calls), ("ok", 1))
        writer.assert_called_once()
        writer.reset_mock()
        res_pad = run_task("x", session, Script(call, padded, Answer("ok")))
        self.assertEqual((res_pad.status, res_pad.tool_calls), ("ok", 1))
        writer.assert_called_once()
        # With confirm_tools enabled, duplicate mutating call does NOT prompt user twice.
        writer.reset_mock()
        approve = Mock(return_value=True)
        confirm_session = Session(
            Profile("test", frozenset({"write"}), Limits(), confirm_tools=frozenset({"write"})),
            Registry(tool),
        )
        res_dup = run_task("x", confirm_session, Script(call, call, Answer("ok")), approve=approve)
        self.assertEqual((res_dup.status, res_dup.tool_calls), ("ok", 1))
        approve.assert_called_once()
        writer.assert_called_once()

    def test_soft_decline_in_batch_and_non_mapping_arguments(self) -> None:
        session = Session(
            Profile(
                "test",
                frozenset({"lookup"}),
                Limits(max_steps=4, max_tool_calls=4),
                confirm_tools=frozenset({"lookup"}),
            ),
            self.registry,
        )
        batch = ToolBatch((CALL, ToolCall("lookup", {"query": "other"})))
        prompts = 0

        def decline(_: ToolCall) -> Deny:
            nonlocal prompts
            prompts += 1
            return Deny("Отклонено.", terminal=False)

        res = run_task("x", session, Script(batch, Answer("без инструмента")), approve=decline)
        self.assertEqual((res.status, res.answer, prompts), ("ok", "без инструмента", 1))
        self.execute.assert_not_called()

        for bad_args in (None, [("query", "example")]):
            bad_call = ToolCall("lookup", bad_args)  # type: ignore[arg-type]
            m = Script(bad_call, Answer("ok"))
            bad_res = run_task("x", self.new_session(), m)
            self.assertEqual((bad_res.status, bad_res.tool_calls), ("ok", 0))
            self.assertTrue(m.requests[1].messages[-1].error)
        self.execute.assert_not_called()

    def test_long_tool_result_is_truncated_instead_of_crashing(self) -> None:
        self.execute.return_value = "x" * 200
        model = Script(CALL, Answer("ok"))
        result = run_task("x", self.new_session(max_result_chars=60), model)
        self.assertEqual(result.status, "ok")
        self.assertIn("обрезано по лимиту", model.requests[1].messages[-1].content)

    def test_timeout_handling_and_shared_deadline(self) -> None:
        model = Script(CALL, Answer("late"))
        with patch("agent.core.time.monotonic", side_effect=[0, 0, 0, 0, 1, 3, 3]):
            result = run_task("x", self.new_session(timeout_seconds=2), model)
        self.assertEqual((result.status, result.tool_calls), ("timeout", 1))
        self.assertEqual(len(model.requests), 1)

        with patch("agent.core.time.monotonic", side_effect=[0, 0, 3, 3]):
            result = run_task("x", self.new_session(timeout_seconds=2), Script(CALL))
        self.assertEqual((result.status, result.steps), ("timeout", 1))

    def test_late_answer_is_not_accepted(self) -> None:
        with patch("agent.core.time.monotonic", side_effect=[0, 0, 3, 3]):
            result = run_task("x", self.new_session(timeout_seconds=2), Script(Answer("late")))
        self.assertEqual((result.status, result.answer), ("timeout", None))

    def test_failed_mutation_exception_reported_and_reservation_refunded_on_cancel(self) -> None:
        writer = Mock(side_effect=RuntimeError("private"))
        tool = Tool(ToolSpec("write", "write", ("id",), mutating=True), writer)
        session = Session(Profile("test", frozenset({"write"}), Limits()), Registry(tool))
        call = ToolCall("write", {"id": "a"})
        res = run_task("x", session, Script(call, Answer("ok")))
        self.assertIn("Невыполненные изменения", res.answer or "")
        self.assertNotIn("private", res.answer or "")
        writer.side_effect = KeyboardInterrupt
        budget = Budget(4, 2)
        res = run_task("x", session, Script(ToolBatch((call, call))), budget=budget)
        self.assertEqual((res.status, budget.steps, budget.calls), ("cancelled", 3, 1))

    def test_provider_error_and_cancellation(self) -> None:
        model = Mock()
        for failure, expected in [
            (RuntimeError("private"), "provider_error"),
            (TimeoutError(), "timeout"),
            (KeyboardInterrupt(), "cancelled"),
        ]:
            model.complete.side_effect = failure
            self.assertEqual(run_task("x", self.new_session(), model).status, expected)
        self.execute.assert_not_called()

    def test_tool_exception_is_contained_without_leaking_message(self) -> None:
        self.execute.side_effect = RuntimeError("private_secret_detail")
        model = Script(CALL, Answer("сбой инструмента"))
        result = run_task("x", self.session, model)
        self.assertEqual((result.status, result.tool_calls), ("ok", 1))
        self.assertNotIn("private_secret_detail", model.requests[1].messages[-1].content)

    def test_input_validation(self) -> None:
        self.assertEqual(run_task(" ", self.session, Script()).status, "empty_task")
        for limits in [{"max_steps": 0}, {"timeout_seconds": -1}, {"max_tool_calls": -1}]:
            with self.assertRaises(ValueError):
                Limits(**limits)

    def test_real_demo_registry_without_network(self) -> None:
        session = Session(demo_profile(), demo_registry())
        for question, expected in [("12 × 7", "84"), ("-5+2", "-3"), ("3/4", "0.75")]:
            self.assertEqual(run_task(question, session, DemoProvider()).answer, expected)
        self.assertEqual(calculate({"expression": " 12 + 7 "}, 1), "19")
        self.assertEqual(calculate({"expression": "0 / -5"}, 1), "0")
        self.assertEqual(calculate({"expression": "-0 * 5"}, 1), "0")
        with self.assertRaises(InvalidArguments):
            calculate({"expression": "12\n+\n7"}, 1)
        div0 = run_task("1/0", session, DemoProvider())
        self.assertIn("Ошибка аргументов", div0.answer or "")
        answer = run_task("вакансии Python", session, DemoProvider()).answer or ""
        self.assertEqual(answer.count("Тестовая компания"), 2)
        self.assertNotIn("Go-разработчик", answer)
        result = run_task("вакансии Rust", session, DemoProvider())
        self.assertIn("Совпадений нет", result.answer or "")
        self.assertEqual(
            result, Result("ok", result.answer, 2, 1, result.duration_ms, finish_reason="stop")
        )

    def test_duration_ms_excludes_user_approval_wait(self) -> None:
        now = 100.0

        def fake_monotonic() -> float:
            return now

        def slow_approve(_call: ToolCall) -> bool:
            nonlocal now
            now += 120.0
            return True

        tool = Tool(ToolSpec("write", "write", ("id",), mutating=True), lambda _a, _t: "ok")
        profile = Profile(
            "test",
            frozenset({"write"}),
            Limits(timeout_seconds=10),
            confirm_tools=frozenset({"write"}),
        )
        session = Session(profile, Registry(tool))
        with patch("agent.core.time.monotonic", side_effect=fake_monotonic):
            res = run_task(
                "запиши",
                session,
                Script(ToolCall("write", {"id": "1"}), Answer("Готово.")),
                approve=slow_approve,
            )
        self.assertEqual(res.status, "ok")
        self.assertLess(res.duration_ms, 5000)

    def test_approval_cannot_extend_external_deadline(self) -> None:
        now = 100.0

        def approve(_: ToolCall) -> bool:
            nonlocal now
            now += 6
            return True

        write = Mock(return_value="ok")
        tool = Tool(ToolSpec("write", "write", ("id",), mutating=True), write)
        profile = Profile(
            "test",
            frozenset({"write"}),
            Limits(timeout_seconds=10),
            confirm_tools=frozenset({"write"}),
        )
        budget = Budget(3, 2, deadline=105)
        with patch("agent.core.time.monotonic", side_effect=lambda: now):
            result = run_task(
                "запиши",
                Session(profile, Registry(tool)),
                Script(ToolCall("write", {"id": "1"}), Answer("готово")),
                approve=approve,
                budget=budget,
            )
        self.assertEqual(result.status, "timeout")
        write.assert_not_called()
        self.assertEqual(result.tool_calls, 0)

    def test_script_drift_retries_once_and_allows_legitimate_scripts(self) -> None:
        # 1. Spontaneous CJK/Hangul/Arabic leak in Russian answer triggers a single retry.
        model = Script(
            Answer("Если понадобится 帮助 или 유출, напиши."), Answer("Напиши, если нужно.")
        )
        res = run_task("Как дела?", self.new_session(), model)
        self.assertEqual((res.status, res.steps, res.answer), ("ok", 2, "Напиши, если нужно."))
        self.assertTrue(model.requests[1].final_only)
        self.assertIn("посторонних алфавитов", model.requests[1].instructions)

        # 2. If retry still leaks, fail-open gracefully instead of dropping the answer.
        stubborn = Script(Answer("Слово 帮助"), Answer("Всё равно 帮助"))
        res2 = run_task("Привет", self.new_session(), stubborn)
        self.assertEqual((res2.status, res2.steps, res2.answer), ("ok", 2, "Всё равно 帮助"))

        # 3. Explicit language request or matching script in question/tool output does NOT retry.
        explicit = Script(Answer("Привет по-китайски: 你好"))
        res3 = run_task("Как сказать привет по-китайски?", self.new_session(), explicit)
        self.assertEqual((res3.status, res3.steps), ("ok", 1))

        self.execute.return_value = "Город: 東京"
        from_tool = Script(CALL, Answer("В файле указан город 東京."))
        res4 = run_task("Прочитай город", self.new_session(), from_tool)
        self.assertEqual((res4.status, res4.steps), ("ok", 2))

        # 4. Full drift from Russian question into English-only prose triggers a single retry.
        english_prose = (
            "Below is a compact overview of historical per-capita alcohol consumption trends "
            "across the United States and the Soviet Union over the past century based on "
            "open-access statistical reports and archival references."
        )
        en_drift = Script(Answer(english_prose), Answer("Вот сводка статистики на русском языке."))
        res5 = run_task(
            "Найди статистику потребления алкоголя за 100 лет", self.new_session(), en_drift
        )
        self.assertEqual(
            (res5.status, res5.steps, res5.answer),
            ("ok", 2, "Вот сводка статистики на русском языке."),
        )

        # 5. Explicit English request, JSON answers, and code-heavy answers do NOT trigger retry.
        explicit_en = Script(Answer(english_prose))
        res6 = run_task("Переведи этот абзац на английский язык", self.new_session(), explicit_en)
        self.assertEqual((res6.status, res6.steps), ("ok", 1))

        json_ans = Script(Answer('{"status": "completed", "summary": "' + "alpha " * 30 + '"}'))
        res7 = run_task("Верни результат в формате JSON", self.new_session(), json_ans)
        self.assertEqual((res7.status, res7.steps), ("ok", 1))

        code_ans = Script(Answer("Готово:\n\n```python\n" + "print('hello world')\n" * 15 + "```"))
        res8 = run_task("Напиши пример кода на Python", self.new_session(), code_ans)
        self.assertEqual((res8.status, res8.steps), ("ok", 1))
