import unittest
from unittest.mock import Mock, patch

from agent.config import Limits, Profile, demo_profile
from agent.core import Result, run_task
from agent.demo import DemoProvider, demo_registry
from agent.harness import Session
from agent.providers import Answer, Decision, ModelResponse, Request, Turn
from agent.tools import Registry, Tool, ToolCall, ToolSpec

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

    def test_tool_result_is_returned_to_provider(self) -> None:
        model = Script(CALL, Answer("answer"))
        result = run_task("question", self.session, model)
        self.assertEqual((result.status, result.answer), ("ok", "answer"))
        self.assertEqual((result.steps, result.tool_calls), (2, 1))
        first, second = model.requests
        self.assertEqual(first.instructions, "test")
        self.assertEqual(first.tools, (self.tool.spec,))
        self.assertEqual(first.observations, ())
        self.assertEqual(second.observations[0].call, CALL)
        self.assertEqual(second.observations[0].result, "sample")

    def test_history_is_bounded_and_isolated(self) -> None:
        session = self.new_session(history_turns=1)
        model = Script(Answer("1"), Answer("2"), Answer("3"), Answer("4"))
        run_task("one", session, model)
        run_task("two", session, model)
        run_task("three", session, model)
        run_task("four", self.session, model)
        self.assertEqual(model.requests[2].history, (Turn("two", "2"),))
        self.assertEqual(model.requests[3].history, ())
        self.execute.assert_not_called()

    def test_failed_task_does_not_enter_history(self) -> None:
        model = Script(Answer(" "), Answer("ok"))
        self.assertEqual(run_task("private", self.session, model).status, "invalid_response")
        run_task("another", self.session, model)
        self.assertEqual(model.requests[1].history, ())

    def test_restricted_profile_hides_and_refuses_tool(self) -> None:
        session = Session(Profile("restricted", frozenset(), Limits()), self.registry)
        model = Script(CALL)
        self.assertEqual(run_task("x", session, model).status, "forbidden_tool")
        self.assertEqual(model.requests[0].tools, ())
        self.execute.assert_not_called()

    def test_unknown_tool_and_invalid_arguments(self) -> None:
        for call, expected in [
            (ToolCall("shell", {}), "unknown_tool"),
            (ToolCall("lookup", {}), "invalid_arguments"),
            (ToolCall("lookup", {"query": " "}), "invalid_arguments"),
            (ToolCall("lookup", {"query": "x", "extra": "bad"}), "invalid_arguments"),
        ]:
            with self.subTest(call=call):
                self.assertEqual(run_task("x", self.session, Script(call)).status, expected)
        self.execute.assert_not_called()

    def test_duplicate_registration_and_unknown_profile_tool(self) -> None:
        with self.assertRaises(ValueError):
            Registry(self.tool, self.tool)
        with self.assertRaises(ValueError):
            Session(Profile("p", frozenset({"missing"}), Limits()), self.registry)

    def test_no_tool_without_budget_for_action_and_final_answer(self) -> None:
        for session, expected in [
            (self.new_session(max_steps=1), "step_limit"),
            (self.new_session(max_tool_calls=0), "tool_limit"),
        ]:
            with self.subTest(expected=expected):
                result = run_task("x", session, Script(CALL))
                self.assertEqual((result.status, result.steps, result.tool_calls), (expected, 1, 0))
        self.execute.assert_not_called()

    def test_shared_budget_atomically_reserves_step_and_full_batch(self) -> None:
        from agent.budget import Budget
        from agent.providers import ToolBatch

        # Shared budget has only 1 step -> step 1 runs model, tool call blocked before execute.
        low_steps = Budget(steps=1, calls=4)
        res = run_task("x", self.session, Script(CALL), budget=low_steps)
        self.assertEqual((res.status, res.steps, res.tool_calls), ("budget_limit", 1, 0))
        self.assertEqual((low_steps.steps, low_steps.calls), (0, 4))
        self.execute.assert_not_called()

        # Shared budget has only 1 call slot, batch has 2 calls -> 0 executions, slot preserved.
        other = ToolCall("lookup", {"query": "other"})
        low_calls = Budget(steps=4, calls=1)
        res_batch = run_task("x", self.session, Script(ToolBatch((CALL, other))), budget=low_calls)
        self.assertEqual((res_batch.status, res_batch.tool_calls), ("budget_limit", 0))
        self.assertEqual((low_calls.steps, low_calls.calls), (3, 1))
        self.execute.assert_not_called()

    def test_mutating_tool_blocks_duplicate_call_before_second_execute(self) -> None:
        writer = Mock(return_value="created")
        tool = Tool(ToolSpec("write", "Create item", ("id",), mutating=True), writer)
        session = Session(Profile("test", frozenset({"write"}), Limits()), Registry(tool))
        call = ToolCall("write", {"id": "op-1"})
        padded = ToolCall("write", {"id": " op-1 "})
        res = run_task("x", session, Script(call, call, Answer("ok")))
        self.assertEqual((res.status, res.tool_calls), ("no_progress", 1))
        writer.assert_called_once()
        writer.reset_mock()
        res_pad = run_task("x", session, Script(call, padded, Answer("ok")))
        self.assertEqual((res_pad.status, res_pad.tool_calls), ("no_progress", 1))
        writer.assert_called_once()
        # With confirm_tools enabled, duplicate mutating call must NOT prompt user a second time.
        writer.reset_mock()
        approve = Mock(return_value=True)
        confirm_session = Session(
            Profile("test", frozenset({"write"}), Limits(), confirm_tools=frozenset({"write"})),
            Registry(tool),
        )
        res_dup = run_task("x", confirm_session, Script(call, call, Answer("ok")), approve=approve)
        self.assertEqual((res_dup.status, res_dup.tool_calls), ("no_progress", 1))
        approve.assert_called_once_with(call)
        writer.assert_called_once()

    def test_soft_decline_in_batch_and_non_mapping_arguments(self) -> None:
        from agent.hooks import AskUser, Deny, Hook, TaskContext, Verdict
        from agent.providers import ToolBatch

        class AlwaysAsk(Hook):
            def before_tool(self, ctx: TaskContext, call: ToolCall) -> Verdict:
                return AskUser()

        session = Session(
            Profile("test", frozenset({"lookup"}), Limits(max_steps=4, max_tool_calls=4)),
            self.registry,
            hooks=(AlwaysAsk(),),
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

        # Non-Mapping call.arguments must yield invalid_arguments, not hook_error or execution.
        for bad_args in (None, [("query", "example")]):
            bad_call = ToolCall("lookup", bad_args)  # type: ignore[arg-type]
            bad_res = run_task("x", self.session, Script(bad_call))
            self.assertEqual(bad_res.status, "invalid_arguments")
        self.execute.assert_not_called()

    def test_repeated_result_stops_loop_but_changed_result_can_continue(self) -> None:
        result = run_task("x", self.session, Script(CALL, CALL))
        self.assertEqual((result.status, result.tool_calls), ("no_progress", 2))
        self.execute.side_effect = ["old", "new"]
        result = run_task("x", self.session, Script(CALL, CALL, Answer("ok")))
        self.assertEqual((result.status, result.steps), ("ok", 3))

    def test_limit_on_tool_result_before_next_request(self) -> None:
        model = Script(CALL)
        result = run_task("x", self.new_session(max_result_chars=2), model)
        self.assertEqual(result.status, "result_too_large")
        self.assertEqual(len(model.requests), 1)

    def test_alternating_calls_stop_on_first_repeated_observation(self) -> None:
        other = ToolCall("lookup", {"query": "other"})
        model = Script(CALL, other, CALL, other)
        result = run_task("x", self.new_session(max_steps=5, max_tool_calls=4), model)
        self.assertEqual((result.status, result.steps, result.tool_calls), ("no_progress", 3, 3))

    def test_tool_overrun_prevents_further_requests(self) -> None:
        model = Script(CALL, Answer("late"))
        with patch("agent.core.time.monotonic", side_effect=[0, 0, 0, 1, 3, 3]):
            result = run_task("x", self.new_session(timeout_seconds=2), model)
        self.assertEqual((result.status, result.tool_calls), ("timeout", 1))
        self.assertEqual(len(model.requests), 1)

    def test_timeout_before_tool_call(self) -> None:
        with patch("agent.core.time.monotonic", side_effect=[0, 0, 3, 3]):
            result = run_task("x", self.new_session(timeout_seconds=2), Script(CALL))
        self.assertEqual((result.status, result.steps), ("timeout", 1))
        self.execute.assert_not_called()

    def test_remaining_time_is_shared_by_provider_and_tool(self) -> None:
        model = Script(CALL, Answer("ok"))
        with patch("agent.core.time.monotonic", side_effect=[0, 1, 2, 3, 4, 5, 6, 7]):
            result = run_task("x", self.new_session(timeout_seconds=10), model)
        self.assertEqual(result, Result("ok", "ok", 2, 1, 7000, finish_reason="stop"))
        self.assertEqual(model.timeouts, [9, 5])
        self.execute.assert_called_once_with(CALL.arguments, 7)

    def test_provider_error_and_cancellation(self) -> None:
        model = Mock()
        for failure, expected in [
            (RuntimeError("private"), "provider_error"),
            (TimeoutError(), "timeout"),
            (KeyboardInterrupt(), "cancelled"),
        ]:
            model.complete.side_effect = failure
            self.assertEqual(run_task("x", self.session, model).status, expected)
        self.execute.assert_not_called()

    def test_tool_failure_does_not_leak_exception(self) -> None:
        self.execute.side_effect = RuntimeError("private")
        result = run_task("x", self.session, Script(CALL))
        self.assertEqual((result.status, result.tool_calls), ("tool_error", 1))
        self.assertNotIn("private", repr(result))

    def test_input_validation(self) -> None:
        self.assertEqual(run_task(" ", self.session, Script()).status, "empty_task")
        for limits in [{"max_steps": 0}, {"timeout_seconds": -1}, {"max_tool_calls": -1}]:
            with self.assertRaises(ValueError):
                Limits(**limits)

    def test_real_demo_registry_without_network(self) -> None:
        session = Session(demo_profile(), demo_registry())
        for question, expected in [("12 × 7", "84"), ("-5+2", "-3"), ("3/4", "0.75")]:
            self.assertEqual(run_task(question, session, DemoProvider()).answer, expected)
        from agent.demo import calculate
        from agent.tools import InvalidArguments

        self.assertEqual(calculate({"expression": " 12 + 7 "}, 1), "19")
        self.assertEqual(calculate({"expression": "0 / -5"}, 1), "0")
        self.assertEqual(calculate({"expression": "-0 * 5"}, 1), "0")
        with self.assertRaises(InvalidArguments):
            calculate({"expression": "12\n+\n7"}, 1)
        self.assertEqual(run_task("1/0", session, DemoProvider()).status, "invalid_arguments")
        answer = run_task("вакансии Python", session, DemoProvider()).answer or ""
        self.assertEqual(answer.count("Тестовая компания"), 2)
        self.assertNotIn("Go-разработчик", answer)
        result = run_task("вакансии Rust", session, DemoProvider())
        self.assertIn("Совпадений нет", result.answer or "")
