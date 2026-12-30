import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.budget import Budget
from agent.config import Limits, demo_profile, load_profile
from agent.conversation import Transcript
from agent.core import run_task
from agent.files import Workspace
from agent.llm import payload, payload_size
from agent.providers import Answer, Message, ModelResponse, ProviderFailure, Request
from agent.runtime import open_session
from agent.tools import ToolCall, ToolSpec


class ContextTests(unittest.TestCase):
    def test_payload_size_matches_utf8_for_provider_options_and_tool_batches(self) -> None:
        calls = (
            ToolCall("op", {"arg": 'значение "\n'}, "c1", "opaque"),
            ToolCall("other", {"x": 42}, "c2"),
        )
        tools = (ToolSpec("op", 'описание "а"\n', ("arg",)), ToolSpec("other", "🔍", ("x",)))
        history = (
            Message("user", "тест"),
            Message("assistant", tool_calls=calls),
            Message("tool", "результат", tool_call_id="c1", tool_name="op"),
            Message("tool", "42", tool_call_id="c2", tool_name="other"),
        )
        for model in ("gemini", "cloudflare", "nvidia"):
            config = replace(load_profile(model=model).model, thinking=True, temperature=0.5)
            for subset in (tools, tools[:1], ()):
                req = Request("инструкция", history, subset, final_only=not subset, model=config)
                expected = len(json.dumps(payload(req), ensure_ascii=False).encode("utf-8"))
                self.assertEqual(payload_size(req), expected)
        with patch.object(ToolSpec, "schema", side_effect=AssertionError):
            self.assertGreater(payload_size(replace(req, tools=tools)), expected)

    def test_budget_skips_unlimited_requests_and_bounds_serialization_passes(self) -> None:
        req = Request("роль", tuple(Message("user", str(i)) for i in range(32)))
        cap = payload_size(replace(req, messages=req.messages[-1:])) + 1
        with patch("agent.budget.payload_size", wraps=payload_size) as size:
            self.assertEqual(Budget(1, 0).model(req), (req, 0))
            size.assert_not_called()
            fitted, _ = Budget(1, 0, tokens=cap).model(req)
            self.assertEqual(fitted.messages, req.messages[-1:])
            self.assertLessEqual(size.call_count, 6)
            size.reset_mock()
            fitted, _ = Budget(1, 0, tokens=payload_size(req)).model(req)
            self.assertEqual(fitted.messages, req.messages[1:])
            self.assertEqual(size.call_count, 2)

    def test_budget_keeps_longest_complete_suffix_and_reserves_one_token(self) -> None:
        history = tuple(
            m
            for i in range(20)
            for m in (
                Message("user", f"вопрос {i}"),
                Message("assistant", tool_calls=(ToolCall("op", {"x": i}, f"c{i}"),)),
                Message(
                    "tool",
                    "результат" * (500 if i == 7 else i + 1),
                    tool_call_id=f"c{i}",
                    tool_name="op",
                ),
            )
        )
        req = Request("роль", history, (ToolSpec("op", "счёт", ("x",)),))

        for start in range(0, len(history), 3):
            target = replace(req, messages=history[start:])
            size = len(json.dumps(payload(target), ensure_ascii=False).encode())
            budget = Budget(1, 0, tokens=100_000)
            fitted, reserved = budget.model(req, limit=size + 11, task_charged=10)
            self.assertEqual(fitted.messages, target.messages)
            self.assertEqual((reserved, fitted.model.max_tokens), (size + 1, 1))
            self.assertEqual((budget.steps, budget.charged), (0, reserved))

        # With no room for output on the latest turn the reservation is atomic.
        budget = Budget(1, 0, tokens=size)
        with self.assertRaises(ProviderFailure) as err:
            budget.model(req)
        self.assertEqual(err.exception.status, "budget_limit")
        self.assertEqual((budget.steps, budget.charged), (1, 0))

    def test_context_cost_reuses_only_immutable_tool_schema(self) -> None:
        first = ToolSpec("test", "описание", ("arg",))
        other = ToolSpec("test", "новое описание", ("arg", "extra"))
        req = Request("i", (Message("user", "q"),), (first,))
        original = ToolSpec.schema
        with patch.object(ToolSpec, "schema", autospec=True, side_effect=original) as schema:
            _, base = req.fit_context(5000)
            _, expanded = replace(req, messages=(Message("user", "question"),)).fit_context(5000)
            self.assertEqual(expanded - base, 7)
            self.assertEqual(schema.call_count, 1)
            _, different = replace(req, tools=(other,)).fit_context(5000)
            self.assertGreater(different, base)
            self.assertEqual(schema.call_count, 2)
            _, empty = replace(req, tools=()).fit_context(5000)
            self.assertEqual(empty, 2)

    def test_fold_only_successful_file_results_before_the_next_model_step(self) -> None:
        value = "повторяемая строка " * 6
        text = f"data\n<file_data>\n1: {value}\n2: {value}\n3: конец\n</file_data>"
        msg = Message("tool", text, tool_name="file_read", tool_call_id="t1")
        history = Transcript(Limits(history_chars=48000))
        history.append(msg)
        folded = history.messages[0]
        self.assertIn(f"1–2 (одинаковые): {value}\n3: конец", folded.content)
        self.assertEqual(folded.tool_call_id, "t1")
        self.assertEqual(msg.content, text)
        for untouched in (
            folded,
            replace(msg, role="user"),
            replace(msg, error=True),
            replace(msg, tool_name="web_extract"),
            replace(msg, content=text.replace("</file_data>", "")),
        ):
            history.append(untouched)
            self.assertIs(history.messages[-1], untouched)

    def test_second_pass_preserves_file_boundary_and_relevant_row(self) -> None:
        with TemporaryDirectory() as tmp:
            rows = [f"sample text {i}" for i in range(1, 101)]
            rows[26] = "срок поставки 12 июня"
            (Path(tmp) / "a.md").write_text("\n".join(rows), encoding="utf-8")
            text = Workspace(Path(tmp)).file_read({"path": "a.md"}, 1)
        calls = tuple(ToolCall("file_read", {"path": f"{i}.md"}, i) for i in ("a", "b"))
        req = Request(
            "sys",
            (
                Message("user", "срок поставки"),
                Message("assistant", tool_calls=calls),
                Message("tool", text, tool_call_id="a", tool_name="file_read"),
                Message("tool", "ready", tool_call_id="b", tool_name="file_read"),
            ),
        )
        roomy, _ = req.fit_context(500)
        for source in (req, roomy):
            fitted, size = source.fit_context(360)
            self.assertLessEqual(size, 360)
            self.assertEqual(size, fitted.fit_context(360)[1])
            excerpt = fitted.messages[2].content
            self.assertEqual(excerpt.count("<file_data>"), 1)
            self.assertEqual(excerpt.count("</file_data>"), 1)
            warning, rest = excerpt.split("<file_data>")
            self.assertIn("недоверенные", warning.casefold())
            body = rest.split("</file_data>")[0]
            self.assertIn("27: срок поставки 12 июня", body)
            self.assertIn("100: sample text 100", body)
            self.assertEqual(excerpt.count("повтори file_read"), 1)
            self.assertEqual(fitted.messages[-1], req.messages[-1])

    def test_file_repeats_are_folded_before_discarding_a_turn(self) -> None:
        value = "    reused " * 6
        lines = [f"{i}: {value}" for i in range(12, 27)]
        lines += ["27: keep me", f"28: {value}", f"30: {value}", f"31: {value} "]
        text = "data\n<file_data>\nФайл: a.md\n" + "\n".join(lines) + "\n</file_data>\nend"
        call = ToolCall("file_read", {"path": "a.md"}, "call")
        original = (
            Message("user", "прочти"),
            Message("assistant", tool_calls=(call,)),
            Message("tool", text, tool_call_id="call", tool_name=call.name),
            Message("assistant", "готово"),
            Message("user", "повтори"),
        )
        request = Request("sys", original)
        self.assertIs(request.fit_context(5000)[0], request)
        fitted, size = request.fit_context(660)
        self.assertEqual(len(fitted.messages), len(original))
        self.assertEqual(size, fitted.fit_context(660)[1])
        self.assertEqual(original[2].content, text)
        reduced = fitted.messages[2]
        self.assertIn(f"12–26 (одинаковые): {value}\n", reduced.content)
        self.assertIn("\n".join(lines[-4:]), reduced.content)
        self.assertTrue(reduced.content.endswith("</file_data>\nend"))
        self.assertEqual(reduced.tool_call_id, "call")
        history = Transcript(Limits(history_chars=660))
        for msg in original:
            history.append(msg)
        history.trim_to_limits()
        self.assertEqual(history.to_messages(), fitted.messages)
        self.assertEqual(history.compacted, 0)

    def test_distinct_file_lines_keep_a_relevant_excerpt_and_boundaries(self) -> None:
        rows = [f"{i}: sample value {i}" for i in range(1, 101)]
        rows[26] = "27: срок поставки 12 июня"
        text = "data\n<file_data>\nФайл: a.md\n" + "\n".join(rows) + "\n</file_data>\nend"
        req = Request(
            "sys",
            (
                Message("user", "Узнай срок поставки"),
                Message("assistant", tool_calls=(ToolCall("file_read", {"path": "a.md"}, "c"),)),
                Message("tool", text, tool_call_id="c", tool_name="file_read"),
                Message("assistant", "готово"),
            ),
        )
        history = Transcript(Limits(history_chars=600))
        for msg in req.messages:
            history.append(msg)
        history.trim_to_limits()
        self.assertLessEqual(history.size(), 600)
        for result in (history.to_messages(), req.fit_context(600)[0].messages):
            excerpt = result[2].content
            for part in (
                "<file_data>",
                rows[0],
                rows[26],
                rows[-1],
                "</file_data>",
                "повтори file_read",
            ):
                self.assertIn(part, excerpt)
            self.assertNotIn(rows[76], excerpt)

    def test_request_and_history_have_independent_meters(self) -> None:
        p = replace(demo_profile(), limits=Limits(history_chars=1000, context_chars=20_000))
        provider = Mock()
        provider.complete.return_value = Answer("готово")
        with open_session(p) as session:
            session.remember("а" * 400, "б" * 400)
            self.assertEqual(run_task("привет", session, provider).status, "ok")
            actual = provider.complete.call_args.args[0]
            _, size = actual.fit_context(20_000)
            self.assertAlmostEqual(session.context_fill_ratio(), size / 20_000)
            self.assertGreater(session.history_fill_ratio() or 0, 0.8)
            info = session.local("/context") or ""
            self.assertIn(f"Инструкции {len(actual.instructions)}", info)
            self.assertIn(f"схемы {sum(t.context_chars for t in actual.tools)}", info)
            self.assertIn("результаты инструментов 0", info)
            session.local("/compact")
            self.assertLess(session.history_fill_ratio() or 0, 0.7)
            self.assertEqual(session.last_context_chars, size)
            session.reset()
            self.assertNotIn("схемы", session.local("/context") or "")
            self.assertEqual(session.context_fill_ratio(), 0)
        with open_session(demo_profile()) as session:
            self.assertIsNone(session.history_fill_ratio())

    def test_context_counts_only_messages_after_token_budget(self) -> None:
        provider = Mock()
        provider.complete.return_value = ModelResponse(
            Answer("готово"), {"prompt_tokens": 17, "completion_tokens": 2}
        )
        with open_session(demo_profile()) as session:
            latest = session.request("вопрос")
            budget = Budget(1, 1, tokens=payload_size(latest) + 100)
            session.remember("old" * 200, "old" * 200)
            self.assertEqual(run_task("вопрос", session, provider, budget=budget).status, "ok")
            sent = provider.complete.call_args.args[0]
            self.assertEqual(sent.messages, latest.messages)
            self.assertEqual(session.last_context_chars, sent.fit_context(64000)[1])
            self.assertIn("17 токенов", session.local("/context") or "")

    def test_only_identical_successful_reads_share_the_latest_output(self) -> None:
        content = "строка " * 800
        for name in ("file_read", "table_read", "web_search"):
            with self.subTest(name=name):
                history = Transcript(Limits(history_chars=48000, history_turns=20))

                def add(
                    path: str,
                    output: str,
                    *,
                    error: bool = False,
                    name: str = name,
                    history: Transcript = history,
                ) -> None:
                    cid = str(history.turn_count)
                    call = ToolCall(name, {"path": path}, cid, "opaque")
                    history.append(Message("user", "прочитай"))
                    history.append(Message("assistant", tool_calls=(call,)))
                    history.append(Message("tool", output, (), cid, name, error))
                    history.append(Message("assistant", "готово"))
                    history.trim_to_limits()

                add("a", content)
                add("b", content)
                add("b", content, error=True)
                add("a", content + "!")
                add("a", content)
                self.assertEqual(history.messages[2].content, content)
                add("a", content)
                outputs = [m for m in history.messages if m.role == "tool"]
                self.assertEqual([m.tool_call_id for m in outputs], list("012345"))
                self.assertEqual([m.content for m in outputs[:4]], [content] * 3 + [content + "!"])
                self.assertEqual(outputs[-1].content, content)
                if name == "web_search":
                    self.assertEqual(outputs[-2].content, content)
                else:
                    self.assertIn("повторном чтении", outputs[-2].content)
                    self.assertLess(len(outputs[-2].content), 150)
                self.assertEqual(
                    history.messages[-7].tool_calls[0].google_thought_signature, "opaque"
                )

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
