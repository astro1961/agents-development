"""Regression tests for fixes from the 2026-12-28 external architecture & bug review."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from agent.config import DEFAULT_PROFILE, Limits, Profile, load_profile
from agent.core import run_task
from agent.files import Workspace
from agent.harness import Session
from agent.hooks import AskUser, Cached, Deny, TaskContext
from agent.policies import FilesHook, PolicyGate, WebPolicy
from agent.providers import Answer, ModelResponse, Observation, ProviderFailure
from agent.runtime import open_session
from agent.storage import isolated_home
from agent.tools import Registry, Tool, ToolCall, ToolSpec
from agent.web import Web


def _stub(*decisions: object) -> Mock:
    client = Mock()
    client.complete.side_effect = [
        d if isinstance(d, Exception) else ModelResponse(d)  # type: ignore[arg-type]
        for d in decisions
    ]
    return client


def _agent_profile(work: Path) -> Profile:
    return replace(load_profile(DEFAULT_PROFILE), workspace=work)


class Step1CoreAndPolicyTests(unittest.TestCase):
    def test_file_patch_allows_empty_new_text_for_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            work = root / "work"
            work.mkdir()
            (work / "note.md").write_text("alpha\nremove me\nbeta\n", encoding="utf-8")
            with isolated_home(home), open_session(_agent_profile(work)) as session:
                llm = _stub(
                    ToolCall(
                        "file_patch",
                        {"path": "note.md", "old_text": "remove me\n", "new_text": ""},
                    ),
                    Answer("Строка удалена."),
                )
                res = run_task("Удали строку remove me", session, llm, approve=lambda _c: True)
            self.assertEqual(res.status, "ok")
            self.assertEqual((work / "note.md").read_text(encoding="utf-8"), "alpha\nbeta\n")

    def test_web_policy_includes_declined_write_in_synthesis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            work = root / "work"
            work.mkdir()
            hit = [
                {"url": "https://docs.example.org/py", "title": "Docs", "content": "Python 3.13"}
            ]
            with (
                isolated_home(home),
                patch("agent.web._tavily", return_value=hit),
                open_session(_agent_profile(work)) as session,
            ):
                llm = _stub(
                    ToolCall("web_search", {"query": "Python 3.13"}),
                    ToolCall(
                        "file_write", {"path": "out.txt", "content": "hello", "mode": "create"}
                    ),
                    Answer("Ответ без сносок."),
                    Answer("Запись отклонена пользователем [1]."),
                )
                res = run_task(
                    "Найди и запиши",
                    session,
                    llm,
                    approve=lambda _c: Deny("Пользователь отклонил действие.", terminal=False),
                )
            self.assertEqual(res.status, "ok")
            final_req = llm.complete.call_args_list[-1].args[0]
            self.assertTrue(final_req.final_only)
            self.assertIn("file_write", final_req.question)
            self.assertIn("error_or_declined", final_req.question)
            self.assertFalse((work / "out.txt").exists())

    def test_web_policy_degrades_gracefully_without_fabricated_refs(self) -> None:
        web = Web(4000)
        policy = WebPolicy(web, Limits())
        hit = [{"url": "https://docs.example.org/a", "title": "Alpha", "content": "Fact A"}]
        with patch("agent.web._tavily", return_value=hit):
            web.search({"query": "alpha"}, 5.0)
        ctx = TaskContext("вопрос")
        # First reply without [1] triggers one citation retry.
        self.assertIsNone(policy.after_model(ctx, Answer("Ответ без сносок."), last=False))
        self.assertIn("citation_retry", ctx.flags)
        # Second reply still without [1], no fabricated refs -> graceful degradation with sources.
        degraded = policy.after_model(ctx, Answer("Ответ без сносок."), last=False)
        self.assertIsInstance(degraded, Answer)
        assert isinstance(degraded, Answer)
        self.assertIn("Примечание:", degraded.text)
        self.assertIn("https://docs.example.org/a", degraded.text)
        # Fabricated citation ID [7] or raw URL still fails strictly!
        with self.assertRaises(ProviderFailure):
            policy.after_model(ctx, Answer("Ответ [7]."), last=True)
        with self.assertRaises(ProviderFailure):
            policy.after_model(ctx, Answer("См. https://fake.example.org"), last=True)

    def test_policy_gate_fail_closed_on_unknown_tool_and_metadata_taint(self) -> None:
        read_spec = ToolSpec(
            "custom_read",
            "Read",
            ("p",),
            reads_private=True,
            untrusted_output=True,
            domain="files",
        )
        send_spec = ToolSpec("custom_send", "Send", ("q",), sends_external=True, domain="web")
        gate = PolicyGate((read_spec, send_spec))
        ctx = TaskContext("test", step=1)
        # Unknown tool defaults to fail-closed AskUser.
        self.assertIsInstance(gate.before_tool(ctx, ToolCall("mystery_tool", {})), AskUser)
        # Reading a private tool marks context private -> subsequent external send requires AskUser.
        gate.after_tool(ctx, Observation(ToolCall("custom_read", {"p": "a"}), "secret-free", None))
        self.assertIn("private_context", ctx.flags)
        self.assertIsInstance(gate.before_tool(ctx, ToolCall("custom_send", {"q": "hi"})), AskUser)

    def test_tool_limit_graceful_synthesis_when_observations_exist(self) -> None:
        reader = Mock(return_value="fact=42")
        tool = Tool(ToolSpec("lookup", "Lookup", ("q",)), reader)
        profile = Profile("test", frozenset({"lookup"}), Limits(max_steps=4, max_tool_calls=1))
        session = Session(profile, Registry(tool))
        llm = _stub(
            ToolCall("lookup", {"q": "a"}),
            ToolCall("lookup", {"q": "b"}),
            Answer("По уже полученным данным: fact=42."),
        )
        res = run_task("найди", session, llm)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.tool_calls, 1)
        self.assertIn("fact=42", res.answer or "")
        self.assertTrue(llm.complete.call_args_list[-1].args[0].final_only)

    def test_partial_mutation_recorded_in_history_on_task_failure(self) -> None:
        writer = Mock(return_value="written")
        w_tool = Tool(ToolSpec("file_write", "Write", ("path",), mutating=True), writer)
        profile = Profile("test", frozenset({"file_write"}), Limits(max_steps=3, max_tool_calls=2))
        session = Session(profile, Registry(w_tool))
        # Step 1 writes a.txt, step 2 tries invalid tool -> task fails with unknown_tool.
        llm = _stub(
            ToolCall("file_write", {"path": "a.txt"}),
            ToolCall("nonexistent", {}),
        )
        res = run_task("запиши a.txt", session, llm)
        self.assertEqual(res.status, "unknown_tool")
        self.assertEqual(session.history_size, 1)
        last_turn = session.request("next").history[-1]
        self.assertIn("a.txt", last_turn.answer)
        self.assertIn("unknown_tool", last_turn.answer)

    def test_mutating_invalid_arguments_repaired_or_surfaced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            work = root / "work"
            work.mkdir()
            with isolated_home(home), open_session(_agent_profile(work)) as session:
                # Model tries file_write with bad mode, gets retry hint, then claims "Готово"!
                llm = _stub(
                    ToolCall("file_write", {"path": "x.txt", "content": "hi", "mode": "bad"}),
                    Answer("Готово."),
                )
                res = run_task("Запиши x.txt", session, llm, approve=lambda _c: True)
            self.assertEqual(res.status, "ok")
            self.assertIn("Невыполненные изменения:", res.answer or "")
            self.assertIn("x.txt", res.answer or "")

    def test_duplicate_file_read_returns_cached_hint_once_then_no_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            work = root / "work"
            work.mkdir()
            (work / "a.txt").write_text("hello\n", encoding="utf-8")
            ws = Workspace(work, 4000)
            hook = FilesHook(ws)

            call = ToolCall("file_read", {"path": "a.txt"})
            ctx = TaskContext("read", observations=(Observation(call, "hello", None),))
            verdict = hook.before_tool(ctx, call)
            self.assertIsInstance(verdict, Cached)

            # End-to-end: 2nd read gets cached hint and model answers ok; 3rd read hits no_progress.
            with isolated_home(home), open_session(_agent_profile(work)) as session:
                llm_ok = _stub(call, call, Answer("Прочитано: hello."))
                res_ok = run_task("прочитай", session, llm_ok)
                self.assertEqual(res_ok.status, "ok")
                llm_loop = _stub(call, call, call, Answer("никогда"))
                res_loop = run_task("прочитай ещё", session, llm_loop)
                self.assertEqual(res_loop.status, "no_progress")


class Step2ParsingSecretsWebAndRetryTests(unittest.TestCase):
    def test_secret_detection_word_boundaries_and_new_patterns(self) -> None:
        from agent.storage import has_secret

        for safe_text in (
            "task-scheduler",
            "risk-assessment",
            "disk-space-check",
            "https://example.com:8443/path?email=a@b.com",
            "https://alice@example.com/repo",
        ):
            self.assertFalse(has_secret(safe_text), safe_text)
        for leaked in (
            "sk-12345678abcd",
            "token = sk-12345678abcd",
            "ghp_" + "A" * 24,
            "github_pat_" + "a1B2_" * 6,
            "AKIAIOSFODNN7EXAMPLE",
            "postgres://alice:SuperPass99@db.internal:5432/app",
        ):
            self.assertTrue(has_secret(leaked), leaked)

    def test_date_hook_date_only_and_language_hook_overrides(self) -> None:
        from agent.policies import DateHook, _is_wrong_language, detect_language
        from agent.providers import Request

        req = DateHook().before_model(TaskContext("hi"), Request("base", (), "hi", (), ()))
        # Date-only ISO format (YYYY-MM-DD), no "T" timestamp breaking KV cache every minute.
        self.assertRegex(req.instructions, r"Сегодня \d{4}-\d{2}-\d{2}\.")
        self.assertNotIn("T", req.instructions.split("Сегодня", 1)[1])

        self.assertIsNone(detect_language("Поприветствуй меня по-французски"))
        self.assertIsNone(detect_language("Ответь по-немецки"))
        self.assertFalse(_is_wrong_language("ru", "git log --oneline --graph --decorate --all"))
        self.assertTrue(
            _is_wrong_language("ru", "Sure, here are the best sci-fi comedy movies for you.")
        )

    def test_file_read_reports_honest_truncated_line_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "big.txt").write_text(
                "\n".join(f"line_{i:03d} " + "x" * 35 for i in range(1, 301)),
                encoding="utf-8",
            )
            ws = Workspace(work, 1200)
            out = ws.file_read({"path": "big.txt"}, 5.0)
            self.assertNotIn("строки 1–300 из 300", out)
            self.assertIn("показаны строки 1–", out)
            self.assertIn("обрезано", out)
            self.assertIn("продолжение: start_line=", out)

    def test_tables_context_aware_comma_inference(self) -> None:
        from decimal import Decimal

        from agent.tables import Tables, parse_numeric
        from agent.tools import ActionError

        self.assertEqual(parse_numeric("$1,234"), (Decimal("1234"), "USD"))
        self.assertEqual(parse_numeric("0,10"), (Decimal("0.10"), ""))
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ws = Workspace(work, 4000)
            tables = Tables(ws)

            # Purely ambiguous column -> ActionError instead of silently summing to 3.734!
            (work / "ambig.csv").write_text('item,price\nA,"1,234"\nB,"2,500"\n', encoding="utf-8")
            res_ambig = tables.table_aggregate(
                {"path": "ambig.csv", "agg_col": "price", "agg_op": "sum"}, 5.0
            )
            self.assertIsInstance(res_ambig, ActionError)
            self.assertIn("Неоднозначный", res_ambig)

            # USD currency cue -> thousands -> 3734!
            (work / "usd.csv").write_text('item,price\nA,"$1,234"\nB,"$2,500"\n', encoding="utf-8")
            res_usd = tables.table_aggregate(
                {"path": "usd.csv", "agg_col": "price", "agg_op": "sum"}, 5.0
            )
            self.assertNotIsInstance(res_usd, ActionError)
            self.assertIn("3734", res_usd)

            # Dot-decimal cue in another row -> thousands -> 3833.5!
            (work / "dot.csv").write_text(
                'item,price\nA,"1,234"\nB,"2,500"\nC,"99.50"\n', encoding="utf-8"
            )
            res_dot = tables.table_aggregate(
                {"path": "dot.csv", "agg_col": "price", "agg_op": "sum"}, 5.0
            )
            self.assertNotIsInstance(res_dot, ActionError)
            self.assertIn("3833.5", res_dot)

            # Decimal-comma cue in another row -> decimal -> 1.75!
            (work / "dec.csv").write_text('item,weight\nA,"1,250"\nB,"0,500"\n', encoding="utf-8")
            res_dec = tables.table_aggregate(
                {"path": "dec.csv", "agg_col": "weight", "agg_op": "sum"}, 5.0
            )
            self.assertNotIsInstance(res_dec, ActionError)
            self.assertIn("1.75", res_dec)

            # Conflicting cues -> ActionError!
            (work / "mix.csv").write_text(
                'item,val\nA,"1,234"\nB,"0,50"\nC,"99.50"\n', encoding="utf-8"
            )
            res_mix = tables.table_aggregate(
                {"path": "mix.csv", "agg_col": "val", "agg_op": "sum"}, 5.0
            )
            self.assertIsInstance(res_mix, ActionError)
            self.assertIn("Смешанный", res_mix)

    def test_web_retains_previous_sources_across_turns_and_clears_on_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            work = root / "work"
            work.mkdir()
            search_hit = [
                {"url": "https://docs.example.org/p1", "title": "Page 1", "content": "Snippet 1"}
            ]
            extract_hit = [
                {
                    "url": "https://docs.example.org/p1",
                    "title": "Page 1",
                    "raw_content": "Full body of Page 1",
                }
            ]
            with (
                isolated_home(home),
                patch("agent.web._tavily", side_effect=[search_hit, extract_hit]),
                open_session(_agent_profile(work)) as session,
            ):
                t1 = run_task(
                    "Найди про Page 1",
                    session,
                    _stub(ToolCall("web_search", {"query": "Page 1"}), Answer("Нашёл [1].")),
                )
                self.assertEqual(t1.status, "ok")
                t2 = run_task(
                    "Открой первый источник [1]",
                    session,
                    _stub(ToolCall("web_extract", {"source": "1"}), Answer("Содержимое [1].")),
                )
                self.assertEqual(t2.status, "ok")
                self.assertIn("https://docs.example.org/p1", t2.answer or "")
                # Resetting session clears previous_sources so [1] cannot leak across sessions.
                session.reset()
                t3 = run_task(
                    "Открой [1]",
                    session,
                    _stub(ToolCall("web_extract", {"source": "1"})),
                )
                self.assertEqual(t3.status, "invalid_arguments")

    def test_tasks_200_cyrillic_items_fit_file_limit(self) -> None:
        from agent.tasks import Tasks

        with tempfile.TemporaryDirectory() as tmp:
            with isolated_home(Path(tmp)):
                tasks = Tasks("test")
                for i in range(1, 201):
                    tasks.add_item(
                        f"Задача номер {i}: проверить отчёт и документацию", for_tool=False
                    )
                count, rendered = tasks.listing()
                self.assertEqual(count, 200)
                self.assertIn("T200", rendered)

    def test_fit_context_trims_older_observations_keeping_latest_intact(self) -> None:
        from agent.providers import Request

        c1 = ToolCall("file_read", {"path": "a.txt"})
        c2 = ToolCall("file_read", {"path": "b.txt"})
        o1 = Observation(c1, "A" * 1000)
        o2 = Observation(c2, "B" * 400)
        req = Request("inst", (), "q", (), (o1, o2))
        fitted, size = req.fit_context(800)
        self.assertLessEqual(size, 800)
        self.assertIn("сокращено по лимиту контекста", fitted.observations[0].result)
        self.assertEqual(fitted.observations[1].result, "B" * 400)

    def test_llm_retries_transient_429_and_503_but_not_401(self) -> None:
        import json

        from agent.llm import OpenAICompatibleProvider
        from agent.providers import Request

        ok_body = json.dumps(
            {
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
                ]
            }
        ).encode("utf-8")

        def make_resp(status: int, body: bytes = b"err") -> Mock:
            r = Mock()
            r.status = status
            r.read.return_value = body
            r.getheader.return_value = None
            return r

        req = Request("inst", (), "hi", (), ())
        provider = OpenAICompatibleProvider("https://example.invalid/v1", "key")
        with (
            patch("agent.llm.HTTPSConnection") as conn_cls,
            patch("agent.llm.time.sleep") as sleeper,
        ):
            conn_cls.return_value.getresponse.side_effect = [
                make_resp(429),
                make_resp(503),
                make_resp(200, ok_body),
            ]
            reply = provider.complete(req, timeout=30.0)
            self.assertEqual(reply.decision, Answer("ok"))
            self.assertEqual(sleeper.call_count, 2)

            sleeper.reset_mock()
            conn_cls.return_value.getresponse.side_effect = [make_resp(401)]
            with self.assertRaises(ProviderFailure) as ctx_err:
                provider.complete(req, timeout=30.0)
            self.assertEqual(ctx_err.exception.status, "auth_error")
            sleeper.assert_not_called()


if __name__ == "__main__":
    unittest.main()
