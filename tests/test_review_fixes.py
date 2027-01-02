"""Comprehensive v2 regression tests for unified Transcript, PermissionGate, tools, and chat UX."""

from __future__ import annotations

import io
import os
import shutil
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from agent.chat import Stats, _ChatApp, _ChatView
from agent.cli import main
from agent.config import DEFAULT_PROFILE, Limits, Profile, load_models, load_profile
from agent.core import run_task
from agent.files import MAX_PDF_BYTES, Workspace
from agent.guard import PermissionGate
from agent.harness import Session
from agent.llm import OpenAICompatibleProvider
from agent.markdown import render_markdown
from agent.providers import Answer, Message, ModelResponse, ProviderFailure, Request
from agent.runtime import open_session
from agent.storage import MemoryErrorLocal, has_secret, isolated_home, load_settings
from agent.tables import Tables
from agent.tasks import Tasks
from agent.tools import (
    ActionError,
    Registry,
    RejectedArguments,
    Tool,
    ToolCall,
    ToolSpec,
)
from evals.live_eval import make_minimal_pdf


def _stub(*decisions: object) -> Mock:
    client = Mock()
    client.complete.side_effect = [
        d if isinstance(d, Exception) else ModelResponse(d)  # type: ignore[arg-type]
        for d in decisions
    ]
    return client


def _agent_profile(work: Path) -> Profile:
    return replace(load_profile(DEFAULT_PROFILE), workspace=work)


class V2CoreAndSecurityTests(unittest.TestCase):
    def test_permission_gate_fail_closed_and_privacy_taint(self) -> None:
        read_spec = ToolSpec("custom_read", "read", (), reads_private=True)
        send_spec = ToolSpec("custom_send", "send", (), sends_external=True)
        gate = PermissionGate((read_spec, send_spec))
        self.assertEqual(gate.check(ToolCall("unknown_x", {}), None), "ask")
        self.assertEqual(gate.check(ToolCall("custom_send", {}), send_spec), "allow")
        gate.record(read_spec, ok=True)
        self.assertTrue(gate.session_private)
        self.assertEqual(gate.check(ToolCall("custom_send", {}), send_spec), "ask")
        self.assertEqual(gate.check(ToolCall("custom_send", {}), send_spec, direct=True), "allow")

    def test_unified_transcript_preserves_tool_evidence_and_failed_turns_automatically(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home, work = root / "home", root / "work"
            home.mkdir()
            work.mkdir()
            (work / "spec.md").write_text("Код проекта 7731\n", encoding="utf-8")
            with isolated_home(home), open_session(_agent_profile(work), chat=True) as session:
                # 1. Completed turn with file_read keeps tool call + result right in messages[]!
                llm1 = _stub(
                    ToolCall("file_read", {"path": "spec.md"}),
                    Answer("Прочитал spec.md."),
                )
                r1 = run_task("прочитай spec.md", session, llm1)
                self.assertEqual(r1.status, "ok")
                llm2 = _stub(Answer("В spec.md код 7731."))
                r2 = run_task("А какой там код?", session, llm2)
                self.assertEqual(r2.status, "ok")
                msgs2 = llm2.complete.call_args.args[0].messages
                self.assertTrue(any(m.role == "tool" and "7731" in m.content for m in msgs2))

                # 2. Failed turn (timeout / error) still remains visible on the very next turn.
                llm_fail = _stub(
                    ToolCall("file_list", {"path": ".", "unknown_flag": True}),
                    TimeoutError(),
                )
                r3 = run_task("проверь папку", session, llm_fail)
                self.assertEqual(r3.status, "timeout")
                llm4 = _stub(Answer("На прошлом шаге параметр unknown_flag был отклонён."))
                r4 = run_task("что пошло не так?", session, llm4)
                self.assertEqual(r4.status, "ok")
                msgs4 = llm4.complete.call_args.args[0].messages
                self.assertTrue(any("unknown_flag" in m.content for m in msgs4 if m.role == "tool"))

                # 3. Privacy taint holds across turns, /forget prunes transcript, /new resets.
                with patch("agent.web._tavily") as tavily:
                    run_task(
                        "найди в сети",
                        session,
                        _stub(ToolCall("web_search", {"query": "7731"}), Answer("отклонено")),
                    )
                    tavily.assert_not_called()
                session.forget_context("7731")
                self.assertFalse(any("7731" in m.content for m in session.transcript.messages))
                session.reset()
                self.assertEqual(session.transcript.messages, [])

    def test_last_step_and_output_limit_auto_wrap_up(self) -> None:
        presets = load_models()
        for key in ("nvidia", "alibaba", "cloudflare"):
            self.assertEqual(presets[key].model.max_tokens, 8192, key)

        reader = Mock(return_value="содержимое отчёта")
        tool = Tool(ToolSpec("lookup", "Lookup", ("q",)), reader)
        profile = Profile("test", frozenset({"lookup"}), Limits(max_steps=2, max_tool_calls=5))
        session = Session(profile, Registry(tool))
        llm = _stub(ToolCall("lookup", {"q": "a"}), Answer("Итог."))
        res = run_task("проверь", session, llm)
        self.assertEqual(res.status, "ok")
        self.assertTrue(llm.complete.call_args_list[1].args[0].final_only)

        # output_limit triggers one automatic final_only retry.
        profile2 = Profile("test", frozenset({"lookup"}), Limits(max_steps=5, max_tool_calls=5))
        session2 = Session(profile2, Registry(tool))
        client = Mock()
        client.complete.side_effect = [
            ModelResponse(ToolCall("lookup", {"q": "report"})),
            ModelResponse(None, {"completion_tokens": 2048}, finish_reason="length"),
            ModelResponse(Answer("Краткий итог.")),
        ]
        res2 = run_task("проверь отчёт", session2, client)
        self.assertEqual((res2.status, res2.answer), ("ok", "Краткий итог."))
        self.assertTrue(client.complete.call_args_list[2].args[0].final_only)

    def test_optional_empty_and_null_args_cleaned_and_param_hints_returned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "docs").mkdir()
            (work / "docs" / "a.md").write_text("hello\n", encoding="utf-8")
            (work / ".env").write_text("SECRET=1\n", encoding="utf-8")
            ws = Workspace(work, 4000)

            with self.assertRaises(RejectedArguments):
                ws.file_read({"path": "./.env"}, 5.0)
            with self.assertRaises(RejectedArguments):
                ws.file_read({"path": "./../outside.txt"}, 5.0)

            profile = Profile(
                "test", frozenset({"file_list"}), Limits(max_steps=5, max_tool_calls=5)
            )
            session = Session(profile, Registry(*ws.tools()))
            llm_opt = _stub(
                ToolCall(
                    "file_list",
                    {"path": "./docs", "glob": "", "max_entries": None},  # type: ignore[dict-item]
                ),
                Answer("Нашёл a.md."),
            )
            self.assertEqual(run_task("покажи docs", session, llm_opt).status, "ok")

            llm_fix = _stub(
                ToolCall("file_list", {"path": "docs", "recursive": True}),
                ToolCall("file_list", {"path": "docs"}),
                Answer("Готово."),
            )
            self.assertEqual(run_task("список docs", session, llm_fix).status, "ok")
            self.assertIn(
                "recursive", llm_fix.complete.call_args_list[1].args[0].messages[-1].content
            )

    def test_has_secret_word_boundaries_code_safety_and_url_schemes(self) -> None:
        self.assertFalse(has_secret("task-scheduler and risk-assessment"))
        self.assertFalse(has_secret('if token == "--": return True'))
        self.assertFalse(has_secret("SECRET = re.compile(r'foo')"))
        self.assertFalse(has_secret("учётные данные в URL (scheme://user:pass@)"))
        self.assertTrue(has_secret("sk-1234567890abcdef"))
        self.assertTrue(has_secret("ghp_1234567890abcdefghij1234567890"))
        self.assertTrue(has_secret("AKIAIOSFODNN7EXAMPLE"))
        self.assertTrue(has_secret("https://alice:secret123@example.org/api"))
        self.assertTrue(has_secret("postgres://admin:superpass@db.internal:5432/app"))
        # Bare provider/platform secrets without variable names (S1).
        google_key = "".join(("AIza", "SyD-fakeGoogleApiKey1234567890abcdef"))
        telegram_token = ":".join(("123456789", "AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw"))
        slack_bot = "-".join(("xoxb", "123456789012", "123456789012", "AbCdEfGhIjKlMnOpQrStUvWx"))
        slack_user = "-".join(
            ("xoxp", "123456789012", "123456789012", "123456789012", "abcdef123456")
        )
        slack_app = "-".join(
            ("xapp", "1", "A0123456789", "1234567890123", "0123456789abcdef0123456789abcdef")
        )
        jwt_token = ".".join(
            (
                "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
                "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4ifQ",
                "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
            )
        )
        self.assertTrue(has_secret(google_key))
        self.assertTrue(has_secret(telegram_token))
        self.assertTrue(has_secret(slack_bot))
        self.assertTrue(has_secret(slack_user))
        self.assertTrue(has_secret(slack_app))
        self.assertTrue(has_secret(jwt_token))
        # Non-secret strings with colons, dots, or short prefixes must not false-positive.
        self.assertFalse(has_secret("2027-01-02 16:26:44 info: ok"))
        self.assertFalse(has_secret("123456789:short"))
        self.assertFalse(has_secret("eyJnotajwt.onlytwo"))
        self.assertFalse(has_secret("AIzaShort"))
        self.assertFalse(has_secret("xoxb-short"))

        # Reading a workspace file with bare secrets masks every line before returning to model.
        secrets_list = (google_key, telegram_token, slack_bot, jwt_token)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "notes.txt").write_text(
                "public line\n" + "\n".join(secrets_list) + "\nend\n", encoding="utf-8"
            )
            read_out = Workspace(work, 4000).file_read({"path": "notes.txt"}, 5.0)
            self.assertIn("public line", read_out)
            self.assertIn("end", read_out)
            self.assertEqual(read_out.count("[скрыто]"), len(secrets_list))
            for item in secrets_list:
                self.assertNotIn(item, read_out)

    def test_http_429_and_5xx_retries_without_retrying_401(self) -> None:
        provider = OpenAICompatibleProvider("https://example.org/v1", key="placeholder")
        ok_body = b'{"choices":[{"finish_reason":"stop","message":{"content":"ok"}}]}'
        resp_429 = Mock(status=429, getheader=Mock(return_value="0"), read=Mock(return_value=b""))
        resp_503 = Mock(status=503, getheader=Mock(return_value=None), read=Mock(return_value=b""))
        resp_200 = Mock(
            status=200, getheader=Mock(return_value=None), read=Mock(return_value=ok_body)
        )
        conn = Mock()
        conn.getresponse.side_effect = [resp_429, resp_503, resp_200]
        req = Request("sys", (Message("user", "hi"),))
        with patch("agent.llm.HTTPSConnection", return_value=conn), patch("agent.llm.time.sleep"):
            out = provider.complete(req, timeout=10.0)
        self.assertEqual(out.decision, Answer("ok"))
        self.assertEqual(conn.request.call_count, 3)

        conn2 = Mock()
        conn2.getresponse.return_value = Mock(status=401, read=Mock(return_value=b""))
        with (
            patch("agent.llm.HTTPSConnection", return_value=conn2),
            self.assertRaises(ProviderFailure) as ctx,
        ):
            provider.complete(req, timeout=10.0)
        self.assertEqual(ctx.exception.status, "auth_error")
        self.assertEqual(conn2.request.call_count, 1)


class V2FilesTablesSkillsAndTasksTests(unittest.TestCase):
    def test_file_patch_delete_bfs_typos_pdf_and_section_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            apps = work / "Apps"
            apps.mkdir()
            for i in range(40):
                (apps / f"f{i:02d}.txt").write_text("x\n", encoding="utf-8")
            docs = work / "Documents" / "guide"
            docs.mkdir(parents=True)
            (docs / "manual.md").write_text("# Гайд\n\nКод проекта: 4280\n", encoding="utf-8")
            (work / "notes.md").write_text("line1\nDELETE_ME\nline2\n", encoding="utf-8")
            (work / "a" / "b" / "c" / "d" / "e").mkdir(parents=True)
            (work / "a" / "b" / "c" / "d" / "e" / "Core_Engine.py").write_text(
                "class PolicyGate:\n    pass\n", encoding="utf-8"
            )
            (work / "report.pdf").write_bytes(make_minimal_pdf("Quarterly Revenue: 7915 USD"))
            (work / "bad.pdf").write_bytes(b"not a pdf")
            (work / "huge.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * MAX_PDF_BYTES)
            ws = Workspace(work, 4000)

            # BFS finds top-level Documents even with 40 files in Apps/.
            top = ws.file_list({"path": ".", "max_entries": 20}, 5.0)
            self.assertIn("Documents/", top)
            # Typo path and root-name repeat give ActionError with helpful suggestions.
            typo = ws.file_list({"path": "Socuments/guide"}, 5.0)
            self.assertIsInstance(typo, ActionError)
            self.assertIn("Documents/", typo)
            bad_root = ws.file_list({"path": work.name}, 5.0)
            self.assertIn(f"Вы уже внутри рабочей папки «{work.name}»", bad_root)
            # Substring & deep glob search finds depth-5 file.
            self.assertNotIn("Core_Engine.py", ws.file_list({"path": "."}, 5.0))
            self.assertIn("Core_Engine.py", ws.file_list({"path": ".", "glob": "core"}, 5.0))
            # Fuzzy fallback in file_search.
            (work / "mod.py").write_text("class PolicyGate:\n    pass\n", encoding="utf-8")
            self.assertIn("PolicyGate", ws.file_search({"query": "PolcyGate"}, 5.0))
            # section fallback returns short file content.
            self.assertIn(
                "4280", ws.file_read({"path": "Documents/guide/manual.md", "section": "Код"}, 5.0)
            )
            # file_patch deletion via empty new_text.
            patched = ws.file_patch(
                {"path": "notes.md", "old_text": "DELETE_ME\n", "new_text": ""}, 5.0
            )
            self.assertNotIsInstance(patched, ActionError)
            self.assertEqual((work / "notes.md").read_text(), "line1\nline2\n")
            # PDF reading & error handling.
            self.assertIsInstance(ws.file_read({"path": "bad.pdf"}, 5.0), ActionError)
            self.assertIsInstance(ws.file_read({"path": "huge.pdf"}, 5.0), ActionError)
            with patch("agent.files.shutil.which", return_value=None):
                self.assertIn("pdftotext", ws.file_read({"path": "report.pdf"}, 5.0))
            if shutil.which("pdftotext"):
                self.assertIn("7915", ws.file_read({"path": "report.pdf"}, 5.0))

        # DESIGN.md in repo is readable cleanly without secret false positives.
        repo_ws = Workspace(Path(__file__).resolve().parents[1], 8000)
        self.assertIn("Проектные решения", repo_ws.file_read({"path": "DESIGN.md"}, 5.0))

    def test_tables_two_filters_context_commas_and_tasks_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work, home = root / "work", root / "home"
            work.mkdir()
            home.mkdir()
            (work / "sales.csv").write_text(
                "region;status;amount\n"
                "Север;paid;1 200,50\n"
                "Юг;paid;300,25\n"
                "Север;cancelled;999,00\n"
                "Север;paid;0,10\n",
                encoding="utf-8",
            )
            (work / "us.csv").write_text('item,price\nA,"$1,234"\nB,$99.50\n', encoding="utf-8")
            ws = Workspace(work, 4000)
            tables = Tables(ws)
            agg = tables.table_aggregate(
                {
                    "path": "sales.csv",
                    "filter_col": "region",
                    "filter_value": "Север",
                    "filter_col2": "status",
                    "filter_value2": "paid",
                    "agg_col": "amount",
                    "agg_op": "sum",
                },
                5.0,
            )
            self.assertIn("1200.6", agg)
            self.assertNotIn("1500.85", agg)
            us_sum = tables.table_aggregate(
                {"path": "us.csv", "agg_col": "price", "agg_op": "sum"}, 5.0
            )
            self.assertIn("1333.5", us_sum)

            with patch.dict(os.environ, {"AGENT_HOME": str(home)}):
                store = Tasks("agent")
                store.add_item("Низкий", priority="low", for_tool=False)
                store.add_item("Высокий", priority="high", due="2027-05-15", for_tool=False)
                listed = store.tool_list({"status": "open", "priority": "high"}, 5.0)
                self.assertIn("T2", listed)
                self.assertNotIn("Низкий", listed)

    def test_builtin_lazy_skills_and_memory_propose_edit_forget(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            profile = load_profile(DEFAULT_PROFILE)
            with (
                patch.dict(os.environ, {"AGENT_HOME": home}),
                open_session(profile, chat=True) as session,
            ):
                listing = session.local("/skills") or ""
                self.assertNotIn("Пропущено:", listing)
                self.assertIn("code-review", listing)
                self.assertIn("checklist.md", listing)
                self.assertIn("table-audit", listing)
                self.assertIn("checks.md", listing)

                llm_cr = _stub(
                    ToolCall("skill_load", {"name": "code-review"}),
                    ToolCall("skill_load", {"name": "code-review", "file": "checklist.md"}),
                    ToolCall("skill_load", {"name": "code-review", "file": "checklist.md"}),
                    Answer("Готово."),
                )
                self.assertEqual(run_task("ревью", session, llm_cr).status, "ok")
                req2 = llm_cr.complete.call_args_list[1].args[0]
                self.assertIn("Навык code-review.", req2.instructions)
                self.assertNotIn("Чек-лист код-ревью", req2.instructions)
                self.assertIn(
                    "Чек-лист код-ревью",
                    llm_cr.complete.call_args_list[2].args[0].messages[-1].content,
                )

                # memory_propose add -> edit -> forget -> stale edit guard.
                q1 = "Наш релиз в пятницу"
                run_task(
                    q1,
                    session,
                    _stub(
                        ToolCall(
                            "memory_propose",
                            {"target": "fact", "quote": q1, "summary": "Релиз в пятницу"},
                        ),
                        Answer("Ок."),
                    ),
                )
                session.local("/accept")
                self.assertIn("M1  Релиз в пятницу", session.local("/memory") or "")
                q2 = "Перенесли релиз на понедельник"
                run_task(
                    q2,
                    session,
                    _stub(
                        ToolCall(
                            "memory_propose",
                            {
                                "target": "fact",
                                "action": "edit",
                                "entry_id": "M1",
                                "quote": q2,
                                "summary": "Релиз в понедельник",
                            },
                        ),
                        Answer("Ок."),
                    ),
                )
                self.assertIn("было:", session.capabilities["memory"].notice())
                session.local("/accept")
                self.assertIn("M1  Релиз в понедельник", session.local("/memory") or "")
                q3 = "Удали напоминание про релиз"
                run_task(
                    q3,
                    session,
                    _stub(
                        ToolCall(
                            "memory_propose",
                            {"target": "fact", "action": "forget", "entry_id": "M1", "quote": q3},
                        ),
                        Answer("Ок."),
                    ),
                )
                session.local("/accept")
                self.assertNotIn("Релиз в понедельник", session.local("/memory") or "")
                # Stale edit fails safely.
                session.local("/remember Исходный факт")
                run_task(
                    "Обнови",
                    session,
                    _stub(
                        ToolCall(
                            "memory_propose",
                            {
                                "target": "fact",
                                "action": "edit",
                                "entry_id": "M1",
                                "quote": "Обнови",
                                "summary": "Новый",
                            },
                        ),
                        Answer("Ок."),
                    ),
                )
                assert session.memory is not None
                session.memory._change("M", "Ручная правка", 1)
                with self.assertRaises(MemoryErrorLocal):
                    session.local("/accept")


class V2ChatUXTests(unittest.TestCase):
    def test_smart_compact_ctx_bar_typos_and_ru_layout(self) -> None:
        replies: list[ModelResponse | Exception] = [
            ModelResponse(Answer("Первый ответ про Омегу.")),
            ModelResponse(Answer("Второй ответ про релиз.")),
            ModelResponse(Answer("• Обсудили проект Омега и релиз.")),
            ModelResponse(Answer("Третий ответ.")),
            ProviderFailure("provider_error"),
        ]
        idx = {"n": 0}

        def fake_build(profile: Profile, emit: object, emit_reasoning: object) -> object:
            class Fake:
                def complete(self, request: object, *, timeout: float) -> ModelResponse:
                    item = replies[idx["n"]]
                    idx["n"] += 1
                    if isinstance(item, Exception):
                        raise item
                    return item

                def close(self) -> None:
                    pass

            return Fake()

        st = Stats(context=1200, incoming=1200, outgoing=100, measured=1, requests=1)
        self.assertEqual(st.fragments("nvidia", 0.4)[0][0], "class:bottom-toolbar")
        self.assertEqual(st.fragments("nvidia", 0.8)[0][0], "class:bottom-toolbar-warn")
        self.assertEqual(st.fragments("nvidia", 0.95)[0][0], "class:bottom-toolbar-crit")

        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            home, work = Path(folder) / "home", Path(folder) / "work"
            work.mkdir()
            out = io.StringIO()
            env = {**os.environ, "AGENT_HOME": str(home), "AGENT_LOG_LEVEL": "info"}
            cmds = "Ход 1\nХод 2\n/compact\nХод 3\n/compact\n/mdoel\n.учше\n/exit\n"
            with (
                patch.dict(os.environ, env, clear=True),
                patch("agent.chat._build_provider", side_effect=fake_build),
                patch("sys.stdin", io.StringIO(cmds)),
                redirect_stdout(out),
            ):
                self.assertEqual(main(["chat", "--workspace", str(work)]), 0)
            text = out.getvalue()
            self.assertIn("Сжатая сводка диалога", text)
            self.assertIn("Обсудили проект Омега", text)
            self.assertIn("Выдержки из диалога", text)
            self.assertIn("Возможно, имелось в виду: /model", text)
            self.assertIn("введите /exit", text)

    def test_double_ctrl_c_interactive_model_picker_thinking_default_and_web_session_approval(
        self,
    ) -> None:
        def fake_build(profile: Profile, emit: object, emit_reasoning: object) -> object:
            class Fake:
                def complete(self, request: object, *, timeout: float) -> ModelResponse:
                    return ModelResponse(Answer("Привет!"))

                def close(self) -> None:
                    pass

            return Fake()

        events: list[object] = [
            KeyboardInterrupt(),
            "привет",
            KeyboardInterrupt(),
            KeyboardInterrupt(),
        ]
        idx = {"n": 0}

        def fake_input() -> str:
            item = events[idx["n"]]
            idx["n"] += 1
            if isinstance(item, BaseException):
                raise item
            return str(item)

        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            home, work = Path(folder) / "home", Path(folder) / "work"
            work.mkdir()
            out = io.StringIO()
            env = {**os.environ, "AGENT_HOME": str(home), "AGENT_LOG_LEVEL": "info"}
            with (
                patch.dict(os.environ, env, clear=True),
                patch("agent.chat._build_provider", side_effect=fake_build),
                patch("builtins.input", side_effect=fake_input),
                redirect_stdout(out),
            ):
                self.assertEqual(main(["chat", "--workspace", str(work)]), 0)
            self.assertEqual(out.getvalue().count("Нажмите Ctrl+C ещё раз"), 2)
            self.assertIn("Выход.", out.getvalue())

            # /model --alibaba, /model 1, /model qwen, interactive picker, settings persistence.
            with (
                patch.dict(os.environ, env, clear=True),
                patch("agent.chat._build_provider", side_effect=fake_build),
                open_session(_agent_profile(work), chat=True) as session,
            ):
                app = _ChatApp(session, {}, demo=False, classic=True)
                assert isinstance(app.view, _ChatView)
                app.tty = True
                picker = Mock()
                picker.prompt.return_value = "2"
                app.view.confirm_prompt = picker
                buf = io.StringIO()
                with redirect_stdout(buf):
                    app._handle_model("")
                self.assertEqual(app.model_badge, "alibaba")
                self.assertEqual(load_settings("agent").get("model"), "alibaba")

                # Thinking enabled by default; web session approval stays scoped to web tools.
                view = _ChatView(session, tty=False, cloud=True)
                self.assertTrue(view.show_thinking)
                with (
                    patch("builtins.input", side_effect=["сессия", "нет"]),
                    redirect_stdout(io.StringIO()),
                ):
                    self.assertTrue(view.approve(ToolCall("web_search", {"query": "q1"})))
                    self.assertTrue(view.approve(ToolCall("web_search", {"query": "q2"})))
                    verdict = view.approve(
                        ToolCall("file_write", {"path": "a.txt", "content": "x"})
                    )
                    self.assertNotIsInstance(verdict, bool)

        # Wide markdown uses up to 120 chars and wraps long source titles.
        self.assertNotIn("\n", "".join(i[1] for i in render_markdown("Слово " * 19, width=140)))
        narrow = "".join(
            i[1]
            for i in render_markdown(
                "Источники\n[1] Очень длинный заголовок источника про концерты и афишу\n", width=32
            )
        )
        self.assertTrue(all(len(ln) <= 32 for ln in narrow.splitlines()))

        # build_system_prompt explains home directory (~) when workspace IS home.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home, work = root / "home", root / "fakehome"
            home.mkdir()
            work.mkdir()
            with (
                isolated_home(home),
                patch("agent.guard.Path.home", return_value=work),
                open_session(_agent_profile(work)) as home_session,
            ):
                self.assertIn("домашний каталог (~)", home_session.system_prompt())


if __name__ == "__main__":
    unittest.main()
