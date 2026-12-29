import io
import os
import unittest
from contextlib import chdir, redirect_stdout
from dataclasses import replace
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.cli import main
from agent.config import Limits, demo_profile, load_profile
from agent.conversation import Transcript
from agent.core import run_task
from agent.harness import Session
from agent.observability import LOG_PATH
from agent.providers import Answer, Message, Request
from agent.runtime import open_session
from agent.storage import MemoryErrorLocal
from agent.tools import ToolCall

PROFILE = Path(__file__).resolve().parents[1] / "agent" / "agent.toml"


class ConversationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(chdir(self.home))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.home)))
        self.profile = load_profile(PROFILE)
        self.path = self.home / "profiles" / "agent" / "sessions"

    def chat(self) -> Session:
        return self.enterContext(open_session(self.profile, chat=True))

    def test_oversize_compaction_keeps_whole_turns(self) -> None:
        session = self.chat()
        for q in ("a" * 6401, "b" * 6301, "third_marker", "latest"):
            session.transcript.add_pair(q, "ok")
        self.assertEqual(session.history_size, 4)
        self.assertEqual(session.compact_source(), "")
        session.local("/compact")
        self.assertIn("third_marker", "\n".join(session.transcript.notes))
        self.assertEqual(session.transcript.messages[0].content, "latest")

    def test_complete_pairs_round_trip_no_tool_replay(self) -> None:
        session = self.chat()
        question = "Тема\n\n## Ответ\n\nПример"
        answer = "Итог\n\n## Вопрос\n\nстрока\n\nИсточники\n[1] https://example.org"
        session.remember(question, answer)
        (path,) = self.path.glob("*.md")
        self.assertEqual(S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(S_IMODE(self.path.stat().st_mode), 0o700)
        self.assertIn(path.stem, session.local("/sessions") or "")
        new = self.chat()
        self.assertEqual(new.history_size, 0)
        self.assertIn(answer, new.local("/resume " + path.stem) or "")
        msgs = new.request("дальше").messages
        self.assertEqual(msgs[0].content, question)
        self.assertIn("Итог", msgs[1].content)
        self.assertNotIn("example.org", new.local("/sources") or "")
        new.remember("ещё", "второй")
        self.assertEqual(len(list(self.path.glob("*.md"))), 1)
        session.local("/resume")
        self.assertEqual(session.history_size, 2)

    def test_no_automatic_restore_or_one_shot_archive(self) -> None:
        with open_session(self.profile) as once:
            once.remember("ввод", "ответ")
            self.assertIsNone(once.archive)
            self.assertFalse(self.path.exists())
        self.chat().remember("скрытый вопрос", "ответ")
        with open_session(replace(self.profile, profile_id="other"), chat=True) as other:
            self.assertNotIn("скрытый", other.local("/sessions") or "")
            with self.assertRaises(MemoryErrorLocal):
                other.local("/resume")
        with open_session(demo_profile(), chat=True) as demo:
            self.assertIsNone(demo.archive)
            self.assertIsNone(demo.local("/compact"))

    def test_compaction_and_reset(self) -> None:
        session = self.chat()
        limit = session.profile.limits.history_turns
        for i in range(limit + 3):
            session.remember(f"маркер {i}", "вводная. " * 60 + "Решили выбрать пятницу.")
        request = session.request("далее")
        self.assertEqual(session.history_size, limit)
        self.assertIn("маркер 0", request.messages[1].content)
        self.assertIn("Решили выбрать пятницу.", request.messages[1].content)
        self.assertNotIn("маркер", request.instructions)
        self.assertIn("сжато пар: 3", session.local("/context") or "")
        session.local("/compact")
        self.assertEqual(session.history_size, 1)
        fresh = self.chat()
        fresh.local("/resume last")
        self.assertEqual(fresh.request("далее").messages, session.request("далее").messages)
        fresh.reset()
        self.assertEqual(len(fresh.request("далее").messages), 1)
        fresh.remember("другой", "разговор")
        self.assertEqual(len(list(self.path.glob("*.md"))), 2)

    def test_char_budget_even_for_single_large_turn(self) -> None:
        history = Transcript(Limits(history_chars=512))
        for n in range(30):
            history.add_pair("огромный" * n * 4, "ответ" * (n + 1) * 50)
            self.assertLessEqual(history.size(), 512)
        self.assertGreater(history.compacted, 0)
        self.assertTrue(history.to_messages()[-1].content)
        with self.assertRaises(ValueError):
            Limits(history_chars=100)
        disabled = Transcript(Limits(history_turns=0, history_chars=512))
        disabled.add_pair("вопрос", "ответ")
        self.assertEqual(disabled.to_messages(), ())
        from agent.conversation import _clip

        self.assertEqual(_clip("длинный текст", 0), "")
        self.assertEqual(_clip("длинный текст", 1), "…")

    def test_multi_read_turn_and_oversized_arguments_obey_history_limit(self) -> None:
        history = Transcript(Limits(history_chars=48000))
        history.append(Message("user", "проверь файлы"))
        for i in range(7):
            cid = str(i)
            call = ToolCall("file_read", {"path": f"{i}.md"}, cid)
            history.append(Message("assistant", tool_calls=(call,)))
            history.append(
                Message(
                    "tool", "начало" + "x" * 7900 + "итог", tool_call_id=cid, tool_name=call.name
                )
            )
        history.append(Message("assistant", "готово"))
        history.trim_to_limits()
        self.assertLessEqual(history.size(), 48000)
        self.assertIn("начало", history.messages[2].content)
        self.assertIn("итог", history.messages[2].content)
        self.assertEqual(len(history.messages), 16)
        self.assertEqual(history.messages[-1].content, "готово")
        _, cost = Request("", history.to_messages()).fit_context(48000)
        self.assertEqual(cost, history.size())
        history = Transcript(Limits(history_chars=512))
        history.append(Message("user", "вопрос"))
        big = ToolCall("file_write", {"content": "z" * 600}, "a")
        small = ToolCall("file_read", {"path": "doc"}, "b")
        history.append(Message("assistant", tool_calls=(big, small)))
        for cid in ("a", "b"):
            history.append(Message("tool", "ok", tool_call_id=cid))
        history.append(Message("assistant", "ответ"))
        history.trim_to_limits()
        self.assertLessEqual(history.size(), 512)
        self.assertEqual([m.content for m in history.messages], ["вопрос", "ответ"])
        history.append(Message("user", "x" * 700))
        history.trim_to_limits()
        self.assertLessEqual(history.size(), 512)
        self.assertEqual(history.messages[-1].role, "user")

    def test_crlf_and_cr_preserve_archive_and_empty_compact_noop(self) -> None:
        session = self.chat()
        assert session.archive
        session.archive.save(None)
        self.assertEqual(session.archive.id, "")
        session.remember("строка1\r\nстрока2\rстрока3", "ответ1\r\nответ2")
        session.remember("второй ход", "второй ответ")
        self.assertTrue(session.archive.enabled)
        reopened = self.chat()
        reopened.local("/resume")
        self.assertEqual(reopened.history_size, 2)
        self.assertEqual(reopened.request("next").messages[0].content, "строка1\nстрока2\nстрока3")
        # Stat-cached revision matches without re-reading disk and detects external edits.
        assert reopened.archive
        rev1 = reopened.archive.revision
        with patch("agent.conversation._read_raw", side_effect=AssertionError("must hit stat")):
            self.assertEqual(reopened.archive.revision, rev1)
        (reopened.archive.path / f"{reopened.archive.id}.md").write_text("# Диалог\n\nизменено\n")
        with self.assertRaises(MemoryErrorLocal):
            _ = reopened.archive.revision

    def test_failed_task_commands_and_private_mode_do_not_save(self) -> None:
        session = self.chat()
        session.local("/remember контрольный факт")
        provider = Mock()
        provider.complete.return_value = Answer("")
        self.assertEqual(run_task("неудача", session, provider).status, "invalid_response")
        session.local("/private")
        session.remember("личное", "ответ")
        session.local("/forget M1")
        session.remember("второй", "ответ")
        self.assertFalse(list(self.path.iterdir()))
        session.reset()
        session.remember("открытое", "ответ")
        (path,) = self.path.iterdir()
        self.assertNotIn("личное", path.read_text())
        session.local("/resume")
        self.assertEqual(session.history_size, 1)

    def test_conflict_and_sensitive_text_do_not_overwrite(self) -> None:
        first = self.chat()
        first.remember("первый", "ответ")
        (path,) = self.path.iterdir()
        second = self.chat()
        second.local("/resume")
        first.remember("новый", "ответ")
        second.remember("конфликт", "ответ")
        self.assertIn("новый", path.read_text())
        self.assertNotIn("конфликт", path.read_text())
        self.assertIn("без записи", second.local("/context") or "")
        first.remember("token=synthetic_marker", "ответ")
        first.remember("после", "ответ")
        self.assertNotIn("synthetic_marker", path.read_text())
        self.assertNotIn("после", path.read_text())

    def test_invalid_id_file_and_symlink_do_not_replace_context(self) -> None:
        session = self.chat()
        session.remember("текущий", "ответ")
        invalid = self.path / "20260101-000000-aaaaaaaa.md"
        invalid.write_text("повреждено")
        for name in (invalid.stem, "../other", "missing"):
            with self.assertRaises(MemoryErrorLocal):
                session.local("/resume " + name)
        link = self.path / "20260101-000000-bbbbbbbb.md"
        link.symlink_to(invalid)
        with self.assertRaises(MemoryErrorLocal):
            session.local("/resume " + link.stem)
        self.assertEqual(session.request("дальше").messages[0].content, "текущий")

    def test_chat_reopen_local_only_and_disk_error(self) -> None:
        out = io.StringIO()
        llm = Mock()
        llm.complete.return_value = Answer("контрольный ответ")
        with (
            patch("agent.chat.api_key", return_value="placeholder"),
            patch("agent.chat.NVIDIAProvider", return_value=llm),
            redirect_stdout(out),
        ):
            for commands in ("контрольный вопрос\n/exit\n", "/sessions\n/resume\n/stats\n/exit\n"):
                with patch("sys.stdin", io.StringIO(commands)):
                    self.assertEqual(main(["chat", "--profile", str(PROFILE)]), 0)
            llm.complete.assert_called_once()
            self.assertIn("Восстановлен диалог", out.getvalue())
            self.assertIn("Запросов: 0", out.getvalue())
            with (
                patch("sys.stdin", io.StringIO("проверка\n/exit\n")),
                patch("agent.conversation.write_md", side_effect=OSError("личные данные")),
            ):
                self.assertEqual(main(["chat", "--profile", str(PROFILE)]), 0)
        self.assertIn("Изменения не сохранены", out.getvalue())
        self.assertIn("контрольный ответ", out.getvalue())
        self.assertNotIn("личные данные", out.getvalue())
        self.assertNotIn("контрольный", LOG_PATH.read_text())
