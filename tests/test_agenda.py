import io
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.chat import _ChatApp, _is_sensitive_history_line
from agent.cli import execute
from agent.config import load_profile
from agent.runtime import open_session
from agent.storage import MemoryErrorLocal, isolated_home
from agent.tasks import Tasks
from agent.tools import InvalidArguments

NOW = datetime(2026, 12, 31, 9)


class AgendaTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(isolated_home(root))
        self.profile = replace(
            load_profile(),
            toolsets=("tasks",),
            tools=frozenset(),
            confirm_tools=frozenset(),
            sessions=False,
        )
        self.tasks = Tasks(self.profile.profile_id)
        self.state = self.tasks.path / "agenda.json"
        clock = self.enterContext(patch("agent.tasks.date", wraps=date))
        clock.today.return_value = NOW.date()

    def test_agenda_filters_before_rendering_long_lists(self) -> None:
        for i in range(1, 121):
            days = 28 + i if i < 118 else 119 - i
            self.tasks.add_item(
                f"Контрольная задача номер {i} по проекту на следующий период",
                due=(NOW.date() + timedelta(days=days)).isoformat(),
                priority="high" if i < 118 else "low",
                tag="work",
                for_tool=False,
            )
        revision = self.tasks.revision()
        with open_session(self.profile) as session:
            self.assertGreater(len(session.local("/tasks") or ""), 8000)
            report = session.local("/agenda") or ""
            self.assertEqual(session.history_size, 0)
        tool = Tasks(self.profile.profile_id, 8000)
        result = tool.tool_list({}, 1)
        self.assertLessEqual(len(result), 8000)
        self.assertIn("[обрезано]", result)
        for span, ident in (("overdue", "T120"), ("today", "T119"), ("week", "T118")):
            self.assertIn(ident, result)
            filtered = tool.tool_list({"due": span, "tag": "work", "priority": "low"}, 1)
            self.assertIn(ident, filtered)
            self.assertEqual(filtered.count("Контрольная задача"), 1)
            self.assertIn(ident, tool.command("/tasks " + span) or "")
            self.assertNotIn(ident, tool.tool_list({"due": span, "priority": "high"}, 1))
        self.assertLess(result.index("T120"), result.index("T119"))
        self.assertLess(result.index("T119"), result.index("T118"))
        self.assertEqual(report.count("Контрольная задача"), 3)
        self.assertLess(report.index("Просрочено"), report.index("T120"))
        self.assertLess(report.index("T120"), report.index("Сегодня"))
        self.assertLess(report.index("Сегодня"), report.index("T119"))
        self.assertLess(report.index("T119"), report.index("Ближайшие 7 дней"))
        self.assertLess(report.index("Ближайшие 7 дней"), report.index("T118"))
        self.assertEqual(self.tasks.revision(), revision)
        self.assertFalse(self.state.exists())

    def test_list_ambiguous_dates_day_seven_and_invalid_ids(self) -> None:
        self.tasks.file.write_text("# Задачи\n- [ ] T1 [low] [due:2026-02-30] ошибка\n")
        self.tasks.command("/task add граница @2027-01-07")
        self.tasks.command("/task add позже @2027-01-08")
        self.tasks.command("/task add сегодня @2026-12-31")
        self.tasks.command("/task done T4")
        self.assertEqual(self.tasks.listing(due="week")[0], 1)
        self.assertIn("граница", self.tasks.tool_list({"due": "week"}, 1))
        self.assertNotIn("позже", self.tasks.tool_list({"due": "week"}, 1))
        self.assertNotIn("сегодня", self.tasks.tool_list({"due": "today"}, 1))
        self.assertIn("сегодня", self.tasks.tool_list({"due": "today", "status": "done"}, 1))
        with self.assertRaises(InvalidArguments):
            self.tasks.tool_list({"due": "month"}, 1)
        with self.assertRaises(MemoryErrorLocal):
            self.tasks.command("/task done T" + "9" * 5000)
        for line in ("<!-- next_id: " + "1" * 5000 + " -->", "- [ ] T" + "1" * 5000 + " [low] тут"):
            self.tasks.file.write_text(line)
            with self.assertRaises(MemoryErrorLocal):
                self.tasks.command("/task add тест")
            self.assertEqual(self.tasks.file.read_text(), line)

    def test_dates_priorities_and_manual_markdown(self) -> None:
        self.assertIn("Нет", self.tasks.command("/agenda") or "")
        for line in (
            "Граница @2027-01-07 !high",
            "Позже @2027-01-08",
            "Завтра @2027-01-01 !low",
            "Без срока",
            "Закрыто @2026-12-31",
            "Срочно @2027-01-01 !high",
            "После @2027-01-01 !high",
        ):
            self.tasks.command("/task add " + line)
        self.tasks.command("/task done T5")
        with self.tasks.file.open("a") as f:
            f.write("- [ ] T8 [high] [due:2026-02-30] Неверный срок\n")
        report = self.tasks.command("/agenda") or ""
        self.assertIn("2026-12-31", report)
        self.assertLess(report.index("Срочно"), report.index("После"))
        self.assertLess(report.index("После"), report.index("Завтра"))
        self.assertLess(report.index("Завтра"), report.index("Граница"))
        for title in ("Без срока", "Позже", "Закрыто", "Неверный срок"):
            self.assertNotIn(title, report)
        self.assertIn("tasks.md", report)

    def test_daily_claim_survives_restart_rescheduling_and_profile_changes(self) -> None:
        self.assertIsNone(self.tasks.startup_agenda(NOW))
        self.assertFalse(self.state.exists())
        self.tasks.command("/task add Личное @2026-12-31")
        self.assertIn("09:00", self.tasks.command("/agenda on 09:00") or "")
        self.assertEqual(S_IMODE(self.state.stat().st_mode), 0o600)
        self.assertIsNone(self.tasks.startup_agenda(NOW - timedelta(seconds=1)))
        self.assertIn("Личное", self.tasks.command("/agenda") or "")
        other = Tasks("other")
        self.assertIsNone(other.startup_agenda(NOW))
        self.assertNotIn("Личное", other.command("/agenda") or "")
        reopened = Tasks(self.profile.profile_id)
        with ThreadPoolExecutor(2) as pool:
            notices = list(pool.map(lambda t: t.startup_agenda(NOW), [self.tasks, reopened]))
        self.assertEqual(notices.count(None), 1)
        notice = next(text for text in notices if text)
        self.assertIn("Сегодня (1)", notice)
        self.assertIn("/agenda", notice)
        self.assertNotIn("Личное", notice + self.state.read_text())
        self.tasks.command("/agenda off")
        self.tasks.command("/agenda on 08:00")
        self.assertIsNone(reopened.startup_agenda(NOW))
        self.assertIn("Просрочено (1)", reopened.startup_agenda(NOW + timedelta(days=1)) or "")
        self.tasks.command("/agenda off")
        self.assertIsNone(reopened.startup_agenda(NOW + timedelta(days=2)))

    def test_invalid_schedule_commands_do_not_change_preferences(self) -> None:
        self.tasks.command("/agenda on 23:59")
        before = self.state.read_bytes()
        for arg in ("on", "on 9:00", "on 24:00", "on 00:60", "off 12:00", "on 10:00 x", "now"):
            with self.subTest(arg=arg), self.assertRaises(MemoryErrorLocal):
                self.tasks.command("/agenda " + arg)
        self.assertEqual(self.state.read_bytes(), before)

    def test_cli_never_needs_the_provider_or_consumes_the_notice(self) -> None:
        self.tasks.command("/task add Личное @2026-12-31")
        with patch("agent.cli.provider_for") as provider:
            for cmd in ("/agenda on 00:00", "/agenda", "/agenda off"):
                self.assertTrue(_is_sensitive_history_line(cmd))
                result = execute(["--json", cmd], default_cloud=True)
                self.assertEqual((result.status, result.steps, result.tool_calls), ("ok", 0, 0))
                if cmd == "/agenda":
                    self.assertIn("Личное", result.answer or "")
                    self.assertIsNotNone(self.tasks.startup_agenda(NOW))
            self.assertEqual(execute(["--demo", "/agenda"]).status, "command_error")
            provider.assert_not_called()

    def test_unreadable_schedule_does_not_hide_tasks_or_write_through_links(self) -> None:
        self.tasks.command("/task add Личное @2026-12-31")
        revision = self.tasks.revision()
        self.state.symlink_to(self.tasks.file)
        with self.assertLogs("agent", level="WARNING") as logs:
            self.assertIsNone(self.tasks.startup_agenda(NOW))
            self.assertIn("Личное", self.tasks.command("/agenda") or "")
        self.assertNotIn("Личное", str(logs.output))
        with self.assertRaises(MemoryErrorLocal):
            self.tasks.command("/agenda on 08:00")
        self.assertTrue(self.state.is_symlink())
        self.assertEqual(self.tasks.revision(), revision)

    def test_invalid_state_and_failed_save_do_not_claim_the_day(self) -> None:
        self.state.write_text('{"time": "08:00", "last_shown": "2026-02-30"}')
        with self.assertLogs("agent", level="WARNING"):
            self.assertIsNone(self.tasks.startup_agenda(NOW))
            self.tasks.command("/agenda on 09:00")
        with patch("agent.tasks.write_md", side_effect=OSError), self.assertLogs("agent"):
            self.assertIsNone(self.tasks.startup_agenda(NOW))
        self.assertIsNotNone(self.tasks.startup_agenda(NOW))
        self.assertIsNone(self.tasks.startup_agenda(NOW))

    def test_only_interactive_chat_claims_notice(self) -> None:
        def banner(*, tty: bool, demo: bool = False, enabled: bool = True) -> str:
            profile = self.profile if enabled else replace(self.profile, toolsets=())
            with open_session(profile, chat=True) as session, redirect_stdout(io.StringIO()) as out:
                app = _ChatApp(session, {}, demo=demo)
                app.tty = tty
                self.assertEqual("/agenda" in app.commands, enabled)
                app._print_banner()
                self.assertEqual(session.history_size, 0)
                return out.getvalue()

        self.tasks.command("/agenda on 00:00")
        self.tasks.command("/task add напоминание @2000-01-01")
        self.tasks.command("/task remind T1 00:00")
        self.assertNotIn("Сводка", banner(tty=False))
        self.assertNotIn("Сводка", banner(tty=True, demo=True))
        self.assertNotIn("Сводка", banner(tty=True, enabled=False))
        first = banner(tty=True)
        self.assertIn("Сводка", first)
        self.assertIn("Напоминания", first)
        second = banner(tty=True)
        self.assertNotIn("Сводка", second)
        self.assertNotIn("Напоминания", second)
