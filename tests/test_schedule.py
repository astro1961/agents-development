"""Boundary and restart checks for the first V3 checklist features."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.chat import _is_sensitive_history_line
from agent.config import load_profile
from agent.runtime import open_session
from agent.storage import MemoryErrorLocal, isolated_home
from agent.tasks import Tasks
from agent.tools import ActionError


class ScheduleTests(unittest.TestCase):
    def setUp(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(isolated_home(home))
        self.profile = load_profile()
        self.key = self.profile.profile_id
        self.tasks = Tasks(self.key)
        self.cmd = self.tasks.command
        self.today = self.enterContext(patch("agent.tasks.date", wraps=date)).today
        self.today.return_value = date(2028, 1, 31)
        self.now = datetime(2028, 1, 31, 9)
        self.cmd("/task add Отчёт !high @2028-01-31 #work")

    def test_monthly_anchor_tool_close_reopen_and_move(self) -> None:
        self.cmd("/task repeat T1 monthly")
        self.cmd("/task remind T1 09:00")
        self.assertIn("T2", self.tasks.tool_update({"task_id": "T1", "status": "done"}, 1))
        self.assertEqual(self.tasks.last_write, ("T1", self.tasks.revision()))
        item = Tasks(self.key).get_item("T2")
        assert item
        self.assertEqual(
            (item.priority, item.tag, item.text, item.due, item.schedule.clock),
            ("high", "work", "Отчёт", "2028-02-29", "09:00"),
        )
        self.assertIn("2028-03-31", self.cmd("/task done T2") or "")
        self.cmd("/task reopen T1")
        self.cmd("/task done T1")
        self.assertEqual(self.tasks.count_open(), (1, 3))
        self.cmd("/task due T3 2028-04-07")
        self.assertIn("2028-05-07", self.cmd("/task done T3") or "")
        self.cmd("/task repeat T4 off")
        self.cmd("/task done T4")
        self.assertEqual(self.tasks.count_open(), (0, 4))
        self.assertIsNone(self.tasks.claim_reminders(datetime(2029, 1, 1)))

    def test_parallel_close_skips_missed_weeks_without_drift(self) -> None:
        self.cmd("/task due T1 2024-01-01")
        self.cmd("/task repeat T1 weekly")
        self.today.return_value = date(2028, 2, 1)
        with ThreadPoolExecutor(2) as pool:
            results = list(
                pool.map(lambda t: t.command("/task done T1"), [self.tasks, Tasks(self.key)])
            )
        self.assertEqual(sum("Следующая" in (text or "") for text in results), 1)
        self.assertEqual(Tasks(self.key).count_open(), (1, 2))
        self.assertIn("2028-02-07", self.cmd("/tasks") or "")
        self.cmd("/task repeat T2 daily")
        self.today.return_value = date(2029, 12, 31)
        self.assertIn("2030-01-01", self.cmd("/task done T2") or "")

    def test_failure_does_not_close_or_lose_schedule(self) -> None:
        self.cmd("/task repeat T1 daily")
        before = self.tasks.file.read_bytes()
        with patch("agent.tasks._MAX_TASKS", 1), self.assertRaises(MemoryErrorLocal):
            self.cmd("/task done T1")
        with patch("agent.tasks.write_md", side_effect=OSError), self.assertRaises(OSError):
            self.cmd("/task done T1")
        self.assertIsInstance(
            self.tasks.tool_update({"task_id": "T1", "due": "none"}, 1), ActionError
        )
        self.assertEqual(self.tasks.file.read_bytes(), before)
        self.cmd("/task due T1 9999-12-31")
        for period in ("daily", "weekly", "monthly"):
            self.cmd("/task repeat T1 " + period)
            before = self.tasks.file.read_bytes()
            with self.assertRaises(MemoryErrorLocal):
                self.cmd("/task done T1")
            self.assertEqual(self.tasks.file.read_bytes(), before)

    def test_only_one_claim_across_threads_restarts_and_clock_changes(self) -> None:
        self.cmd("/task remind T1 09:00")
        revision = self.tasks.revision()
        self.assertIsNone(self.tasks.claim_reminders(self.now - timedelta(seconds=1)))
        with ThreadPoolExecutor(2) as pool:
            results = list(
                pool.map(lambda t: t.claim_reminders(self.now), [self.tasks, Tasks(self.key)])
            )
        self.assertEqual(results.count(None), 1)
        self.assertIn("T1", next(x for x in results if x))
        self.assertEqual(self.tasks.revision(), revision)
        self.assertEqual(S_IMODE(self.tasks.claims_file.stat().st_mode), 0o600)
        self.assertNotIn("Отчёт", self.tasks.claims_file.read_text())
        self.cmd("/task remind T1 09:00")
        self.assertIsNone(Tasks(self.key).claim_reminders(self.now + timedelta(days=1)))
        self.assertIsNone(Tasks("other").claim_reminders(self.now))
        self.cmd("/task due T1 2028-02-01")
        self.assertIsNone(self.tasks.claim_reminders(self.now))
        self.assertTrue(self.tasks.claim_reminders(self.now + timedelta(days=1)))
        self.cmd("/task remind T1 off")
        self.assertIsNone(self.tasks.claim_reminders(self.now + timedelta(days=2)))
        self.cmd("/task remind T1 09:00")
        self.assertTrue(self.tasks.claim_reminders(self.now + timedelta(days=2)))
        self.cmd("/task del T1")
        self.assertIsNone(self.tasks.claim_reminders(self.now + timedelta(days=3)))

    def test_claim_failure_and_damaged_metadata_preserve_files(self) -> None:
        self.cmd("/task remind T1 06:00")
        with patch("agent.tasks.write_md", side_effect=OSError):
            self.assertIsNone(self.tasks.claim_reminders(self.now))
        self.assertTrue(self.tasks.claim_reminders(self.now))
        self.tasks.claims_file.write_text("[{}]")
        self.assertIsNone(self.tasks.claim_reminders(self.now))
        self.assertEqual(self.tasks.claims_file.read_text(), "[{}]")
        original = self.tasks.file.read_text()
        for bad in ("T1 monthly 32 - -", "T9 daily 0 - -", "T1 daily 0 25:00 x", "T1 daily 0 - -"):
            raw = original + "<!-- smith-schedule " + bad + " -->\n"
            self.tasks.file.write_text(raw)
            with self.assertRaises(MemoryErrorLocal):
                self.cmd("/task done T1")
            self.assertEqual(self.tasks.file.read_text(), raw)

    def test_invalid_commands_and_private_local_dispatch(self) -> None:
        self.cmd("/task add Запись")
        before = self.tasks.revision()
        for line in (
            "repeat T1 yearly",
            "remind T1 24:00",
            "remind T1 09:60",
            "due T1 2027-02-29",
            "repeat T2 weekly",
            "remind T2 00:00",
            "repeat T1",
        ):
            with self.assertRaises(MemoryErrorLocal):
                self.cmd("/task " + line)
        self.assertEqual(self.tasks.revision(), before)
        with open_session(self.profile, chat=True) as session:
            for line in (
                "/task due T2 2028-02-01",
                "/task repeat T2 daily",
                "/task remind T2 00:00",
            ):
                self.assertTrue(_is_sensitive_history_line(line))
                self.assertTrue(session.local(line))
            self.assertEqual(session.history_size, 0)
            self.assertNotIn("Отчёт", session.request().instructions)
        self.assertIn("ежедневно", self.cmd("/tasks") or "")
        self.assertNotIn("smith-schedule", self.tasks.tool_list({}, 1))
