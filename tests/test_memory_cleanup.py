import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from agent.config import load_profile
from agent.core import run_task
from agent.runtime import open_session
from agent.search import _CACHE, search_files
from agent.storage import isolated_home


class MemoryCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(isolated_home(home))
        self.chat = self.enterContext(open_session(load_profile(), chat=True))
        self.marker = "Орион4829"
        self.chat.local("/remember fact " + self.marker)
        self.chat.remember("Название", self.marker)
        self.assertIn(self.marker, self.chat.local("/recall Орион") or "")

    def test_another_session_refreshes_prompt_before_guard_and_next_turn(self) -> None:
        with open_session(load_profile(), chat=True) as other:
            self.assertIn(self.marker, other.request().instructions)
            self.chat.local("/forget M1")
            other.begin_task("первый ход")
            self.assertNotIn(self.marker, other.request().instructions)
            self.chat.local("/remember fact Новая запись")
            other.begin_task("второй ход")
            self.assertIn("Новая запись", other.request().instructions)
            self.assertTrue(other.guard.session_private)

    def test_unreadable_profile_stops_turn_before_model(self) -> None:
        assert self.chat.memory
        (self.chat.memory.path / "MEMORY.md").write_bytes(b"\xff")
        provider = Mock()
        result = run_task("проверка", self.chat, provider)
        self.assertEqual(result.status, "memory_error")
        provider.complete.assert_not_called()

    def test_approved_forget_cleans_active_archive_prompt_and_cached_index(self) -> None:
        chat = self.chat
        assert chat.memory and chat.archive
        path = chat.archive.path / f"{chat.archive.id}.md"
        chat.memory.question = "Удали название"
        chat.memory.propose(
            {"action": "forget", "entry_id": "M1", "target": "fact", "quote": "Удали название"},
            1,
        )
        chat.local("/accept")
        self.assertNotIn(self.marker, chat.request().instructions)
        self.assertEqual(chat.history_size, 0)
        self.assertFalse(path.exists())
        self.assertNotIn(self.marker, chat.local("/recall Орион") or "")
        self.assertFalse(any(str(path) == row[0] for sig in _CACHE for row in sig[2]))

    def test_approved_edit_keeps_unrelated_turn_and_removes_original_on_restart(self) -> None:
        chat = self.chat
        assert chat.memory
        chat.remember("Привет", "Облако")
        chat.memory.question = "Новое имя Маяк"
        chat.memory.propose(
            {
                "action": "edit",
                "target": "fact",
                "entry_id": "M1",
                "quote": "Новое имя Маяк",
                "summary": "Маяк",
            },
            1,
        )
        chat.local("/accept")
        self.assertEqual(chat.history_size, 1)
        with open_session(load_profile(), chat=True) as fresh:
            self.assertIn("Маяк", fresh.request().instructions)
            self.assertNotIn(self.marker, fresh.local("/recall Орион") or "")
            self.assertIn("Облако", fresh.local("/resume") or "")

    def test_forget_closes_all_cached_versions_only_for_changed_files(self) -> None:
        chat = self.chat
        assert chat.memory and chat.archive
        chat.remember("Другой вопрос", "Другой ответ")
        chat.local("/recall Орион")
        memory_file = chat.memory.path / "MEMORY.md"
        self.assertIn(self.marker, search_files([memory_file], "Орион", 4000))
        topic = chat.memory.notes / "topic.md"
        topic.write_text("Отдельная заметка")
        chat.memory.search({"query": "отдельная"}, 1)
        stale = [
            entry.db
            for sig, entry in _CACHE.items()
            if any(
                Path(row[0]).parent == chat.archive.path or row[0] == str(memory_file)
                for row in sig[2]
            )
        ]
        self.assertEqual(len(stale), 3)
        chat.local("/forget M1")
        for db in stale:
            with self.assertRaises(sqlite3.ProgrammingError):
                db.execute("SELECT 1")
        self.assertTrue(any(row[0] == str(topic) for sig in _CACHE for row in sig[2]))
        self.assertNotIn(self.marker, search_files([memory_file], "Орион", 4000))
        self.assertIn("Другой ответ", chat.local("/recall другой") or "")
        self.assertNotIn(self.marker, chat.local("/recall Орион") or "")
