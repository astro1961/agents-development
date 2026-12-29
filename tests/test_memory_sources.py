import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.config import load_profile
from agent.memory import Memory
from agent.runtime import open_session
from agent.storage import MemoryErrorLocal, isolated_home
from agent.web import Source

URL = "https://example.org/releases/plan"
TODAY = date.today().isoformat()


class MemorySourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(isolated_home(Path(self.enterContext(TemporaryDirectory()))))
        self.chat = self.enterContext(open_session(load_profile(), chat=True))
        assert self.chat.memory and self.chat.web
        self.memory: Memory = self.chat.memory
        self.file = self.memory.path / "MEMORY.md"
        self.chat.web.sources["1"] = Source("Не сохранять заголовок", URL)

    def test_verified_citation_survives_restart_without_relying_on_source_numbers(self) -> None:
        self.chat.local("/cite 1 Релиз в мае")
        listing = self.chat.local("/memory") or ""
        self.assertIn(f"Релиз в мае · {URL}", listing)
        self.assertIn("без проверки", listing)
        self.assertNotIn(TODAY, listing)
        self.assertNotIn("Не сохранять заголовок", self.file.read_text())
        self.assertIn(TODAY, self.chat.local("/verify m1") or "")
        with open_session(load_profile()) as later:
            listing = later.local("/memory") or ""
            self.assertIn(f"проверено пользователем {TODAY}", listing)
            prompt = later.request().instructions
            self.assertIn(f"[M1] Релиз в мае · {URL}", prompt)
            self.assertIn(TODAY, prompt)
            self.assertNotIn("<!--", prompt)
            later.local("/edit M1 Релиз в июне")
            updated = later.local("/memory") or ""
            self.assertNotIn(URL, updated)
            self.assertNotIn(TODAY, updated)
            self.assertIn("без проверки", updated)

    def test_legacy_notes_keep_ids_links_and_text_without_rewriting_on_open(self) -> None:
        raw = f"# Факты\n- Альфа\nБета · {URL}\n"
        self.file.write_text(raw)
        listing = self.chat.local("/memory") or ""
        self.assertIn("M1  Альфа · источник не указан", listing)
        self.assertIn(f"M2  Бета · {URL}", listing)
        self.assertNotIn(TODAY, listing)
        self.assertEqual(self.file.read_text(), raw)
        self.chat.local("/verify M1 1")
        self.assertIn(f"Альфа · {URL}", self.chat.local("/memory") or "")
        self.assertIn(f"Бета · {URL}\n", self.file.read_text())
        self.chat.local("/forget M1")
        self.assertNotIn("Альфа", self.file.read_text())
        self.assertNotIn(TODAY, self.file.read_text())

    def test_user_and_accepted_note_keep_distinct_origins_without_storing_quote(self) -> None:
        self.chat.local("/remember user Краткие ответы")
        self.assertIn("U1  Краткие ответы · пользователь", self.chat.local("/memory") or "")
        self.chat.local("/verify U1")
        self.chat.local("/remember user Краткие ответы")
        self.assertIn(TODAY, self.chat.local("/memory") or "")
        self.assertEqual(len(self.memory.entries()), 1)
        self.memory.question = "Конкретная цитата с подробностями"
        self.memory.propose(
            {"target": "fact", "quote": self.memory.question, "summary": "Краткая версия"}, 1
        )
        self.chat.local("/accept")
        self.assertNotIn(self.memory.question, self.file.read_text())
        self.assertIn("Краткая версия · сообщение пользователя", self.chat.local("/memory") or "")
        self.assertNotIn(TODAY, self.file.read_text())

    def test_untrusted_or_missing_reference_does_not_verify(self) -> None:
        self.chat.local("/remember факт")
        before = self.file.read_text()
        assert self.chat.web
        self.chat.web.sources["2"] = Source("bad", "http://localhost/test")
        for cmd in (
            "/verify",
            "/verify M2",
            "/verify M1 2",
            "/verify M1 1 лишнее",
            "/verify M1 999",
            f"/verify M1 {URL}",
            "/cite 2 текст",
        ):
            with self.subTest(cmd=cmd), self.assertRaises(MemoryErrorLocal):
                self.chat.local(cmd)
            self.assertEqual(before, self.file.read_text())

    def test_edit_outside_smith_invalidates_verification_and_stale_writers(self) -> None:
        self.chat.local("/remember Старая версия")
        self.chat.local("/verify M1")
        self.file.write_text(self.file.read_text().replace("Старая", "Новая"))
        with self.assertRaises(MemoryErrorLocal):
            self.chat.local("/verify M1")
        listing = self.chat.local("/memory") or ""
        self.assertIn("Новая версия", listing)
        self.assertNotIn(TODAY, listing)
        self.assertNotIn("<!--", listing)

    def test_empty_legacy_bullet_cannot_be_deleted_by_verification(self) -> None:
        original = "# Факты\n- \n- Текст\n"
        self.file.write_text(original)
        self.chat.local("/memory")
        with self.assertRaises(MemoryErrorLocal):
            self.chat.local("/verify M1")
        self.assertEqual(self.file.read_text(), original)

    def test_pending_forget_does_not_follow_the_user_into_another_chat(self) -> None:
        self.chat.local("/remember Выставка")
        self.chat.remember("Старый чат", "Выставка")
        self.chat.reset()
        self.memory.question = "Удали запись"
        self.memory.propose(
            {"action": "forget", "entry_id": "M1", "target": "fact", "quote": "Удали запись"}, 1
        )
        self.chat.local("/resume")
        self.assertIn("Нет предложения", self.chat.local("/accept") or "")
        self.assertIn("Выставка", self.chat.local("/memory") or "")
        self.assertEqual(self.chat.history_size, 1)

    def test_stale_proposal_cannot_remove_a_newly_verified_note(self) -> None:
        self.chat.local("/remember Версия")
        self.memory.question = "Удали запись"
        self.memory.propose(
            {"action": "forget", "entry_id": "M1", "target": "fact", "quote": "Удали запись"}, 1
        )
        with open_session(load_profile()) as other:
            other.local("/verify M1")
        self.chat.local("/memory")
        with self.assertRaises(MemoryErrorLocal):
            self.chat.local("/accept")
        self.assertIn(TODAY, self.chat.local("/memory") or "")

    def test_metadata_cannot_be_injected_and_limits_are_checked_before_publication(self) -> None:
        with self.assertRaises(MemoryErrorLocal):
            self.chat.local("/remember факт <!--smith:web-->")
        original = "# Факты\n- Текст\n" + "#" * 3960 + "\n"
        self.file.write_text(original)
        self.chat.local("/memory")
        with self.assertRaisesRegex(MemoryErrorLocal, "заполнена"):
            self.chat.local("/verify M1")
        self.assertEqual(self.file.read_text(), original)

    def test_forgotten_citation_removes_fact_from_cached_recall_after_verification(self) -> None:
        self.chat.local("/cite 1 Орион выбран")
        self.chat.local("/verify M1")
        self.chat.remember("План", "Орион выбран")
        self.assertIn("Орион", self.chat.local("/recall Орион") or "")
        self.chat.local("/forget M1")
        self.assertNotIn("Орион", self.chat.local("/recall Орион") or "")
        self.assertNotIn(URL, self.file.read_text())
        self.assertNotIn(TODAY, self.file.read_text())
