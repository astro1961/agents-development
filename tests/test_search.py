import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.config import DEFAULT_PROFILE, load_profile
from agent.memory import Memory
from agent.runtime import open_session
from agent.tools import InvalidArguments


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.home)))
        self.memory = Memory("test")

    def test_prefix_order_neighbours_and_file_boundaries(self) -> None:
        (self.memory.notes / "one.md").write_text(
            "вне-1\nдо-2\nдо-1\nПроект МАЯК отгрузили\nпосле-1\nпосле-2\nвне-2"
        )
        for name in ("two", "three"):
            (self.memory.notes / f"{name}.md").write_text("Маяк — отгрузка")
        result = self.memory.search({"query": "отгруз маяк"}, 1)
        self.assertIn("до-2\nдо-1\nПроект МАЯК отгрузили\nпосле-1\nпосле-2", result)
        self.assertNotIn("вне-", result)
        self.assertIn("two.md · Маяк — отгрузка", result)
        self.assertIn("three.md · Маяк — отгрузка", result)
        self.assertNotIn("Проект", self.memory.search({"query": "маяк OR неизвестно"}, 1))
        (self.memory.notes / "multiline.md").write_text(
            "Проект «Маяк» готовит курс.\nПробное занятие запланировано на пятницу."
        )
        relaxed = self.memory.search({"query": "пробное занятие проект Маяк дата"}, 1)
        self.assertIn("пятницу", relaxed)
        self.assertFalse(list(self.home.rglob("*.db")))

    def test_search_refresh_limit_and_deadline(self) -> None:
        file = self.memory.notes / "one.md"
        file.write_text("Проект Маяк")
        self.assertIn("Маяк", self.memory.search({"query": "маяк"}, 1))
        file.write_text("Другой проект")
        self.assertNotIn("Маяк", self.memory.search({"query": "маяк"}, 1))
        for query in ("", "* )", "a" * 101):
            with self.assertRaises(InvalidArguments):
                self.memory.search({"query": query}, 1)
        with self.assertRaises(TimeoutError):
            self.memory.search({"query": "маяк"}, 0)

    def test_local_recall_does_not_resume_or_send_history(self) -> None:
        profile = load_profile(DEFAULT_PROFILE.with_name("research.toml"))
        with open_session(profile, chat=True) as session:
            session.remember("Договор по Маяку", "Отправили в пятницу")
            session.reset()
            self.assertIn("Отправили в пятницу", session.local("/recall маяк договор") or "")
            self.assertEqual(session.request("next").history, ())
            self.assertNotIn("Маяку", session.request("next").instructions)
            session.local("/private")
            session.remember("Киоск", "Приватная смена")
            self.assertNotIn("Приватная", session.local("/recall киоск") or "")
            self.assertIn("Укажите слова", session.local("/recall *") or "")
        with open_session(profile) as session:
            self.assertIn("пятницу", session.local("/recall договор") or "")
            self.assertIsNone(session.archive)
        with open_session(load_profile()) as session:
            self.assertIn("отключён", session.local("/recall договор") or "")

    def test_or_fallback_no_starvation_diacritics_and_corrupt_file_resilience(self) -> None:
        # 55 short 1-term lines must not starve a 2-term match behind LIMIT 50.
        filler = "\n".join("бюджет" for _ in range(55))
        (self.memory.notes / "filler.md").write_text(filler)
        (self.memory.notes / "target.md").write_text(
            "Длинная строка с деталями: проект и план согласованы на квартал."
        )
        found = self.memory.search({"query": "проект план бюджет срок"}, 2)
        self.assertIn("согласованы", found)

        # Diacritics folded identically to FTS5 unicode61 in relaxed OR fallback.
        (self.memory.notes / "cafe.md").write_text("Встреча в café на проспекте завтра")
        self.assertIn("проспекте", self.memory.search({"query": "cafe проспект среда"}, 2))

        # A directory or oversized/bad-utf8 file must not brick searching other notes.
        (self.memory.notes / "subdir.md").mkdir()
        (self.memory.notes / "broken.md").write_bytes(b"\xff\xfe\x00")
        (self.memory.notes / "huge.md").write_text("x" * 40000)
        self.assertIn("согласованы", self.memory.search({"query": "согласованы"}, 2))

    def test_in_memory_cache_reuses_unchanged_and_invalidates_on_change(self) -> None:
        note = self.memory.notes / "cached.md"
        note.write_text("Проект Кеширование готов")
        self.assertIn("Кеширование", self.memory.search({"query": "кешир"}, 2))
        with patch("agent.search.read_md", side_effect=AssertionError("must hit cache")):
            self.assertIn("Кеширование", self.memory.search({"query": "готов"}, 2))
        # Modifying file content invalidates the cache immediately.
        note.write_text("Новый текст заметок")
        self.assertIn("Новый", self.memory.search({"query": "новый"}, 2))
        self.assertFalse(list(self.home.rglob("*.db")))

    def test_cyrillic_folding_and_russian_inflection_fallback(self) -> None:
        (self.memory.notes / "stand.md").write_text(
            "Тестовый стенд: порт 8080, сборка 42.\nЁлка и гирлянда готовы к празднику."
        )
        (self.memory.notes / "cafe.md").write_text(
            "Встреча команды в café на проспекте назначена на пятницу."
        )
        # Cyrillic й and ё must not be stripped by Latin diacritic folding in OR fallback.
        self.assertIn("8080", self.memory.search({"query": "тестовый стенд вопрос"}, 2))
        self.assertIn("гирлянда", self.memory.search({"query": "ёлка гирлянда среда"}, 2))
        # Inflected Russian queries find base forms via Tier 3 stem fallback.
        self.assertIn(
            "8080",
            self.memory.search({"query": "порт номер сборки тестового стенда"}, 2),
        )
        self.assertIn(
            "пятницу",
            self.memory.search({"query": "день встречи cafe проспект"}, 2),
        )
        # Single-word Russian inflection works without weakening multi-word negatives.
        self.assertIn("8080", self.memory.search({"query": "стенда"}, 2))
        self.assertIn("совпадений нет", self.memory.search({"query": "стенда 99"}, 2))
        self.assertIn("совпадений нет", self.memory.search({"query": "стенда OR неизвестно"}, 2))
