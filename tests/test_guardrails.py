import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.config import load_profile
from agent.core import run_task
from agent.providers import Answer
from agent.runtime import open_session
from agent.storage import SECRET
from agent.tools import ToolCall
from agent.web import Web, public_url

PROFILE = Path(__file__).resolve().parents[1] / "agent" / "research.toml"


class Guardrails(unittest.TestCase):
    def setUp(self) -> None:
        home = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, AGENT_HOME=home))
        self.session = self.enterContext(open_session(load_profile(PROFILE), chat=True))
        self.root = Path(home) / "profiles" / "research"

    def test_ordinary_words_in_archive_memory_and_skills(self) -> None:
        self.session.remember("Что такое токен?", "Token, пароль, API key и secret.")
        self.session.remember("Токен: единица текста в LLM", "Bearer authentication")
        self.session.remember("Токен: слово", "Токен: 1 единица текста. Bearer is a scheme.")
        self.session.remember("Следующая реплика", "Архив остаётся активным")
        self.assertTrue(self.session.archive and self.session.archive.enabled)
        self.session.local("/resume")
        self.assertEqual(self.session.history_size, 4)
        self.session.local("/remember Напомни сменить пароль")
        self.assertIn("сменить пароль", self.session.local("/memory") or "")
        path = self.root / "skills" / "usage"
        path.mkdir()
        (path / "SKILL.md").write_text(
            "---\nname: usage\ndescription: Bearer authentication\n---\nТокен"
        )
        self.assertIn("usage", self.session.local("/skills") or "")

    def test_credential_signatures(self) -> None:
        for sample in (
            "токен: sample",
            '"password": "sample"',
            "Bearer abcde",
            "secret = test",
            "NVIDIA_API_KEY=sample",
            "пароль: пример",
            "Authorization: Bearer authentication",
            "Токен: test_42 передать",
            "api-key: abc",
            "access_token=value",
            "nvapi-synthetic",
            "tvly-synthetic",
            "sk-synthetic",
            "-----BEGIN RSA PRIVATE KEY-----",
        ):
            with self.subTest(sample=sample):
                self.assertRegex(sample, SECRET)
        for sample in ("token", "токен", "пароль", "api_key =", "ключ API", "Bearer"):
            self.assertNotRegex(sample, SECRET)

    def test_addresses(self) -> None:
        for addr in (
            "[::ffff:127.0.0.1]",
            "[::ffff:10.1.1.1]",
            "[::1]",
            "127.1",
            "0x7f.0.0.1",
            "127.0.0.1",
            "10.0.0.1",
            "foo.local",
            "127%2e0.0.1",
        ):
            self.assertFalse(public_url(f"http://{addr}/"), addr)
        self.assertTrue(public_url("https://1.1.1.1/"))
        self.assertTrue(public_url("https://example.org/manual"))

    def test_code_and_url_are_not_invented_citations(self) -> None:
        web = Web(4000)
        plain = "Пример items[0] и `x = [1]` из https://example.org"
        self.assertEqual(web.answer(plain), plain)
        self.assertIsNone(web.answer("Неподтверждённый факт [1]"))
        hit = {"url": "https://example.org", "content": "data"}
        with patch("agent.web._tavily", return_value=[hit]):
            web.search({"query": "test"}, 1)
        code = "items[0] и `[9]`\n```py\nx = [7]\n```\nПример [1]"
        self.assertIn("Источники", web.answer(code) or "")
        self.assertIsNone(web.answer("items[1]"))
        self.assertIsNone(web.answer("Факт [2]"))
        self.assertIsNone(web.answer("https://example.org [1]"))

    def test_extract_accepts_only_equivalent_page(self) -> None:
        for target, ok in (
            ("https://www.example.org/topic/?a=1#ref", True),
            ("https://example.org/topic?a=1", True),
            ("https://example.org.evil.org/topic?a=1", False),
            ("https://example.org/other?a=1", False),
            ("https://example.org/topic?a=2", False),
            ("http://[::ffff:127.0.0.1]/topic?a=1", False),
        ):
            web = Web(4000)
            original = "http://example.org/topic?a=1"
            web.begin(original)
            with patch("agent.web._tavily", return_value=[{"url": target, "raw_content": "BODY"}]):
                self.assertEqual("BODY" in web.extract({"source": original}, 1), ok, target)
            if ok:
                self.assertIn(public_url(target), web.links())

    def test_only_web_and_verified_calculations_in_synthesis(self) -> None:
        model = Mock()
        model.complete.side_effect = [
            ToolCall("skill_load", {"name": "check-sources"}),
            ToolCall("calculate", {"expression": "200*765"}),
            ToolCall("web_search", {"query": "A"}),
            ToolCall("web_search", {"query": "B"}),
            ToolCall("web_extract", {"source": "1"}),
            Answer("Ответ [1]"),
        ]
        with patch(
            "agent.web._tavily",
            return_value=[{"url": "https://example.org", "content": "DATA", "raw_content": "RAW"}],
        ):
            result = run_task("вопрос", self.session, model, approve=lambda _: True)
        self.assertEqual(result.status, "ok")
        final = model.complete.call_args.args[0]
        self.assertTrue(final.final_only)
        self.assertIn("DATA", final.question)
        self.assertIn("153000", final.question)
        self.assertIn("Проверенные вычисления", final.question)
        self.assertNotIn("Навык подключён", final.question)
