import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.config import Limits, Model, load_profile
from agent.core import run_task
from agent.providers import Answer
from agent.runtime import open_session
from agent.storage import SECRET, has_secret
from agent.tools import ToolCall
from agent.web import Web, public_url

PROFILE = Path(__file__).resolve().parents[1] / "agent" / "agent.toml"


class Guardrails(unittest.TestCase):
    def setUp(self) -> None:
        home = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, AGENT_HOME=home))
        self.session = self.enterContext(open_session(load_profile(PROFILE), chat=True))
        self.root = Path(home) / "profiles" / "agent"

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

    def test_web_search_includes_verified_urls_and_appends_sources_when_needed(self) -> None:
        model = Mock()
        model.complete.side_effect = [
            ToolCall("calculate", {"expression": "200*765"}),
            ToolCall("web_search", {"query": "A"}),
            ToolCall("web_search", {"query": "B"}),
            ToolCall("web_extract", {"source": "1"}),
            Answer("Итог: 153000 [1]."),
        ]
        with patch(
            "agent.web._tavily",
            return_value=[{"url": "https://example.org", "content": "DATA", "raw_content": "RAW"}],
        ):
            result = run_task("вопрос", self.session, model, approve=lambda _: True)
        self.assertEqual(result.status, "ok")
        assert result.answer is not None
        self.assertIn("Источники", result.answer)
        self.assertIn("https://example.org", result.answer)
        # Tool result itself already contains verified URL for streaming answers.
        tool_msgs = [
            m.content for m in model.complete.call_args.args[0].messages if m.role == "tool"
        ]
        self.assertTrue(any("URL: https://example.org" in t for t in tool_msgs))
        self.assertTrue(any("153000" in t for t in tool_msgs))

    def test_secret_regex_has_no_quadratic_redos(self) -> None:
        for sample in (
            ";password:" * 2000 + " x",
            ";token:" * 2000 + " x",
            "-----BEGIN " * 2000,
            "bearer " + "a" * 20000 + " ",
            "123456789:" * 2000 + " x",
            "eyJ" + "a" * 10000 + ".eyJ" + "b" * 10000,
            "AIza" + "!" * 10000,
        ):
            # Measure regex work without charging time spent waiting for CPU on busy runners.
            started = time.thread_time()
            has_secret(sample)
            self.assertLess(time.thread_time() - started, 0.25)

    def test_public_url_blocks_idna_ipv6_embedded_and_mismatched_ports(self) -> None:
        for bad in (
            "http://127.0.0.1。/",
            "http://127.0.0.1．/",
            "http://127.0.0.1｡/",
            "http://169.254.169.254。/",
            "http://①②⑦.0.0.1/",
            "http://foo.local。/",
            "http://foo.home.arpa/",
            "http://[64:ff9b::127.0.0.1]/",
            "http://[::ffff:0:127.0.0.1]/",
            "http://[::127.0.0.1]/",
            "https://example.org:80/",
            "http://example.org:443/",
        ):
            self.assertEqual(public_url(bad), "", bad)
        self.assertEqual(public_url("https://example.org./topic#sec"), "https://example.org/topic")
        self.assertTrue(public_url("https://[2606:4700:4700::1111]/"))

    def test_site_flag_injection_guard(self) -> None:
        web = Web(4000)
        hit = {"url": "https://example.org", "content": "data"}
        with patch("agent.web._tavily", return_value=[hit]) as mocked:
            web.search({"query": "site:--extract.com test"}, 1)
            self.assertEqual(mocked.call_args.kwargs["domain"], "")

    def test_profile_limits_upper_bounds_and_symlink_toml_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Limits(timeout_seconds=10**9)
        with self.assertRaises(ValueError):
            Limits(max_steps=1000)
        with self.assertRaises(ValueError):
            Model(name="test", max_tokens=1_000_000)
        real = self.root / "real.toml"
        real.write_text('instructions = "ok"\ntools = []\n')
        link = self.root / "link.toml"
        link.symlink_to(real)
        with self.assertRaises(ValueError):
            load_profile(link)
