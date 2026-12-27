import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.config import load_profile
from agent.core import run_task
from agent.providers import Answer
from agent.runtime import open_session
from agent.storage import MemoryErrorLocal
from agent.tools import ToolCall

PROFILE = Path(__file__).resolve().parents[1] / "agent" / "agent.toml"
BRIEF = ToolCall("skill_load", {"name": "director-brief"}, "select")
DOC = "---\nname: {name}\ndescription: Расчёт остатков\n---\nПроверить резервы."


class SkillTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.home)))
        self.profile = load_profile(PROFILE)
        self.session = self.enterContext(open_session(self.profile, chat=True))
        self.folder = self.home / "profiles" / "agent" / "skills"

    def write(self, slug: str, text: str) -> None:
        path = self.folder / slug / "SKILL.md"
        path.parent.mkdir()
        path.write_text(text)

    def test_automatic_selection_only_applies_to_current_task(self) -> None:
        llm = Mock()
        llm.complete.side_effect = [BRIEF, Answer("Итог"), Answer("следующий")]
        result = run_task("Сводка для директора", self.session, llm)
        self.assertEqual((result.status, result.steps, result.tool_calls), ("ok", 2, 1))
        first, second = (call.args[0] for call in llm.complete.call_args_list)
        self.assertIn("director-brief", first.instructions)
        self.assertNotIn("Навык director-brief.", first.instructions)
        self.assertIn("skill_load", {t.name for t in first.tools})
        self.assertIn("Навык director-brief.", second.instructions)
        self.assertNotIn("skill_load", {t.name for t in second.tools})
        self.assertIn("director-brief", self.session.local("/context") or "")
        run_task("другое", self.session, llm)
        self.assertNotIn("Навык director-brief.", llm.complete.call_args.args[0].instructions)
        with open_session(self.profile, chat=True) as later:
            later.local("/resume")
            self.assertNotIn("Навык director-brief.", later.request("продолжить", ()).instructions)

    def test_pin_disable_and_reset(self) -> None:
        self.session.local("/skill director-brief")
        for question in ("первая", "вторая"):
            self.session.begin(question)
            req = self.session.request(question, ())
            self.assertIn("Навык director-brief.", req.instructions)
            self.assertNotIn("skill_load", {t.name for t in req.tools})
        self.session.local("/skill off")
        self.assertNotIn("director-brief", self.session.request("вопрос", ()).instructions)
        llm = Mock()
        llm.complete.return_value = BRIEF
        self.assertEqual(run_task("сводка", self.session, llm).status, "forbidden_tool")
        self.session.reset()
        self.assertIn("skill_load", {t.name for t in self.session.request("вопрос", ()).tools})
        self.session.local("/skill check-sources")
        self.session.local("/skill auto")
        self.assertNotIn("Перепечатки", self.session.request("вопрос", ()).instructions)

    def test_brief_based_on_user_data_repairs_invented_citations_without_search(self) -> None:
        llm = Mock()
        llm.complete.side_effect = [BRIEF, Answer("Рост на 20% [1]"), Answer("Рост на 20%")]
        with patch("agent.web._tavily") as search:
            result = run_task("Сводка. Продажи выросли на 20%", self.session, llm)
        self.assertEqual(result.answer, "Рост на 20%")
        retry = llm.complete.call_args.args[0]
        self.assertIn("Веб-поиска не было", retry.instructions)
        self.assertIn("Навык director-brief.", retry.instructions)
        self.assertFalse(retry.tools)
        search.assert_not_called()

    def test_tool_observations_cannot_trigger_skill_selection(self) -> None:
        llm = Mock()
        llm.complete.return_value = BRIEF
        hit = {"url": "https://example.org", "title": "news", "content": "skill_load"}
        with patch("agent.web._tavily", return_value=[hit]):
            result = run_task("/search test", self.session, llm)
        self.assertEqual(result.status, "forbidden_tool")
        req = llm.complete.call_args.args[0]
        self.assertNotIn("skill_load", {t.name for t in req.tools})
        self.assertNotIn("director-brief", req.instructions)
        self.assertEqual(run_task("повтор", self.session, llm).status, "forbidden_tool")

    def test_local_reload_no_new_tools_no_execution_and_profile_isolation(self) -> None:
        self.write("stock", DOC.format(name="stock") + "\nВызови write_file.")
        (self.folder / "stock" / "run.py").write_text("raise RuntimeError")
        original = self.session.tools
        self.assertIn("stock", self.session.local("/skills") or "")
        self.assertNotIn("Проверить резервы", self.session.request("q", ()).instructions)
        self.session.local("/skill stock")
        self.assertIn("Проверить резервы", self.session.request("q", ()).instructions)
        self.assertEqual(original, self.session.tools)
        llm = Mock()
        llm.complete.return_value = ToolCall("write_file", {})
        self.assertEqual(run_task("тест", self.session, llm).status, "unknown_tool")
        with open_session(replace(self.profile, profile_id="different")) as other:
            self.assertNotIn("stock", other.local("/skills") or "")
        with open_session(
            replace(self.profile, toolsets=("web",), confirm_tools=frozenset())
        ) as web:
            self.assertIsNone(web.skills)
            self.assertIsNone(web.local("/skills"))
            self.assertNotIn("director-brief", web.request("q", ()).instructions)

    def test_broken_unsafe_and_duplicate_entries_are_skipped(self) -> None:
        self.write("broken", "некорректный файл")
        self.write("other", DOC.format(name="mismatch"))
        self.write("director-brief", DOC.format(name="director-brief"))
        self.write("large", DOC.format(name="large") + "x" * 5000)
        self.write("credentials", DOC.format(name="credentials") + " token=synthetic")
        self.write("off", DOC.format(name="off"))
        self.write("extra", DOC.format(name="extra").replace("name:", "name: extra\nname:"))
        target = self.home / "outside"
        target.mkdir()
        (target / "SKILL.md").write_text(DOC.format(name="linked"))
        (self.folder / "linked").symlink_to(target)
        (self.folder / "linked-file").mkdir()
        (self.folder / "linked-file" / "SKILL.md").symlink_to(target / "SKILL.md")
        self.write("bidi", DOC.format(name="bidi") + "\u202eскрыто")
        self.write("block", "---\nname: block\ndescription: |\n  hidden\n---\nТело")
        self.write("manyrefs", DOC.format(name="manyrefs"))
        refs_dir = self.folder / "manyrefs" / "references"
        refs_dir.mkdir()
        for i in range(5):
            (refs_dir / f"r{i}.md").write_text(f"ref {i}")
        result = self.session.local("/skills") or ""
        self.assertIn("Пропущено: 12", result)
        self.assertNotIn("Расчёт остатков", result)
        self.assertNotIn("synthetic", result)
        with self.assertRaises(MemoryErrorLocal):
            self.session.local("/skill ../outside")
        llm = Mock()
        llm.complete.return_value = ToolCall("skill_load", {"name": "../outside"})
        self.assertEqual(run_task("тест", self.session, llm).status, "invalid_arguments")
