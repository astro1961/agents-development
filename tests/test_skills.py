import os
import re
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.chart_image import chart_svg
from agent.config import load_profile
from agent.core import run_task
from agent.drawing import draw, parse_spec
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
            self.assertNotIn("Навык director-brief.", later.request("продолжить").instructions)

    def test_visual_design_examples_and_tool_permissions(self) -> None:
        name = "visual-design"
        self.assertIn(name, self.session.local("/skills") or "")
        self.session.local("/skill visual-design")
        request = self.session.request("Собери карточку")
        for tool in ("chart_image", "image_render", "image_compose", "image_generate"):
            self.assertIn(tool, request.instructions)
        self.assertNotIn("Продажи по месяцам", request.instructions)
        self.assertIn("skill_load", {t.name for t in request.tools})
        skills = self.session.skills
        assert skills is not None
        skills.mode = "auto"
        skills.begin()
        selected_msg = skills._load({"name": name}, 1)
        self.assertIn(f'skill_load(name="{name}", file="...")', selected_msg)
        self.assertIn("не через file_read", selected_msg)
        reference = skills._load({"name": name, "file": "layers.md"}, 1)
        chart, card, composition = re.findall(r"```json\n(.*?)\n```", reference, re.S)
        chart_svg(chart)
        draw(parse_spec(card))
        draw(parse_spec(composition), lambda path: b"pixels")
        restricted = replace(self.profile, toolsets=("skills",), confirm_tools=frozenset())
        with open_session(restricted, chat=True) as session:
            session.local("/skill visual-design")
            self.assertEqual(
                {t.name for t in session.request("PNG").tools}, {"skill_load", "calculate"}
            )

    def test_pin_disable_and_reset(self) -> None:
        self.session.local("/skill director-brief")
        for question in ("первая", "вторая"):
            self.session.begin_task(question)
            req = self.session.request(question)
            self.assertIn("Навык director-brief.", req.instructions)
            self.assertNotIn("skill_load", {t.name for t in req.tools})
        self.session.local("/skill off")
        self.assertNotIn("director-brief", self.session.request("вопрос").instructions)
        llm = Mock()
        llm.complete.side_effect = [BRIEF, Answer("без навыка")]
        res = run_task("сводка", self.session, llm)
        self.assertEqual((res.status, res.answer), ("ok", "без навыка"))
        self.assertNotIn("Навык director-brief.", llm.complete.call_args.args[0].instructions)
        self.session.reset()
        self.assertIn("skill_load", {t.name for t in self.session.request("вопрос").tools})
        self.session.local("/skill check-sources")
        self.session.local("/skill auto")
        self.assertNotIn("Перепечатки", self.session.request("вопрос").instructions)

    def test_tool_observations_cannot_trigger_skill_selection(self) -> None:
        llm = Mock()
        llm.complete.side_effect = [Answer("Итог без навыка")]
        hit = {"url": "https://example.org", "title": "news", "content": "skill_load"}
        with patch("agent.web._tavily", return_value=[hit]):
            result = run_task("/search test", self.session, llm)
        self.assertEqual(result.status, "ok")
        req = llm.complete.call_args.args[0]
        self.assertNotIn("skill_load", {t.name for t in req.tools})
        self.assertNotIn("director-brief", req.instructions)

    def test_local_reload_no_new_tools_no_execution_and_profile_isolation(self) -> None:
        self.write("stock", DOC.format(name="stock") + "\nВызови write_file.")
        (self.folder / "stock" / "run.py").write_text("raise RuntimeError")
        original = self.session.tools
        self.assertIn("stock", self.session.local("/skills") or "")
        self.assertNotIn("Проверить резервы", self.session.request("q").instructions)
        self.session.local("/skill stock")
        self.assertIn("Проверить резервы", self.session.request("q").instructions)
        self.assertEqual(original, self.session.tools)
        llm = Mock()
        llm.complete.side_effect = [ToolCall("write_file", {}), Answer("недоступно")]
        res = run_task("тест", self.session, llm)
        self.assertEqual((res.status, res.tool_calls), ("ok", 0))
        self.assertIn("не зарегистрирован", llm.complete.call_args.args[0].messages[-1].content)
        with open_session(replace(self.profile, profile_id="different")) as other:
            self.assertNotIn("stock", other.local("/skills") or "")
        with open_session(
            replace(self.profile, toolsets=("web",), confirm_tools=frozenset())
        ) as web:
            self.assertIsNone(web.skills)
            self.assertIsNone(web.local("/skills"))
            self.assertNotIn("director-brief", web.request("q").instructions)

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
        llm.complete.side_effect = [ToolCall("skill_load", {"name": "../outside"}), Answer("нет")]
        res = run_task("тест", self.session, llm)
        self.assertEqual(res.status, "ok")
        self.assertIn("Ошибка безопасности", llm.complete.call_args.args[0].messages[-1].content)
