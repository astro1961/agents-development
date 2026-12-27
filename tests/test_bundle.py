import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.config import DEFAULT_PROFILE, load_profile
from agent.core import run_task
from agent.demo import DemoProvider
from agent.runtime import open_session
from agent.tools import ToolCall


class BundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.root / "state")))
        self.bundle = shutil.copytree(
            DEFAULT_PROFILE.parents[1] / "harnesses" / "director", self.root / "clone"
        )

    def test_readonly_bundle_clone_and_working_memory(self) -> None:
        profile = load_profile(self.bundle)
        self.assertIn("помощник директора", profile.instructions)
        self.assertIn("период", profile.instructions)
        (self.bundle / "tool_guidance/search_demo_jobs.md").write_text("token=untrusted")
        with open_session(profile) as session:
            specs = {t.name: t.description for t in session.tools}
            self.assertIn("статьям расходов", specs["get_loss_makers"])
            self.assertNotIn("search_demo_jobs", specs)
            self.assertIn("B02", run_task("убытки за 7 дней", session, DemoProvider()).answer or "")
            session.local("/remember Первая смена")
            search = ToolCall("memory_search", {"query": "освещение"})
            self.assertIn("Ozon", session.resolve(search).execute(search.arguments, 1))
        (self.bundle / "memory/MEMORY.md").write_text("Подмена")
        with open_session(profile) as session:
            self.assertIn("Первая смена", session.local("/memory") or "")
            self.assertNotIn("Подмена", session.local("/memory") or "")
        other = shutil.copytree(self.bundle, self.root / "other")
        with open_session(load_profile(other)) as session:
            self.assertIn("Подмена", session.local("/memory") or "")
            self.assertNotIn("Первая смена", session.local("/memory") or "")
        self.assertFalse((self.bundle / "USER.md").exists())

    def test_frontmatter_and_references_are_inert_until_selected(self) -> None:
        skill = self.bundle / "skills/shop-review/SKILL.md"
        text = skill.read_text().replace("tags:", "version: 1\nallowed-tools: shell\ntags:")
        skill.write_bytes(text.replace("\n", "\r\n").encode())
        with open_session(load_profile(self.bundle)) as session:
            self.assertNotIn("shell", {s.name for s in session.tools})
            self.assertNotIn("оборот нулевой", session.request("q").instructions)
            session.local("/skill shop-review")
            self.assertIn("оборот нулевой", session.request("q").instructions)
            self.assertNotIn("allowed-tools", session.request("q").instructions)
            session.local("/skill off")
            self.assertNotIn("оборот нулевой", session.request("q").instructions)

    def test_missing_system_or_symlink_refused(self) -> None:
        system = self.bundle / "system.md"
        system.rename(self.root / "outside")
        with self.assertRaises(ValueError):
            load_profile(self.bundle)
        system.symlink_to(self.root / "outside")
        with self.assertRaises(ValueError):
            load_profile(self.bundle)

    def test_linked_guidance_directory_refused(self) -> None:
        guidance = self.bundle / "tool_guidance"
        guidance.rename(self.root / "outside")
        guidance.symlink_to(self.root / "outside")
        with self.assertRaises(ValueError), open_session(load_profile(self.bundle)):
            pass
