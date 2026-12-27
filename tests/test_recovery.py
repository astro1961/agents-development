import io
import os
import unittest
from contextlib import chdir, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.cli import main
from agent.config import demo_profile
from agent.core import run_task
from agent.demo import DemoProvider
from agent.harness import Session
from agent.providers import Answer
from agent.recovery import Recovery
from agent.runtime import open_session
from agent.storage import MemoryErrorLocal
from agent.tools import ToolCall


class RecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(chdir(self.root))
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.root)))
        self.profile = replace(demo_profile(), sessions=True)

    def chat(self) -> tuple[Session, Recovery]:
        session = self.enterContext(open_session(self.profile, chat=True))
        assert session.archive
        recovery = Recovery(session.archive, self.profile)
        session.hooks.entries += (recovery,)
        return session, recovery

    def test_resume_calculation_once_in_original_dialogue(self) -> None:
        chat, first = self.chat()
        chat.remember("ранее", "вводные")
        remote = Mock()
        remote.complete.side_effect = [ToolCall("calculate", {"expression": "27*8"}), TimeoutError]
        self.assertEqual(run_task("подсчитай", chat, remote).status, "timeout")
        (path,) = first.root.glob("*/task.json")
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        ident = path.parent.name
        self.assertIn(ident, first.listing())
        self.assertNotIn("подсчитай", first.listing())
        other, pending = self.chat()
        with self.assertRaises(MemoryErrorLocal):
            pending.restore(ident)
        other.local("/resume")
        question = pending.restore(ident)
        self.assertNotIn(ident, first.listing())
        with self.assertRaises(MemoryErrorLocal):
            first.restore(ident)
        result = run_task(question, other, DemoProvider())
        self.assertEqual((result.answer, result.steps, result.tool_calls), ("216", 1, 0))
        self.assertEqual(other.history_size, 2)
        self.assertFalse(path.exists())
        with self.assertRaises(MemoryErrorLocal):
            first.restore(ident)

    def test_no_private_commands_secrets_or_unrelated_actions(self) -> None:
        chat, pending = self.chat()
        remote = Mock()
        remote.complete.side_effect = [
            TimeoutError,
            TimeoutError,
            ToolCall("search_demo_jobs", {"query": "Python"}),
            TimeoutError,
            KeyboardInterrupt,
        ]
        for line in ("/test", "password=sample", "работа", "/private"):
            if line == "/private":
                chat.local(line)
            run_task("приватное" if line == "/private" else line, chat, remote)
        self.assertFalse(list(pending.root.iterdir()))

    def test_stale_version_rejected_and_discarded(self) -> None:
        chat, pending = self.chat()
        chat.remember("1", "2")
        remote = Mock()
        remote.complete.side_effect = KeyboardInterrupt
        run_task("вопрос", chat, remote)
        ident = pending.listing().split()[0]
        run_task("3+4", chat, DemoProvider())
        for key in (ident, "../escape"):
            with self.assertRaises(MemoryErrorLocal):
                pending.restore(key)
        pending.restore(ident, discard=True)
        self.assertFalse(list(pending.root.iterdir()))

    def test_cli_resume_after_restart(self) -> None:
        profile = self.root / "chat.toml"
        profile.write_text(
            'sessions = true\ninstructions = "test"\ntools = ["calculate"]\n[limits]\n'
        )
        args = ["chat", "--profile", str(profile), "--recover"]
        with (
            patch("builtins.input", side_effect=["13+3", "/exit"]),
            patch.object(DemoProvider, "complete", side_effect=TimeoutError),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(args), 0)
        (file,) = self.root.glob("profiles/*/pending/*/task.json")
        with (
            patch(
                "builtins.input", side_effect=["/pending", "/continue " + file.parent.name, "/exit"]
            ),
            patch.object(DemoProvider, "complete", return_value=Answer("Продолжено")) as complete,
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(main(args), 0)
        self.assertIn("Продолжено", output.getvalue())
        self.assertEqual(complete.call_args.args[0].question, "13+3")
        self.assertFalse(file.exists())

    def test_resume_respects_max_tool_calls_and_survives_archive_conflict(self) -> None:
        # 1. Restored calculations count toward max_tool_calls so resume stops cleanly.
        chat, first = self.chat()
        remote = Mock()
        remote.complete.side_effect = [
            ToolCall("calculate", {"expression": "1+1"}),
            ToolCall("calculate", {"expression": "2+2"}),
            TimeoutError,
        ]
        self.assertEqual(run_task("посчитай", chat, remote).status, "timeout")
        ident = first.listing().split()[0]
        other, pending = self.chat()
        question = pending.restore(ident)
        more = Mock()
        more.complete.side_effect = [
            ToolCall("calculate", {"expression": "3+3"}),
            Answer("готово"),
        ]
        result = run_task(question, other, more)
        self.assertEqual((result.status, result.answer, result.tool_calls), ("ok", "готово", 0))

        # 2. Archive conflict during before_model discards checkpoint without hook_error.
        chat2, rec2 = self.chat()
        chat2.remember("первый", "ответ")
        assert chat2.archive and chat2.archive.id
        (chat2.archive.path / f"{chat2.archive.id}.md").write_text("# Диалог\n\nизменено\n")
        res = run_task("2+2", chat2, DemoProvider())
        self.assertEqual((res.status, res.answer), ("ok", "4"))
