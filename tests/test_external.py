import os
import shutil
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.config import load_profile
from agent.core import run_task
from agent.demo import DemoProvider
from agent.improve import DEMO_BUNDLE
from agent.runtime import open_session


class ExternalTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.bundle = shutil.copytree(DEMO_BUNDLE, root / "bundle")
        self.host = root / "host"
        self.host.mkdir(mode=0o700)
        self.program = self.host / "guard"
        self.enterContext(
            patch.dict(
                os.environ,
                AGENT_HOME=str(root / "home"),
                AGENT_HOOKS_DIR=str(self.host),
                PARENT_ONLY="marker",
            )
        )
        self.config = self.bundle / "hooks.toml"
        self.config.write_text('[[hooks]]\nname="guard"\nevent="before_tool"\n')

    def install(self, body: str) -> None:
        self.program.write_text(f"#!{sys.executable}\nimport json, sys, os, time\n" + body + "\n")
        self.program.chmod(0o700)

    def test_metadata_only_no_inherited_secrets_and_end_ack(self) -> None:
        self.config.write_text(
            self.config.read_text() + '[[hooks]]\nname="guard"\nevent="on_task_end"\n'
        )
        self.install("""assert "PARENT_ONLY" not in os.environ
row=json.load(sys.stdin)
if row["event"]=="before_tool":
    assert set(row)=={"event","tool","step","tool_calls"}
    assert row["tool"]=="calculate"
    print('{"decision":"allow"}')
else:
    assert row["ok"] and "answer" not in row
    print("{}")""")
        with (
            open_session(load_profile(self.bundle)) as session,
            self.assertNoLogs("agent", "WARNING"),
        ):
            self.assertEqual(run_task("9*8", session, DemoProvider()).answer, "72")

    def test_denial_and_failed_process_never_execute_tool(self) -> None:
        for body, status in [
            ('print(\'{"decision":"deny"}\')', "forbidden_tool"),
            ('print(\'{"decision":"ask"}\')', "forbidden_tool"),
            ('print(\'{"decision":"invalid"}\')', "hook_error"),
            ("print('x'*9000)", "hook_error"),
            ("sys.exit(3)", "hook_error"),
        ]:
            self.install(body)
            with open_session(load_profile(self.bundle)) as session:
                result = run_task("8+7", session, DemoProvider())
                self.assertEqual((result.status, result.tool_calls), (status, 0))

    def test_timeout_and_delegated_calls(self) -> None:
        self.install("time.sleep(5)")
        self.config.write_text(self.config.read_text() + 'timeout_ms=50\ntools=["calculate"]\n')
        with open_session(load_profile(self.bundle)) as session:
            start = time.monotonic()
            result = run_task("/delegate analyst 8+7", session, DemoProvider())
            self.assertEqual(result.status, "hook_error")
            self.assertLess(time.monotonic() - start, 2)

    def test_reject_links_and_untrusted_commands(self) -> None:
        self.install('print(\'{"decision":"allow"}\')')
        hard = self.host / "hard"
        os.link(self.program, hard)
        with self.assertRaises(ValueError), open_session(load_profile(self.bundle)):
            pass
        hard.unlink()
        self.program.unlink()
        (self.host / "guard").symlink_to(sys.executable)
        with self.assertRaises(ValueError), open_session(load_profile(self.bundle)):
            pass
        for name in ("../host/guard", "/bin/sh", "guard --run"):
            self.config.write_text(f'[[hooks]]\nname="{name}"\nevent="before_tool"\n')
            with self.assertRaises(ValueError), open_session(load_profile(self.bundle)):
                pass

    def test_broken_pipe_fast_hook_and_task_deadline_timeout(self) -> None:
        # Hook that exits without reading stdin must not fail with BrokenPipeError.
        self.install('print(\'{"decision":"allow"}\', flush=True); os._exit(0)')
        with open_session(load_profile(self.bundle)) as session:
            self.assertEqual(run_task("2+3", session, DemoProvider()).answer, "5")

        # Expired task budget during hook must report timeout, not hook_error.
        from agent.budget import Budget

        self.install("time.sleep(2)")
        self.config.write_text(self.config.read_text() + "timeout_ms=2000\n")
        with open_session(load_profile(self.bundle)) as session:
            res = run_task(
                "2+3", session, DemoProvider(), budget=Budget(4, 2, time.monotonic() + 0.1)
            )
            self.assertEqual(res.status, "timeout")
