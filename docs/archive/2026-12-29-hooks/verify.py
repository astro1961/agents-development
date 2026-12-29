"""Check the optional patch on temporary copies of the four installed scripts."""

import fcntl
import json
import os
import runpy
import shutil
import stat
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

HOOKS = Path(".agents/hooks")
REPORT = Path(".local/bin/osc7577-report")
SCRIPTS = [
    HOOKS / "agent-log.py",
    HOOKS / "governance_lib.py",
    HOOKS / "project-bootstrap.py",
    REPORT,
]


class HookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.home = self.root / "home"
        self.home.mkdir()
        for rel in SCRIPTS:
            dest = self.home / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path.home() / rel, dest)
        self.hooks = self.home / HOOKS
        self.env = {"PATH": os.defpath, "HOME": str(self.home), "LANG": "C.UTF-8"}
        subprocess.run(
            ["git", "apply", str(Path(__file__).resolve().with_name("hooks.patch"))],
            cwd=self.home,
            env=self.env,
            check=True,
        )
        self.project = self.root / "project"
        self.project.mkdir()
        self.log = self.project / "docs/agent-log.jsonl"
        self.lib = runpy.run_path(str(self.hooks / "governance_lib.py"))
        subprocess.run(
            [sys.executable, str(self.hooks / "project-bootstrap.py"), "--no-git-root", "--json"],
            cwd=self.project,
            env=self.env,
            umask=0,
            check=True,
            capture_output=True,
        )

    def test_metadata(self) -> None:
        for result, status in (
            ({"isError": True}, "error"),
            ({"exit_code": 1}, "error"),
            ({"exit_code": "-3"}, "error"),
            ({"error": "SAMPLE_PRIVATE_TEXT"}, "error"),
            ({"exit_code": "0"}, "ok"),
        ):
            payload = {
                "turn_id": "turn-1",
                "tool_use_id": "call-1",
                "tool_name": "shell",
                "tool_input": {"command": "tool --password SAMPLE_PRIVATE_TEXT"},
                "tool_response": result,
            }
            subprocess.run(
                [sys.executable, str(self.hooks / "agent-log.py"), "--agent", "codex"],
                cwd=self.project,
                env=self.env,
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                check=True,
            )
            row = json.loads(self.log.read_text().splitlines()[-1])
            self.assertEqual(row["status"], status)
            self.assertEqual((row["turn_id"], row["tool_use_id"]), ("turn-1", "call-1"))
        self.assertNotIn("SAMPLE_PRIVATE_TEXT", self.log.read_text())
        for args in (
            {"command": "apply_patch <<EOF\nSAMPLE_PRIVATE_TEXT"},
            {"patch": "SAMPLE_PRIVATE_TEXT"},
            {"SAMPLE_PRIVATE_TEXT": 1},
            "SAMPLE_PRIVATE_TEXT",
        ):
            self.assertNotIn("SAMPLE_PRIVATE_TEXT", self.lib["summarize_args"](args))

    def test_rotation_and_concurrency(self) -> None:
        self.assertEqual(stat.S_IMODE(self.log.stat().st_mode), 0o600)
        self.log.chmod(0o644)
        self.lib["append_jsonl"].__globals__["_MAX_BYTES"] = self.log.stat().st_size + 1
        with ThreadPoolExecutor(max_workers=8) as pool:
            writes = list(
                pool.map(lambda n: self.lib["append_jsonl"](self.log, {"n": n}), range(12))
            )
        self.assertTrue(all(writes))
        for path in (self.log, self.log.with_suffix(".jsonl.1")):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        values = [json.loads(line)["n"] for line in self.log.read_text().splitlines()]
        self.assertEqual(sorted(values), list(range(12)))

    def test_lock_timeout_and_links(self) -> None:
        append = self.lib["append_jsonl"]
        with self.log.open("rb") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            start = time.monotonic()
            self.assertFalse(append(self.log, {"n": 1}))
            self.assertLess(time.monotonic() - start, 1)
        size = self.log.stat().st_size
        link = self.log.parent / "link"
        link.symlink_to(self.log)
        self.assertFalse(append(link, {"n": 2}))
        (self.log.parent / "hardlink").hardlink_to(self.log)
        self.assertFalse(append(self.log, {"n": 3}))
        self.assertEqual(size, self.log.stat().st_size)

    def test_resume(self) -> None:
        flags = runpy.run_path(str(self.home / REPORT))["filter_codex_global_flags"]
        for args, expected in (
            (["-sread-only"], ["-s", "read-only"]),
            (["-s", "read-only"], ["-s", "read-only"]),
            (["--sandbox=read-only"], ["--sandbox=read-only"]),
            (["-s=read-only"], ["-s", "read-only"]),
            ([], []),
            (["-s"], []),
        ):
            self.assertEqual(
                flags(["codex", *args, "--", "--full-auto", "-sworkspace-write"]), expected
            )


if __name__ == "__main__":
    unittest.main()
