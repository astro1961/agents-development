import io
import json
import logging
import os
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.chat import _ChatView
from agent.cli import _tty_approve, main
from agent.config import load_profile
from agent.guard import Deny
from agent.observability import LOG_PATH, PrivateLog
from agent.providers import Answer
from agent.tools import ToolCall


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.enterContext(patch.dict(os.environ, {"AGENT_LOG_LEVEL": "debug"}))

    def invoke(self, *args: str, stdin: str = "") -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(out), patch("sys.stdin", io.StringIO(stdin)):
            code = main(args)
        return code, out.getvalue(), err.getvalue()

    def test_missing_task_reports_command_error(self) -> None:
        with patch.dict(os.environ, AGENT_HOME=str(Path.cwd() / "profile")):
            for action in ("done", "reopen", "del"):
                code, out, err = self.invoke("--json", "--model", "local", f"/task {action} T999")
                result = json.loads(out)
                self.assertEqual((code, result["status"], err), (1, "command_error", ""))
                self.assertIn("T999", result["answer"])

    def test_approval_reprompts_and_fails_closed(self) -> None:
        call = ToolCall("web_search", {"query": "topic"})
        for answers, expected in [
            (["дв", "да"], True),
            (["нет"], Deny),
            ([""], Deny),
            ([], False),
            (["дв", "n"], Deny),
        ]:
            view = _ChatView(Mock(), tty=False, cloud=True)
            with (
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
                patch("builtins.input", side_effect=[*answers, EOFError()]),
                patch("sys.stdin", io.StringIO("".join(a + "\n" for a in answers))),
            ):
                for result in (view.approve(call), _tty_approve(call)):
                    if expected is Deny:
                        self.assertIsInstance(result, Deny)
                    else:
                        self.assertIs(result, expected)
        with (
            redirect_stdout(io.StringIO()),
            patch("builtins.input", side_effect=["дв", KeyboardInterrupt()]),
            self.assertRaises(KeyboardInterrupt),
        ):
            view.approve(call)

    def test_json_cannot_claim_unapproved_write(self) -> None:
        with patch("agent.cli.provider_for") as factory:
            factory.return_value.complete.side_effect = [
                ToolCall("file_write", {"path": "unsaved.txt", "content": "data"}),
                Answer("Готово, файл сохранён"),
            ]
            code, out, err = self.invoke("--json", "--model", "local", "--workspace", ".", "запиши")
        result = json.loads(out)
        self.assertEqual(
            (code, err, result["status"], result["tool_calls"]), (1, "", "approval_required", 0)
        )
        self.assertIn("подтвержден", result["answer"])
        self.assertNotIn("Готово", result["answer"])
        self.assertFalse(Path("unsaved.txt").exists())

    def test_json_only_and_log_privacy(self) -> None:
        code, out, err = self.invoke("--json", stdin="вакансии synthetic_marker\n")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["status"], "ok")
        self.assertEqual(S_IMODE(LOG_PATH.stat().st_mode), 0o600)
        logs = LOG_PATH.read_text()
        self.assertNotIn("synthetic_marker", logs)
        self.assertNotIn("Совпадений", logs)
        records = [json.loads(line) for line in logs.splitlines()]
        self.assertEqual(len({record["run_id"] for record in records}), 1)
        events = [record["event"] for record in records]
        self.assertEqual(events.count("startup"), 1)
        self.assertEqual(events.count("provider_call"), 2)
        self.assertEqual(events.count("tool_call"), 1)
        self.assertEqual(events[-1], "shutdown")

    def test_console_streams_and_level(self) -> None:
        code, out, err = self.invoke("12*7")
        self.assertEqual((code, out), (0, "84\n"))
        self.assertIn("task_finished", err)
        self.assertNotIn("12*7", err)
        with patch.dict(os.environ, {"AGENT_LOG_LEVEL": "warn"}):
            self.assertEqual(self.invoke("12*7"), (0, "84\n", ""))
        with patch.dict(os.environ, {"AGENT_LOG_LEVEL": "invalid"}):
            code, out, err = self.invoke("--json", "12*7")
            self.assertEqual((code, json.loads(out)["status"], err), (1, "config_error", ""))

    def test_invalid_config_and_cli_flags_never_echo_user_input(self) -> None:
        path = Path("synthetic_marker.toml")
        path.write_text("bad = synthetic_marker", encoding="utf-8")
        for args, status in [
            (["--profile", str(path), "task"], "config_error"),
            (["--profile", "missing.toml", "task"], "config_error"),
            (["--synthetic_marker"], "usage_error"),
            ([" "], "empty_task"),
        ]:
            with self.subTest(args=args):
                code, out, err = self.invoke("--json", *args)
                self.assertEqual((code, json.loads(out)["status"], err), (1, status, ""))
                self.assertNotIn("synthetic_marker", out + LOG_PATH.read_text())

    def test_custom_profile_limits_and_permissions(self) -> None:
        profile = Path("custom.toml")
        profile.write_text('instructions = "test"\ntools = ["calculate"]\n[limits]\nmax_steps = 1')
        for task, status in [("1+1", "step_limit"), ("вакансии Go", "step_limit")]:
            code, out, _ = self.invoke("--profile", str(profile), "--json", task)
            self.assertEqual((code, json.loads(out)["status"]), (1, status))
        profile.write_text('instructions = "test"\ntools = []')
        code, out, _ = self.invoke("--profile", str(profile), "--json", "12*7")
        payload = json.loads(out)
        self.assertEqual((code, payload["tool_calls"]), (0, 0))
        self.assertIn("не зарегистрирован", payload["answer"])

    def test_invalid_profile_types_and_unknown_options(self) -> None:
        path = Path("config.toml")
        for fragment in [
            'tools = "calculate"',
            'tools = ["calculate", "calculate"]',
            "tools = []\n[limits]\nmax_steps = true",
            "tools = []\n[limits]\nmax_steps = 0",
            "tools = []\n[limits]\nmax_step = 2",
            "tools = []\nextra = 42",
            "",
        ]:
            path.write_text('instructions = "test"\n' + fragment)
            with self.assertRaises(ValueError):
                load_profile(path)

    def test_rotation_retains_private_modes(self) -> None:
        path = Path("rotation.jsonl")
        path.touch(mode=0o644)
        handler = PrivateLog(path, maxBytes=50, backupCount=2, encoding="utf-8")
        try:
            for _ in range(5):
                handler.emit(logging.LogRecord("test", logging.INFO, "", 0, "x" * 30, (), None))
        finally:
            handler.close()
        paths = list(Path.cwd().glob("rotation.jsonl*"))
        self.assertEqual(len(paths), 3)
        for file in paths:
            self.assertEqual(S_IMODE(file.stat().st_mode), 0o600)

    def test_symlink_in_place_of_log_cannot_redirect_writes(self) -> None:
        target = Path("unrelated").resolve()
        target.write_text("untouched")
        LOG_PATH.parent.mkdir()
        LOG_PATH.symlink_to(target)
        code, out, err = self.invoke("--json", "12*7")
        self.assertEqual((code, json.loads(out)["status"], err), (1, "log_error", ""))
        self.assertEqual(target.read_text(), "untouched")

    def test_log_failure_keeps_json_stream_clean(self) -> None:
        with patch.object(PrivateLog, "shouldRollover", side_effect=OSError("private")):
            code, out, err = self.invoke("--json", "12*7")
        self.assertEqual((code, json.loads(out)["status"], err), (1, "log_error", ""))
        self.assertNotIn("private", out)
        self.assertEqual(self.invoke("--json", "1+1")[0], 0)

    def test_unavailable_local_commands_never_reach_provider(self) -> None:
        with patch("agent.cli.provider_for") as provider:
            for command in (
                "/remember личная заметка",
                "/edit M1 текст",
                "/private",
                "/typo",
                "/search",
                "/search погода",
                "/delegate analyst 2*3",
                "запомни секретный факт",
                "запомни: ещё факт",
                "запомни\tсекретный факт",
                "запомни\nсекретный факт",
                "запомни\u00a0секретный факт",
            ):
                with self.subTest(command=command):
                    code, out, err = self.invoke("--json", command)
                    self.assertEqual(
                        (code, json.loads(out)["status"], err), (1, "command_error", "")
                    )
            provider.assert_not_called()
        no_mem = Path.cwd() / "nomem.toml"
        no_mem.write_text('instructions = "test"\ntools = ["calculate"]\n')
        chat_out = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO("запомни личное\n/remember личное\n/exit\n")),
            patch("agent.chat.run_task") as run_chat,
            redirect_stdout(chat_out),
        ):
            self.assertEqual(main(["chat", "--profile", str(no_mem)]), 0)
        run_chat.assert_not_called()
        self.assertIn("Память отключена", chat_out.getvalue())
        self.assertIn("Команда недоступна", chat_out.getvalue())

    def test_allowed_task_commands_pass_through_to_provider(self) -> None:
        from agent.providers import Answer

        web_profile = Path.cwd() / "web.toml"
        web_profile.write_text('instructions = "test"\ntoolsets = ["web"]\ntools = []\n')
        fake_llm = patch(
            "agent.cli.provider_for",
            return_value=type(
                "P", (), {"complete": lambda self, req, timeout: Answer("Факт [1].")}
            )(),
        )
        hit = [{"title": "Doc", "url": "https://docs.example.org/a", "content": "Fact"}]
        with (
            patch.dict(os.environ, {"AGENT_HOME": str(Path.cwd() / "home")}),
            patch("agent.web._tavily", return_value=hit),
            fake_llm,
        ):
            code, out, _ = self.invoke(
                "--json", "--profile", str(web_profile), "/search python docs"
            )
        self.assertEqual((code, json.loads(out)["status"]), (0, "ok"))
        self.assertIn("docs.example.org", json.loads(out)["answer"])

    def test_terminal_output_strips_control_chars_while_json_preserves(self) -> None:
        dirty = "ok\r\x1b[31mred"
        with patch("agent.cli.run_task") as mocked:
            from agent.core import Result

            mocked.return_value = Result("ok", dirty, 1, 0, 0)
            code, out, _ = self.invoke("1+1")
            self.assertEqual((code, out), (0, "ok[31mred\n"))
            code_j, out_j, _ = self.invoke("--json", "1+1")
            self.assertEqual((code_j, json.loads(out_j)["answer"]), (0, dirty))
        from agent.observability import safe

        self.assertEqual(safe("100\u00a0000"), "100 000")
        self.assertEqual(safe("345\u202f383"), "345 383")
        self.assertEqual(safe("a\u2009b\u202ec"), "a bc")

    def test_chat_json_rejected_and_stdin_bounded(self) -> None:
        with patch("agent.cli.provider_for") as provider:
            code, out, err = self.invoke("chat", "--json")
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertTrue(err.strip())
            provider.assert_not_called()
        profile = Path.cwd() / "tiny.toml"
        profile.write_text('instructions = "x"\ntools = []\n[limits]\ncontext_chars = 16\n')
        code, out, _ = self.invoke("--profile", str(profile), "--json", stdin="a" * 100 + "\n")
        self.assertEqual((code, json.loads(out)["status"]), (1, "context_limit"))

    def test_tty_auto_chat_and_custom_log_path(self) -> None:
        custom_log = Path.cwd() / "state" / "logs" / "smith.jsonl"
        with patch.dict(os.environ, {"AGENT_LOG_PATH": str(custom_log)}):
            code, out, _ = self.invoke("--json", "12*7")
            self.assertEqual((code, json.loads(out)["answer"]), (0, "84"))
            self.assertTrue(custom_log.exists())
            self.assertEqual(S_IMODE(custom_log.stat().st_mode), 0o600)
            self.assertFalse(LOG_PATH.exists())

        # Relative AGENT_LOG_PATH must be refused.
        with patch.dict(os.environ, {"AGENT_LOG_PATH": "relative.jsonl"}):
            code, out, _ = self.invoke("--json", "12*7")
            self.assertEqual((code, json.loads(out)["status"]), (1, "log_error"))

        # Interactive TTY with no positional task routes directly to chat_main.
        fake_in = io.StringIO()
        fake_out = io.StringIO()
        with (
            patch("sys.stdin", fake_in),
            patch("sys.stdout", fake_out),
            patch.object(fake_in, "isatty", return_value=True),
            patch.object(fake_out, "isatty", return_value=True),
            patch("agent.chat.chat_main", return_value=0) as mocked_chat,
        ):
            self.assertEqual(main([]), 0)
            self.assertEqual(main(["--model", "alibaba"]), 0)
            self.assertEqual(mocked_chat.call_count, 2)
            self.assertEqual(mocked_chat.call_args_list[0].args[0], ())
            self.assertEqual(mocked_chat.call_args_list[1].args[0], ["--model", "alibaba"])
