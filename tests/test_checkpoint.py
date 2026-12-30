import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.config import load_profile
from agent.core import run_task
from agent.files import Workspace
from agent.guard import TaskEvents
from agent.harness import Session
from agent.providers import Answer, EmptyCompletion, ProviderFailure, ToolBatch
from agent.runtime import open_session
from agent.storage import MemoryErrorLocal
from agent.tasks import Tasks
from agent.tools import ToolCall


def bot(*replies: object) -> Mock:
    model = Mock()
    model.complete.side_effect = replies
    return model


APPEND = ToolCall("file_write", {"path": "log.txt", "mode": "append", "content": "marker\n"})
SECOND = ToolCall("file_write", {"path": "next.txt", "content": "next"})


class CheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = Path(self.enterContext(TemporaryDirectory()))
        self.root = tmp / "work"
        self.root.mkdir()
        self.home = tmp / "home"
        self.enterContext(patch.dict(os.environ, AGENT_HOME=str(self.home)))
        self.profile = replace(load_profile(), workspace=self.root, toolsets=("files", "tasks"))

    def chat(self, root: Path | None = None) -> Session:
        profile = replace(self.profile, workspace=root or self.root)
        return self.enterContext(open_session(profile, chat=True))

    def interrupted(self, session: Session) -> None:
        result = run_task(
            "запиши", session, bot(APPEND, ProviderFailure("timeout")), approve=lambda _: True
        )
        self.assertEqual(result.status, "timeout")
        self.assertEqual((self.root / "log.txt").read_text(), "marker\n")

    def test_empty_completion_after_verified_append_never_replays_the_write(self) -> None:
        session = self.chat()
        approve = Mock(return_value=True)
        model = bot(APPEND, EmptyCompletion({"total_tokens": 44}, 0), Answer("готово"))
        result = run_task("запиши", session, model, approve=approve)
        self.assertEqual((result.status, result.steps, result.tool_calls), ("ok", 3, 1))
        self.assertEqual(result.usage["total_tokens"], 44)
        self.assertEqual((self.root / "log.txt").read_text(), "marker\n")
        approve.assert_called_once()
        self.assertTrue(model.complete.call_args.args[0].final_only)
        self.assertIsNone(session.checkpoint)
        self.assertIn("готово", self.chat().local("/resume") or "")

    def test_storage_error_is_not_a_checkpoint_conflict(self) -> None:
        session = self.chat()
        with (
            patch.object(session, "request", side_effect=MemoryErrorLocal("private_marker")),
            self.assertLogs("agent") as logs,
        ):
            result = run_task("тест", session, bot())
        self.assertEqual(result.status, "memory_error")
        self.assertNotIn("checkpoint_conflict", str(logs.output))
        self.assertNotIn("private_marker", str(logs.output))

    def test_read_again_only_after_mutation_in_same_domain(self) -> None:
        path = self.root / "a.txt"
        path.write_text("old")
        read = ToolCall("file_read", {"path": path.name})
        edit = ToolCall("file_patch", {"path": path.name, "old_text": "old", "new_text": "changed"})
        listing = ToolCall("task_list", {})
        add = ToolCall("task_add", {"text": "сделать"})
        for before, change, after in ((read, edit, "changed"), (listing, add, "сделать")):
            session = self.chat()
            client = bot(ToolBatch((before, before, change, before)), Answer("готово"))
            result = run_task("проверь", session, client, approve=lambda _: True)
            self.assertEqual(result.tool_calls, 3)
            outputs = [m.content for m in session.transcript.messages if m.role == "tool"]
            self.assertIn("тем же результатом", outputs[1])
            self.assertNotIn(after, outputs[0])
            self.assertIn(after, outputs[-1])

    def test_significant_whitespace_distinguishes_writes(self) -> None:
        line = ToolCall("file_write", {"path": "log.txt", "mode": "append", "content": "line"})
        wrapped = ToolCall("file_write", {**line.arguments, "content": "\nline\n"})
        approve = Mock(return_value=True)
        result = run_task(
            "запиши",
            self.chat(),
            bot(ToolBatch((line, wrapped, line)), Answer("готово")),
            approve=approve,
        )
        self.assertEqual((result.tool_calls, approve.call_count), (2, 2))
        self.assertEqual((self.root / "log.txt").read_text(), "line\nline\n")

    def test_independent_patch_failure_survives_success_and_resume(self) -> None:
        path = self.root / "doc.txt"
        missing = ToolCall(
            "file_patch", {"path": path.name, "old_text": "missing", "new_text": "done"}
        )
        other = ToolCall("file_patch", {"path": path.name, "old_text": "old", "new_text": "new"})
        for calls in ((missing, other), (other, missing)):
            path.write_text("old")
            session = self.chat()
            result = run_task(
                "правки", session, bot(ToolBatch(calls), Answer("готово")), approve=lambda _: True
            )
            self.assertEqual(path.read_text(), "new")
            self.assertIn("file_patch doc.txt", result.answer or "")
            resumed = self.chat()
            resumed.local("/resume")
            self.assertIn("file_patch doc.txt", resumed.transcript.messages[-1].content)
        path.write_text("old")
        fix = ToolCall("file_patch", {"path": path.name, "old_text": "old", "new_text": "missing"})
        result = run_task(
            "исправь",
            self.chat(),
            bot(ToolBatch((missing, fix, missing)), Answer("готово")),
            approve=lambda _: True,
        )
        self.assertEqual(path.read_text(), "done")
        self.assertEqual(result.answer, "готово")

    def test_delete_checks_the_exact_preview_after_confirmation(self) -> None:
        session = self.chat()
        other = self.chat()
        session.local("/task add первый")
        call = ToolCall("task_delete", {"task_id": "T1"})

        def confirm(preview: ToolCall) -> bool:
            other.local("/task done T1")
            return True

        result = run_task("удали", session, bot(call, Answer("готово")), approve=confirm)
        self.assertIn("изменилась", result.answer or "")
        self.assertIn("первый", other.local("/tasks all") or "")
        approved = Mock(return_value=True)
        result = run_task("удали", session, bot(call, Answer("готово")), approve=approved)
        self.assertIn("первый", approved.call_args.args[0].approval_detail)
        self.assertEqual(result.answer, "готово")
        self.assertNotIn("первый", other.local("/tasks all") or "")

    def test_resume_verifies_before_retry_and_only_executes_missing_step(self) -> None:
        session = self.chat()
        approve = Mock(side_effect=[True, KeyboardInterrupt()])
        result = run_task("две записи", session, bot(ToolBatch((APPEND, SECOND))), approve=approve)
        self.assertEqual(result.status, "cancelled")
        assert session.archive
        path = session.archive.path / f"{session.archive.id}.md"
        self.assertTrue(path.is_file())
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("marker", path.read_text())
        fresh = self.chat()
        report = fresh.local("/resume") or ""
        self.assertIn("log.txt", report)
        self.assertIn("next.txt", report)
        self.assertFalse((self.root / "next.txt").exists())
        approve = Mock(return_value=True)
        duplicate = ToolCall("file_write", {**APPEND.arguments, "path": "./log.txt"})
        model = bot(ToolBatch((duplicate, SECOND)), Answer("готово"))
        result = run_task("продолжи", fresh, model, approve=approve)
        self.assertEqual((result.status, result.tool_calls), ("ok", 1))
        self.assertEqual(approve.call_count, 1)
        self.assertEqual(approve.call_args.args[0].arguments["path"], "next.txt")
        self.assertEqual((self.root / "log.txt").read_text(), "marker\n")
        self.assertEqual((self.root / "next.txt").read_text(), "next")
        self.assertIn("две записи", model.complete.call_args_list[0].args[0].messages[0].content)
        self.assertNotIn("Незавершено", path.read_text())
        self.assertIn("готово", self.chat().local("/resume") or "")

    def test_cancel_while_reporting_verified_write_keeps_its_status(self) -> None:
        session = self.chat()
        finish_plan = Mock()
        result = run_task(
            "две записи",
            session,
            bot(ToolBatch((APPEND, SECOND))),
            approve=lambda _: True,
            events=TaskEvents(
                on_tool_done=Mock(side_effect=KeyboardInterrupt()), on_plan_done=finish_plan
            ),
        )
        self.assertEqual(result.status, "cancelled")
        report = self.chat().local("/resume") or ""
        self.assertEqual(report.count("log.txt"), 1)
        self.assertIn("Не выполнено — file_write next.txt", report)
        finish_plan.assert_called_once_with(("done", "skipped"))
        self.assertFalse((self.root / "next.txt").exists())

    def test_interrupted_batch_reports_a_declined_write_separately(self) -> None:
        result = run_task(
            "две записи",
            self.chat(),
            bot(ToolBatch((APPEND, SECOND)), ProviderFailure("timeout")),
            approve=Mock(side_effect=[True, False]),
        )
        self.assertEqual(result.status, "timeout")
        report = self.chat().local("/resume") or ""
        self.assertIn("✓ file_write log.txt", report)
        self.assertIn("Не выполнено — file_write next.txt (отклонено", report)
        self.assertFalse((self.root / "next.txt").exists())

    def test_concurrent_change_after_publish_is_not_accepted_as_success(self) -> None:
        write = Workspace.file_write

        def overwrite(ws: Workspace, args: dict[str, str], timeout: float) -> str:
            result = write(ws, args, timeout)
            (ws.root / "log.txt").write_text("another writer")
            return result

        model = bot(ToolBatch((APPEND, SECOND)), Answer("ok"))
        with patch.object(Workspace, "file_write", overwrite):
            result = run_task("запиши", self.chat(), model, approve=lambda _: True)
        self.assertEqual(result.status, "recovery_conflict")
        self.assertEqual(model.complete.call_count, 1)
        self.assertFalse((self.root / "next.txt").exists())
        with self.assertRaisesRegex(MemoryErrorLocal, "без подтверждения"):
            self.chat().local("/resume")

    def test_malformed_checkpoint_does_not_replace_the_current_chat(self) -> None:
        session = self.chat()
        self.interrupted(session)
        assert session.archive
        path = session.archive.path / f"{session.archive.id}.md"
        path.write_text(path.read_text().replace("Незавершено 0 {", "Незавершено 0 ["))
        fresh = self.chat()
        fresh.transcript.add_pair("свой вопрос", "ответ")
        with self.assertRaisesRegex(MemoryErrorLocal, "Повреждена"):
            fresh.local("/resume")
        self.assertEqual(fresh.history_size, 1)
        self.assertIsNone(fresh.checkpoint)

    def test_forget_removes_only_the_relevant_checkpoint(self) -> None:
        session = self.chat()
        run_task("привет", session, bot(Answer("здравствуйте")))
        self.interrupted(session)
        run_task("Что случилось?", session, bot(Answer("Сбой")))
        session.forget_context("случилось")
        self.assertIsNotNone(session.checkpoint)
        fresh = self.chat()
        fresh.local("/resume")
        self.assertIsNotNone(fresh.checkpoint)
        fresh.forget_context("привет")
        self.assertIn("✓ file_write log.txt", self.chat().local("/resume") or "")
        run_task("другой вопрос", fresh, bot(Answer("ответ")))
        fresh.forget_context("запиши")
        self.assertIsNone(fresh.checkpoint)
        assert fresh.archive
        saved = (fresh.archive.path / f"{fresh.archive.id}.md").read_text()
        self.assertNotIn("log.txt", saved)
        self.assertNotIn("Незавершено", saved)

    def test_workspace_conflict_and_edit_leave_current_session_untouched(self) -> None:
        self.interrupted(self.chat())
        other = self.root.parent / "other"
        other.mkdir()
        (other / "log.txt").write_text("marker\n")
        wrong = self.chat(other)
        wrong.transcript.add_pair("свой вопрос", "свой ответ")
        with self.assertRaisesRegex(MemoryErrorLocal, "папк"):
            wrong.local("/resume")
        self.assertEqual(wrong.history_size, 1)
        fresh = self.chat()
        fresh.local("/resume")
        (self.root / "log.txt").write_text("edited")
        with self.assertRaises(MemoryErrorLocal):
            self.chat().local("/resume")
        model = bot(APPEND, Answer("ok"))
        result = run_task("продолжи", fresh, model, approve=lambda _: True)
        self.assertEqual(result.status, "recovery_conflict")
        model.complete.assert_not_called()
        self.assertEqual((self.root / "log.txt").read_text(), "edited")

    def test_private_retries_in_memory_only_and_reset_allows_a_new_write(self) -> None:
        session = self.chat()
        session.local("/private")
        self.interrupted(session)
        result = run_task("повтори", session, bot(APPEND, Answer("ok")), approve=lambda _: True)
        self.assertEqual(result.tool_calls, 0)
        self.assertEqual((self.root / "log.txt").read_text(), "marker\n")
        assert session.archive
        self.assertFalse(list(session.archive.path.iterdir()))
        session.reset()
        run_task("ещё", session, bot(APPEND, Answer("ok")), approve=lambda _: True)
        self.assertEqual((self.root / "log.txt").read_text(), "marker\nmarker\n")

    def test_process_exit_between_tool_and_answer(self) -> None:
        script = """
import os,sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from agent.config import load_profile
from agent.core import run_task
from agent.runtime import open_session
from agent.tools import ToolCall
def steps():
    yield ToolCall('file_write', {'path':'log.txt','mode':'append','content':'marker\\n'})
    os._exit(42)
provider = Mock()
provider.complete.side_effect = steps()
with open_session(replace(load_profile(), workspace=Path(sys.argv[1])),chat=True) as session:
    run_task('проверка',session,provider,approve=lambda _: True)
"""
        run = subprocess.run(
            [sys.executable, "-c", script, str(self.root)],
            env={"AGENT_HOME": str(self.home), "HOME": str(self.home), "LANG": "C.UTF-8"},
            timeout=10,
        )
        self.assertEqual(run.returncode, 42)
        fresh = self.chat()
        self.assertIn("log.txt", fresh.local("/resume") or "")
        result = run_task("дальше", fresh, bot(APPEND, Answer("ok")), approve=lambda _: True)
        self.assertEqual(result.tool_calls, 0)
        self.assertEqual((self.root / "log.txt").read_text(), "marker\n")

    def test_question_about_interruption_and_compact_keep_receipts(self) -> None:
        session = self.chat()
        self.interrupted(session)
        run_task("Что случилось?", session, bot(Answer("Сбой")))
        session.local("/compact")
        resumed = self.chat()
        report = resumed.local("/resume") or ""
        self.assertIn("Сбой", report)
        self.assertIn("✓ file_write log.txt", report)
        approve = Mock(return_value=True)
        result = run_task("продолжи", resumed, bot(APPEND, Answer("ok")), approve=approve)
        self.assertEqual(result.tool_calls, 0)
        approve.assert_not_called()
        self.assertEqual((self.root / "log.txt").read_text(), "marker\n")

    def test_table_decimal_lexemes_survive_interruption_and_json_spacing(self) -> None:
        def entry(amount: str, space: str = "") -> ToolCall:
            return ToolCall(
                "table_write",
                {"path": "s.csv", "data": '[{"sum":' + space + amount + "}]", "mode": "append"},
            )

        one, two = "999999999999999.99", "999999999999999.98"
        interrupted = run_task(
            "two amounts",
            self.chat(),
            bot(ToolBatch((entry(one), entry(two)))),
            approve=Mock(side_effect=[True, KeyboardInterrupt()]),
        )
        self.assertEqual(interrupted.status, "cancelled")
        fresh = self.chat()
        fresh.local("/resume")
        retry = run_task(
            "continue",
            fresh,
            bot(ToolBatch((entry(one, " "), entry(two))), Answer("ok")),
            approve=lambda _: True,
        )
        self.assertEqual((retry.status, retry.tool_calls), ("ok", 1))
        self.assertEqual((self.root / "s.csv").read_text(), f"sum\n{one}\n{two}\n")

    def test_table_append_and_patch_avoid_replay(self) -> None:
        (self.root / "a.md").write_text("one")
        table = ToolCall(
            "table_write",
            {
                "path": "data.csv",
                "mode": "append",
                "data": '[{"a": 1, "b": 2}]',
            },
        )
        edit = ToolCall("file_patch", {"path": "a.md", "old_text": "one", "new_text": "one!"})
        result = run_task(
            "правки",
            self.chat(),
            bot(ToolBatch((table, edit)), KeyboardInterrupt()),
            approve=lambda _: True,
        )
        self.assertEqual((result.status, result.tool_calls), ("cancelled", 2))
        fresh = self.chat()
        fresh.local("/resume")
        table_again = ToolCall(
            "table_write",
            {
                "path": "./data.csv",
                "mode": "append",
                "data": '[{"a":1,"b":2}]',
                "format": "csv",
            },
        )
        retry = run_task(
            "дальше",
            fresh,
            bot(ToolBatch((table_again, edit)), Answer("ok")),
            approve=lambda _: True,
        )
        self.assertEqual(retry.tool_calls, 0)
        self.assertEqual((self.root / "data.csv").read_text(), "a,b\n1,2\n")
        self.assertEqual((self.root / "a.md").read_text(), "one!")

    def test_task_with_error_words_is_still_a_successful_mutation(self) -> None:
        session = self.chat()
        session.local("/task add Проверьте ссылку")
        change = ToolCall("task_update", {"task_id": "T1", "text": "Страница не найдена"})
        run_task("обнови", session, bot(change, ProviderFailure("timeout")))
        reopened = self.chat()
        self.assertIn("✓ task_update", reopened.local("/resume") or "")
        result = run_task("повтори", reopened, bot(change, Answer("ok")))
        self.assertEqual(result.tool_calls, 0)

    def test_write_denied_if_checkpoint_cannot_be_saved(self) -> None:
        session = self.chat()
        with patch("agent.conversation.write_md", side_effect=OSError):
            result = run_task("пиши", session, bot(APPEND), approve=lambda _: True)
        self.assertEqual(result.status, "recovery_conflict")
        self.assertFalse((self.root / "log.txt").exists())

    def test_uncertain_write_blocks_replay(self) -> None:
        write = Workspace.file_write

        def interrupted_write(ws: Workspace, args: dict[str, str], timeout: float) -> str:
            write(ws, args, timeout)
            raise KeyboardInterrupt

        with patch.object(Workspace, "file_write", interrupted_write):
            session = self.chat()
            result = run_task("запиши", session, bot(APPEND), approve=lambda _: True)
        self.assertEqual(result.status, "cancelled")
        with self.assertRaisesRegex(MemoryErrorLocal, "без подтверждения"):
            self.chat().local("/resume")
        model = bot(APPEND, Answer("ok"))
        self.assertEqual(run_task("продолжи", session, model).status, "recovery_conflict")
        model.complete.assert_not_called()
        self.assertEqual((self.root / "log.txt").read_text(), "marker\n")

    def test_repeating_task_survives_claim_and_recovery_without_duplicate(self) -> None:
        session = self.chat()
        session.local("/task add отчёт @2000-01-31")
        session.local("/task repeat T1 monthly")
        session.local("/task remind T1 09:00")
        session.local("/task add вторая @2000-01-01")
        session.local("/task remind T2 00:00")
        change = ToolCall("task_update", {"task_id": "T1", "status": "done"})
        result = run_task("закрой", session, bot(change, ProviderFailure("timeout")))
        self.assertEqual((result.status, result.tool_calls), ("timeout", 1))
        tasks = Tasks(self.profile.profile_id)
        self.assertIn("T2", tasks.claim_reminders() or "")
        after = tasks.revision()
        fresh = self.chat()
        self.assertIn("✓ task_update T1", fresh.local("/resume") or "")
        retry = run_task("продолжи", fresh, bot(change, Answer("готово")))
        self.assertEqual((retry.status, retry.tool_calls), ("ok", 0))
        self.assertEqual(tasks.revision(), after)
        self.assertEqual(tasks.count_open(), (2, 3))

    def test_task_changes_use_the_last_confirmed_revision(self) -> None:
        calls = ToolBatch(
            (
                ToolCall("task_add", {"text": "скрытое название"}),
                ToolCall("task_update", {"task_id": "T1", "status": "done"}),
            )
        )
        session = self.chat()
        result = run_task("задачи", session, bot(calls, ProviderFailure("timeout")))
        self.assertEqual((result.status, result.tool_calls), ("timeout", 2))
        assert session.archive
        saved = (session.archive.path / f"{session.archive.id}.md").read_text()
        self.assertNotIn("скрытое название", saved)
        fresh = self.chat()
        report = fresh.local("/resume") or ""
        self.assertIn("✓ task_add T1", report)
        self.assertIn("✓ task_update T1", report)
        again = run_task("продолжи", fresh, bot(calls, ProviderFailure("timeout")))
        self.assertEqual(again.tool_calls, 0)
        fresh.local("/task reopen T1")
        with self.assertRaises(MemoryErrorLocal):
            self.chat().local("/resume")

    def test_stale_archive_and_symlink_cannot_authorize_writes(self) -> None:
        self.interrupted(self.chat())
        first, other = self.chat(), self.chat()
        first.local("/resume")
        other.local("/resume")
        run_task("готово", first, bot(Answer("ok")))
        stale = run_task("запиши", other, bot(SECOND, Answer("ok")), approve=lambda _: True)
        self.assertEqual(stale.status, "recovery_conflict")
        self.assertFalse((self.root / "next.txt").exists())
        log = self.root / "log.txt"
        log.write_text("")
        self.interrupted(self.chat())
        log.rename(self.root / "elsewhere.txt")
        log.symlink_to(self.root / "elsewhere.txt")
        with self.assertRaises(MemoryErrorLocal):
            self.chat().local("/resume")
