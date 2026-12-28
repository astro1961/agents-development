"""Regression tests for fixes from the 2026-12-28 external architecture & bug review."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from agent.config import DEFAULT_PROFILE, Limits, Profile, load_profile
from agent.core import run_task
from agent.files import Workspace
from agent.harness import Session
from agent.hooks import AskUser, Cached, Deny, TaskContext
from agent.policies import FilesHook, PolicyGate, WebPolicy
from agent.providers import Answer, ModelResponse, Observation, ProviderFailure
from agent.runtime import open_session
from agent.storage import isolated_home
from agent.tools import Registry, Tool, ToolCall, ToolSpec
from agent.web import Web


def _stub(*decisions: object) -> Mock:
    client = Mock()
    client.complete.side_effect = [
        d if isinstance(d, Exception) else ModelResponse(d)  # type: ignore[arg-type]
        for d in decisions
    ]
    return client


def _agent_profile(work: Path) -> Profile:
    return replace(load_profile(DEFAULT_PROFILE), workspace=work)


class Step1CoreAndPolicyTests(unittest.TestCase):
    def test_file_patch_allows_empty_new_text_for_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            work = root / "work"
            work.mkdir()
            (work / "note.md").write_text("alpha\nremove me\nbeta\n", encoding="utf-8")
            with isolated_home(home), open_session(_agent_profile(work)) as session:
                llm = _stub(
                    ToolCall(
                        "file_patch",
                        {"path": "note.md", "old_text": "remove me\n", "new_text": ""},
                    ),
                    Answer("Строка удалена."),
                )
                res = run_task("Удали строку remove me", session, llm, approve=lambda _c: True)
            self.assertEqual(res.status, "ok")
            self.assertEqual((work / "note.md").read_text(encoding="utf-8"), "alpha\nbeta\n")

    def test_web_policy_includes_declined_write_in_synthesis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            work = root / "work"
            work.mkdir()
            hit = [
                {"url": "https://docs.example.org/py", "title": "Docs", "content": "Python 3.13"}
            ]
            with (
                isolated_home(home),
                patch("agent.web._tavily", return_value=hit),
                open_session(_agent_profile(work)) as session,
            ):
                llm = _stub(
                    ToolCall("web_search", {"query": "Python 3.13"}),
                    ToolCall(
                        "file_write", {"path": "out.txt", "content": "hello", "mode": "create"}
                    ),
                    Answer("Ответ без сносок."),
                    Answer("Запись отклонена пользователем [1]."),
                )
                res = run_task(
                    "Найди и запиши",
                    session,
                    llm,
                    approve=lambda _c: Deny("Пользователь отклонил действие.", terminal=False),
                )
            self.assertEqual(res.status, "ok")
            final_req = llm.complete.call_args_list[-1].args[0]
            self.assertTrue(final_req.final_only)
            self.assertIn("file_write", final_req.question)
            self.assertIn("error_or_declined", final_req.question)
            self.assertFalse((work / "out.txt").exists())

    def test_web_policy_degrades_gracefully_without_fabricated_refs(self) -> None:
        web = Web(4000)
        policy = WebPolicy(web, Limits())
        hit = [{"url": "https://docs.example.org/a", "title": "Alpha", "content": "Fact A"}]
        with patch("agent.web._tavily", return_value=hit):
            web.search({"query": "alpha"}, 5.0)
        ctx = TaskContext("вопрос")
        # First reply without [1] triggers one citation retry.
        self.assertIsNone(policy.after_model(ctx, Answer("Ответ без сносок."), last=False))
        self.assertIn("citation_retry", ctx.flags)
        # Second reply still without [1], no fabricated refs -> graceful degradation with sources.
        degraded = policy.after_model(ctx, Answer("Ответ без сносок."), last=False)
        self.assertIsInstance(degraded, Answer)
        assert isinstance(degraded, Answer)
        self.assertIn("Примечание:", degraded.text)
        self.assertIn("https://docs.example.org/a", degraded.text)
        # Fabricated citation ID [7] or raw URL still fails strictly!
        with self.assertRaises(ProviderFailure):
            policy.after_model(ctx, Answer("Ответ [7]."), last=True)
        with self.assertRaises(ProviderFailure):
            policy.after_model(ctx, Answer("См. https://fake.example.org"), last=True)

    def test_policy_gate_fail_closed_on_unknown_tool_and_metadata_taint(self) -> None:
        read_spec = ToolSpec(
            "custom_read",
            "Read",
            ("p",),
            reads_private=True,
            untrusted_output=True,
            domain="files",
        )
        send_spec = ToolSpec("custom_send", "Send", ("q",), sends_external=True, domain="web")
        gate = PolicyGate((read_spec, send_spec))
        ctx = TaskContext("test", step=1)
        # Unknown tool defaults to fail-closed AskUser.
        self.assertIsInstance(gate.before_tool(ctx, ToolCall("mystery_tool", {})), AskUser)
        # Reading a private tool marks context private -> subsequent external send requires AskUser.
        gate.after_tool(ctx, Observation(ToolCall("custom_read", {"p": "a"}), "secret-free", None))
        self.assertIn("private_context", ctx.flags)
        self.assertIsInstance(gate.before_tool(ctx, ToolCall("custom_send", {"q": "hi"})), AskUser)

    def test_tool_limit_graceful_synthesis_when_observations_exist(self) -> None:
        reader = Mock(return_value="fact=42")
        tool = Tool(ToolSpec("lookup", "Lookup", ("q",)), reader)
        profile = Profile("test", frozenset({"lookup"}), Limits(max_steps=4, max_tool_calls=1))
        session = Session(profile, Registry(tool))
        llm = _stub(
            ToolCall("lookup", {"q": "a"}),
            ToolCall("lookup", {"q": "b"}),
            Answer("По уже полученным данным: fact=42."),
        )
        res = run_task("найди", session, llm)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.tool_calls, 1)
        self.assertIn("fact=42", res.answer or "")
        self.assertTrue(llm.complete.call_args_list[-1].args[0].final_only)

    def test_partial_mutation_recorded_in_history_on_task_failure(self) -> None:
        writer = Mock(return_value="written")
        w_tool = Tool(ToolSpec("file_write", "Write", ("path",), mutating=True), writer)
        profile = Profile("test", frozenset({"file_write"}), Limits(max_steps=3, max_tool_calls=2))
        session = Session(profile, Registry(w_tool))
        # Step 1 writes a.txt, step 2 tries invalid tool -> task fails with unknown_tool.
        llm = _stub(
            ToolCall("file_write", {"path": "a.txt"}),
            ToolCall("nonexistent", {}),
        )
        res = run_task("запиши a.txt", session, llm)
        self.assertEqual(res.status, "unknown_tool")
        self.assertEqual(session.history_size, 1)
        last_turn = session.request("next").history[-1]
        self.assertIn("a.txt", last_turn.answer)
        self.assertIn("unknown_tool", last_turn.answer)

    def test_mutating_invalid_arguments_repaired_or_surfaced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            work = root / "work"
            work.mkdir()
            with isolated_home(home), open_session(_agent_profile(work)) as session:
                # Model tries file_write with bad mode, gets retry hint, then claims "Готово"!
                llm = _stub(
                    ToolCall("file_write", {"path": "x.txt", "content": "hi", "mode": "bad"}),
                    Answer("Готово."),
                )
                res = run_task("Запиши x.txt", session, llm, approve=lambda _c: True)
            self.assertEqual(res.status, "ok")
            self.assertIn("Невыполненные изменения:", res.answer or "")
            self.assertIn("x.txt", res.answer or "")

    def test_duplicate_file_read_returns_cached_hint_once_then_no_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            work = root / "work"
            work.mkdir()
            (work / "a.txt").write_text("hello\n", encoding="utf-8")
            ws = Workspace(work, 4000)
            hook = FilesHook(ws)

            call = ToolCall("file_read", {"path": "a.txt"})
            ctx = TaskContext("read", observations=(Observation(call, "hello", None),))
            verdict = hook.before_tool(ctx, call)
            self.assertIsInstance(verdict, Cached)

            # End-to-end: 2nd read gets cached hint and model answers ok; 3rd read hits no_progress.
            with isolated_home(home), open_session(_agent_profile(work)) as session:
                llm_ok = _stub(call, call, Answer("Прочитано: hello."))
                res_ok = run_task("прочитай", session, llm_ok)
                self.assertEqual(res_ok.status, "ok")
                llm_loop = _stub(call, call, call, Answer("никогда"))
                res_loop = run_task("прочитай ещё", session, llm_loop)
                self.assertEqual(res_loop.status, "no_progress")


if __name__ == "__main__":
    unittest.main()
