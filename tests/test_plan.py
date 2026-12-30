"""Tests for the session-local agent execution checklist (WorkPlan / plan_update)."""

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.capabilities import PlanCapability
from agent.config import load_profile
from agent.core import run_task
from agent.providers import Answer, Decision, ModelResponse, Request
from agent.runtime import open_session
from agent.tools import ActionError, ToolCall
from agent.ui.layout import _plan_rows
from agent.ui.state import CockpitState


class _StubProvider:
    def __init__(self, *decisions: Decision) -> None:
        self._decisions = list(decisions)

    def complete(self, request: Request, *, timeout: float) -> ModelResponse | Decision:
        return self._decisions.pop(0)


class PlanTests(unittest.TestCase):
    def setUp(self) -> None:
        base = Path(self.enterContext(TemporaryDirectory()))
        self.root = base / "work"
        self.root.mkdir()
        self.enterContext(
            patch.dict(
                os.environ,
                {"HOME": str(base), "AGENT_HOME": str(base / "state")},
                clear=True,
            )
        )
        self.profile = replace(load_profile(), workspace=self.root)

    def test_plan_update_json_markdown_limits_and_session_reset(self) -> None:
        with open_session(self.profile) as session:
            cap = session.capabilities.get("plan")
            self.assertIsInstance(cap, PlanCapability)
            assert isinstance(cap, PlanCapability)

            # 1. JSON array input runs without user confirmation even with confirm_tools set.
            steps_json = json.dumps(
                [
                    {"title": "Собрать статистику США", "status": "done"},
                    {"title": "Сравнить с РФ и Кореей", "status": "in_progress"},
                    {"title": "Построить график", "status": "pending"},
                ],
                ensure_ascii=False,
            )
            approve = Mock(return_value=False)
            res = run_task(
                "исследуй",
                session,
                _StubProvider(ToolCall("plan_update", {"steps": steps_json}), Answer("Готово.")),
                approve=approve,
            )
            self.assertEqual(res.status, "ok")
            approve.assert_not_called()
            self.assertEqual(
                cap.plan.items(),
                (
                    ("done", "Собрать статистику США"),
                    ("in_progress", "Сравнить с РФ и Кореей"),
                    ("pending", "Построить график"),
                ),
            )
            self.assertIn("1/3 выполнено", session.local("/plan") or "")

            # 2. Markdown checklist format works for weaker models too.
            md_steps = "[x] Шаг 1\n[*] Шаг 2\n[ ] Шаг 3\n[-] Пропущен\n"
            out = cap.plan.tool_update({"steps": md_steps}, 5.0)
            self.assertNotIsInstance(out, ActionError)
            self.assertEqual(
                [st for st, _ in cap.plan.items()],
                ["done", "in_progress", "pending", "skipped"],
            )

            # 3. Over-limit (>10) and malformed JSON return ActionError without corrupting state.
            too_many = "\n".join(f"[ ] Шаг {i}" for i in range(11))
            self.assertIsInstance(cap.plan.tool_update({"steps": too_many}, 5.0), ActionError)
            self.assertIsInstance(cap.plan.tool_update({"steps": "[{bad"}, 5.0), ActionError)
            self.assertEqual(len(cap.plan.items()), 4)

            # 4. /plan clear and /new clear session plan without touching personal /tasks.
            session.local("/task add Купить билеты")
            self.assertEqual(session.local("/plan clear"), "План работы очищен.")
            self.assertEqual(cap.plan.items(), ())

            cap.plan.tool_update({"steps": "[*] Рабочий шаг"}, 5.0)
            session.reset()
            self.assertEqual(cap.plan.items(), ())
            self.assertIn("Купить билеты", session.local("/tasks") or "")

    def test_malformed_updates_do_not_erase_or_forge_steps(self) -> None:
        with open_session(self.profile) as session:
            cap = session.capabilities.get("plan")
            assert isinstance(cap, PlanCapability)
            plan = cap.plan
            plan.tool_update({"steps": "[*] Продолжить"}, 1)
            original = plan.items()
            for raw in (
                "  ",
                "{}",
                '[{"title":true}]',
                '[""]',
                '["ok", " "]',
                json.dumps(["Строка\n[x] ложный шаг"]),
                '[{"title": ["ok"]}]',
            ):
                with self.subTest(raw=raw):
                    self.assertIsInstance(plan.tool_update({"steps": raw}, 1), ActionError)
                    self.assertEqual(plan.items(), original)

    def test_cockpit_inspector_updates_live_on_plan_update(self) -> None:
        with open_session(self.profile) as session:
            state = CockpitState(session, show_thinking=True)
            cap = session.capabilities.get("plan")
            assert isinstance(cap, PlanCapability)
            cap.plan.tool_update(
                {"steps": "[x] Собрать данные\n[*] Построить график\n[ ] Сохранить файл"}, 5.0
            )
            state.show_tool(ToolCall("plan_update", {"steps": "..."}), 1.0, False)
            self.assertEqual(len(state.inspector.plan), 3)
            rendered = "\n".join(
                "".join(v for _, v, *_ in row) for row in _plan_rows(state.inspector.plan, width=48)
            )
            self.assertIn("ПЛАН РАБОТЫ  (1/3)", rendered)
            self.assertIn("✓ Собрать данные", rendered)
            self.assertIn("● Построить график", rendered)
            self.assertIn("○ Сохранить файл", rendered)
