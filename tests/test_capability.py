import io
import unittest
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from unittest.mock import Mock, patch

from agent.capabilities import Capability
from agent.chat import chat_loop
from agent.config import Profile, load_profile
from agent.core import run_task
from agent.harness import Session
from agent.hooks import Hook, TaskContext
from agent.providers import Answer, Observation
from agent.runtime import open_session
from agent.tools import Tool, ToolCall, ToolSpec


class Uppercase(Hook):
    def after_tool(self, ctx: TaskContext, observation: Observation) -> str:
        return observation.result.upper()


class Unit(Capability):
    commands = {"/unit": "показать единицу"}
    unit = "шт."

    def tools(self) -> tuple[Tool, ...]:
        return (Tool(ToolSpec("unit", "Единица", ()), lambda args, timeout: self.unit),)

    def hooks(self) -> tuple[Hook, ...]:
        return (Uppercase(),)

    def local(self, session: Session, line: str) -> str | None:
        return self.unit if line == "/unit" else None

    def reset(self) -> None:
        self.unit = "кг"


class CapabilityTests(unittest.TestCase):
    def test_explicit_tool_list_loads_only_basic(self) -> None:
        profile = replace(load_profile(), tools=frozenset({"calculate"}))
        with open_session(profile) as session:
            self.assertEqual(set(session.capabilities), {"basic"})
            self.assertEqual([tool.name for tool in session.tools], ["calculate"])

    def test_extension_in_engine_and_chat(self) -> None:
        closed = Mock()

        def create(profile: Profile, stack: ExitStack) -> Capability:
            stack.callback(closed)
            return Unit()

        profile = replace(load_profile(), toolsets=("unit",))
        with open_session(profile, capabilities={"unit": create}) as session:
            provider = Mock()
            provider.complete.side_effect = [ToolCall("unit", {}), Answer("ok")]
            self.assertEqual(run_task("report", session, provider).status, "ok")
            self.assertEqual(provider.complete.call_args.args[0].observations[0].result, "ШТ.")
            out = io.StringIO()
            with (
                patch("sys.stdin", io.StringIO("/help\n/unit\n/new\n/unit\n/exit\n")),
                redirect_stdout(out),
            ):
                self.assertEqual(chat_loop(session, {}), 0)
            for expected in ("показать единицу", "шт.", "кг"):
                self.assertIn(expected, out.getvalue())
        closed.assert_called_once()

    def test_unselected_factory_never_runs_and_cannot_override(self) -> None:
        factory = Mock()
        with open_session(load_profile(), capabilities={"unit": factory}):
            factory.assert_not_called()
        with (
            self.assertRaises(ValueError),
            open_session(load_profile(), capabilities={"basic": factory}),
        ):
            pass
