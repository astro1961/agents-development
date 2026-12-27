import unittest

from agent.capabilities import DEMO_PROFILE
from agent.config import load_profile
from agent.nvidia import payload
from agent.providers import Request
from agent.runtime import open_session
from agent.tools import (
    Arguments,
    InvalidArguments,
    Parameter,
    Registry,
    Tool,
    ToolCall,
    ToolSpec,
)


class ParameterTests(unittest.TestCase):
    def test_one_schema_for_model_and_registry(self) -> None:
        spec = ToolSpec(
            "list",
            "Список",
            {
                "order": Parameter("enum", "Порядок", choices=("asc", "desc")),
                "count": Parameter("int"),
                "full": Parameter("bool", required=False),
            },
        )
        schema = payload(Request("", (), "q", (spec,), ()))["tools"][0]["function"]["parameters"]
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["required"], ["order", "count"])
        self.assertEqual(
            schema["properties"],
            {
                "order": {"type": "string", "enum": ["asc", "desc"], "description": "Порядок"},
                "count": {"type": "integer"},
                "full": {"type": "boolean"},
            },
        )
        registry = Registry(Tool(spec, lambda args, timeout: "ok"))

        def check(args: Arguments) -> None:
            registry.resolve(ToolCall("list", args), frozenset({"list"}))

        good: Arguments = {"order": "asc", "count": 0}
        check(good)
        check({**good, "full": False})
        invalid: list[Arguments] = [
            {"order": "asc"},
            {**good, "count": "1"},
            {**good, "count": True},
            {**good, "full": 1},
            {**good, "order": "other"},
            {**good, "extra": True},
        ]
        for args in invalid:
            with self.subTest(args=args), self.assertRaises(InvalidArguments):
                check(args)

    def test_schema_rejects_ambiguous_fields(self) -> None:
        with self.assertRaises(ValueError):
            Parameter("enum")
        with self.assertRaises(ValueError):
            Parameter("enum", choices=("a", "a"))
        with self.assertRaises(ValueError):
            Parameter("int", choices=("a",))
        with self.assertRaises(ValueError):
            ToolSpec("duplicate", "", ("arg", "arg"))

    def test_default_period_is_seven_days(self) -> None:
        with open_session(load_profile(DEMO_PROFILE)) as session:

            def report(args: Arguments) -> str:
                call = ToolCall("get_profit_summary", args)
                return session.resolve(call).execute(args, 1)

            self.assertEqual(report({"platform": "wb"}), report({"platform": "wb", "days": 7}))
            with self.assertRaises(InvalidArguments):
                report({"platform": "wb", "days": "7"})
