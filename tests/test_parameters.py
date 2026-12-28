import unittest

from agent.llm import payload
from agent.providers import Message, Request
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
        schema = payload(Request("", (Message("user", "q"),), (spec,)))["tools"][0]["function"][
            "parameters"
        ]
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

    def test_optional_integer_default_and_type(self) -> None:
        spec = ToolSpec("limit", "Лимит", {"count": Parameter("int", required=False)})
        registry = Registry(Tool(spec, lambda args, timeout: str(args.get("count", 7))))

        def invoke(args: Arguments) -> str:
            call = ToolCall("limit", args)
            return registry.resolve(call, frozenset({"limit"})).execute(args, 1)

        self.assertEqual(invoke({}), invoke({"count": 7}))
        self.assertEqual(invoke({"count": 0}), "0")
        with self.assertRaises(InvalidArguments):
            invoke({"count": "7"})

    def test_calculate_schema_describes_expression_format(self) -> None:
        from agent.demo import basic_tools

        calc = next(t.spec for t in basic_tools() if t.spec.name == "calculate")
        schema = calc.schema()["properties"]
        assert isinstance(schema, dict)
        self.assertIn("Арифметическое выражение", schema["expression"]["description"])
