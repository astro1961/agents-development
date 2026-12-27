"""Deterministic examples for testing the engine without API access."""

import operator
import re
from collections.abc import Mapping
from decimal import Decimal

from .marketplace.tools import REPORTS, local_query
from .providers import Answer, ModelResponse, Provider, Request
from .tools import InvalidArguments, Registry, Tool, ToolCall, ToolSpec

_EXPRESSION = re.compile(r"(-?[0-9]{1,9})\s*([+*/×-])\s*(-?[0-9]{1,9})")
_OPERATIONS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
_JOBS = (
    "Python-разработчик · Тестовая компания А · удалённо",
    "Go-разработчик · Тестовая компания Б · офис",
    "Аналитик данных · Тестовая компания В · Python, SQL · удалённо",
)


def calculate(args: Mapping[str, str], timeout: float) -> str:
    match = _EXPRESSION.fullmatch(args["expression"])
    if not match:
        raise InvalidArguments
    left, op, right = match.groups()
    if op == "/" and Decimal(right) == 0:
        raise InvalidArguments
    result: Decimal = _OPERATIONS[op.replace("×", "*")](Decimal(left), Decimal(right))
    return format(result, "f")


def search_demo_jobs(args: Mapping[str, str], timeout: float) -> str:
    query = args["query"].strip().casefold()
    matches = [job for job in _JOBS if query in job.casefold()]
    return "Учебные вакансии (вымышленные)\n" + ("\n".join(matches) or "Совпадений нет.")


def basic_tools() -> tuple[Tool, ...]:
    return (
        Tool(ToolSpec("calculate", "Одно арифметическое действие", ("expression",)), calculate),
        Tool(
            ToolSpec("search_demo_jobs", "Поиск по учебным вакансиям", ("query",)), search_demo_jobs
        ),
    )


def demo_registry(*extra: Tool) -> Registry:
    return Registry(*extra, *basic_tools())


class DemoProvider(Provider):
    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        decision = self._decide(request)
        return ModelResponse(
            decision, finish_reason="stop" if isinstance(decision, Answer) else "tool_calls"
        )

    def _decide(self, request: Request) -> Answer | ToolCall:
        if request.observations:
            return Answer(request.observations[-1].result)
        text = request.question.strip()
        if _EXPRESSION.fullmatch(text):
            return ToolCall("calculate", {"expression": text})
        search = re.fullmatch(r"вакансии\s+(.+)", text, re.IGNORECASE)
        if search:
            return ToolCall("search_demo_jobs", {"query": search[1]})
        if any(tool.name in REPORTS for tool in request.tools):
            return local_query(text)
        return Answer("Локальный деморежим. Примеры запросов — «12 * 7» и «вакансии Python».")
