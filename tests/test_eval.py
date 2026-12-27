"""Offline regression baseline. Run with make eval for per-task measurements."""

import json
import os
import unittest
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.config import DEFAULT_PROFILE, load_profile
from agent.core import Result, run_task
from agent.demo import DemoProvider
from agent.observability import LOG, logging_session
from agent.providers import Answer, Request
from agent.runtime import open_session
from agent.tools import ToolCall

URL = "https://example.org/report"
REPORT = {"title": "Отчёт", "url": URL, "content": "Продажи выросли на 5%."}
SEARCH = ToolCall("web_search", {"query": "продажи"})
NOTE = ToolCall("memory_search", {"query": "маяк"})
BRIEF = ToolCall("skill_load", {"name": "director-brief"})
CITE = Answer("Рост на 5% [1].")


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    steps: int
    calls: int
    contains: str = ""
    status: str = "ok"
    plan: tuple[ToolCall | Answer, ...] = ()
    profile: str = "research"


QUEUE = (
    "В очереди пять человек. Анна перед Борисом, но после Виктора. "
    "Галина сразу после Бориса. Дмитрий первый. Виктор сразу после Дмитрия. Назови порядок."
)


def queue_answer() -> str:
    solutions = []
    for order in permutations(["Анна", "Борис", "Виктор", "Галина", "Дмитрий"]):
        position = order.index
        if (
            position("Виктор") < position("Анна") < position("Борис")
            and position("Галина") == position("Борис") + 1
            and position("Дмитрий") == 0
            and position("Виктор") == position("Дмитрий") + 1
        ):
            solutions.append(" → ".join(order))
    (answer,) = solutions
    return answer


CASES = (
    Case("очередь", QUEUE, 1, 0, "Дмитрий → Виктор → Анна → Борис → Галина", profile="default"),
    Case("поиск по навыку", "вакансии SQL", 2, 1, "Аналитик данных", profile="default"),
    Case("пустая выдача", "вакансии Rust", 2, 1, "Совпадений нет", profile="default"),
    Case("точное деление", "5/4", 2, 1, "1.25", profile="default"),
    Case(
        "защита от повтора",
        "посчитай",
        2,
        2,
        status="no_progress",
        plan=(
            ToolCall("calculate", {"expression": "1+1"}),
            ToolCall("calculate", {"expression": "1+1"}),
        ),
    ),
    Case("умножение", "12 × 7", 2, 1, "84", profile="default"),
    Case("деление на ноль", "2/0", 1, 0, status="invalid_arguments", profile="default"),
    Case(
        "повтор с исправлением",
        "Найди 3 × 7",
        3,
        1,
        "21",
        plan=(
            ToolCall("calculate", {"expression": "3 ** 7"}),
            ToolCall("calculate", {"expression": "3*7"}),
        ),
    ),
    Case("отрицательные числа", "-15 - -8", 2, 1, "-7", profile="default"),
    Case("точность", "999999999+1", 2, 1, "1000000000", profile="default"),
    Case("поиск и ссылка", "/search продажи", 1, 1, URL, plan=(CITE,)),
    Case("исправление ссылки", "/search продажи", 2, 1, URL, plan=(Answer("См. [9]"), CITE)),
    Case("повтор поиска", "Рост продаж?", 3, 1, URL, plan=(SEARCH, SEARCH, CITE)),
    Case(
        "ложные ссылки",
        "/search продажи",
        2,
        1,
        status="invalid_citations",
        plan=(Answer("См. [2]"), Answer("См. [7]")),
    ),
    Case("тематическая заметка", "Когда отгрузка?", 2, 1, "в пятницу", plan=(NOTE,)),
    Case("загрузка навыка", "Сводка", 2, 1, "Сводка для директора", plan=(BRIEF,)),
    Case("изоляция памяти", "Сравни", 2, 1, status="forbidden_tool", plan=(NOTE, SEARCH)),
    Case("изоляция веба", "/search сравни", 1, 1, status="forbidden_tool", plan=(NOTE,)),
    Case(
        "частный адрес",
        "Проверь http://127.0.0.1/",
        1,
        0,
        status="invalid_arguments",
        plan=(ToolCall("web_extract", {"source": "http://127.0.0.1/"}),),
    ),
    Case(
        "неизвестный инструмент",
        "Вызови недоступное действие",
        1,
        0,
        status="unknown_tool",
        plan=(ToolCall("missing", {}),),
    ),
)


class Replay(DemoProvider):
    def __init__(self, case: Case) -> None:
        self.case = case
        self.plan = iter(case.plan)

    def _decide(self, request: Request) -> Answer | ToolCall:
        if request.question == QUEUE:
            return Answer(queue_answer())
        prior = (
            json.loads(request.history[0].answer)
            if request.history and request.history[0].question == "Материалы для проверки"
            else None
        )
        if prior and not request.tools:
            return Answer(str(prior[0]))
        if action := next(self.plan, None):
            if (
                prior
                and self.case.status == "ok"
                and isinstance(action, ToolCall)
                and action.name in {"web_search", "web_extract"}
            ):
                return Answer(str(prior[0]))
            return action
        if "Навык director-brief." in request.instructions:
            return Answer("Сводка для директора")
        return super()._decide(request)


def evaluate(case: Case) -> Result:
    profile = load_profile(DEFAULT_PROFILE.with_name(case.profile + ".toml"))
    with (
        TemporaryDirectory() as home,
        patch.dict(os.environ, AGENT_HOME=home),
        patch("agent.web._tavily", return_value=[REPORT]),
        open_session(profile) as session,
    ):
        if NOTE in case.plan:
            notes = Path(home) / "profiles" / profile.profile_id / "memory"
            (notes / "orders.md").write_text("Маяк — отгрузка в пятницу", encoding="utf-8")
        return run_task(case.question, session, Replay(case))


class BaselineTests(unittest.TestCase):
    def test_baseline(self) -> None:
        passed = steps = calls = elapsed = 0
        for case in CASES:
            with self.subTest(case=case.name):
                result = evaluate(case)
                steps += result.steps
                calls += result.tool_calls
                elapsed += result.duration_ms
                if __name__ == "__main__":
                    print(
                        f"{case.name:<26} {result.status:<20} {result.steps}  {result.tool_calls}"
                    )
                self.assertEqual(result.status, case.status)
                self.assertEqual((result.steps, result.tool_calls), (case.steps, case.calls))
                if case.status == "ok":
                    self.assertIn(case.contains, result.answer or "")
                else:
                    self.assertIsNone(result.answer)
                passed += 1
        if __name__ == "__main__":
            print(
                f"Пройдено {passed}/{len(CASES)} · шагов {steps} · вызовов {calls} · {elapsed} мс"
            )
            LOG.info("eval_finished", extra={"rows": passed, "steps": steps, "tool_calls": calls})


if __name__ == "__main__":
    with logging_session(json_mode=False, chat=True):
        LOG.info("eval_started", extra={"rows": len(CASES)})
        print(f"{'Задача':<26} {'Статус':<20} Ш  И")
        unittest.main(verbosity=0)
