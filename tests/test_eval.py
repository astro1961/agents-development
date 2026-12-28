"""Offline regression baseline. Run with make eval for per-task measurements."""

import os
import unittest
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.config import demo_profile, load_profile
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
    profile: str = "agent"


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
        3,
        1,
        "2",
        plan=(
            ToolCall("calculate", {"expression": "1+1"}),
            ToolCall("calculate", {"expression": "1+1"}),
            Answer("Итог: 2"),
        ),
    ),
    Case("умножение", "12 × 7", 2, 1, "84", profile="default"),
    Case("деление на ноль", "2/0", 2, 1, "Ошибка аргументов", profile="default"),
    Case(
        "повтор с исправлением",
        "Найди 3 × 7",
        3,
        2,
        "21",
        plan=(
            ToolCall("calculate", {"expression": "3 / 0"}),
            ToolCall("calculate", {"expression": "3*7"}),
        ),
    ),
    Case("отрицательные числа", "-15 - -8", 2, 1, "-7", profile="default"),
    Case("точность", "999999999+1", 2, 1, "1000000000", profile="default"),
    Case("поиск и ссылка", "/search продажи", 1, 1, URL, plan=(CITE,)),
    Case("исправление ссылки", "/search продажи", 2, 1, URL, plan=(Answer("См. [9]"), CITE)),
    Case(
        "ложные ссылки",
        "/search продажи",
        2,
        1,
        status="invalid_citations",
        plan=(Answer("См. [2]"), Answer("См. [1] https://example.org/fake")),
    ),
    Case("повтор поиска", "Рост продаж?", 3, 1, URL, plan=(SEARCH, SEARCH, CITE)),
    Case("тематическая заметка", "Когда отгрузка?", 2, 1, "в пятницу", plan=(NOTE,)),
    Case("загрузка навыка", "Сводка", 2, 1, "Сводка для директора", plan=(BRIEF,)),
    Case(
        "изоляция памяти",
        "Сравни",
        3,
        1,
        "запрещён",
        plan=(NOTE, SEARCH),
    ),
    Case(
        "изоляция веба",
        "/search сравни",
        2,
        1,
        "запрещён",
        plan=(NOTE,),
    ),
    Case(
        "частный адрес",
        "Проверь http://127.0.0.1/",
        2,
        1,
        "Ошибка безопасности",
        plan=(ToolCall("web_extract", {"source": "http://127.0.0.1/"}),),
    ),
    Case(
        "неизвестный инструмент",
        "Вызови недоступное действие",
        2,
        0,
        "не зарегистрирован",
        plan=(ToolCall("missing", {}),),
    ),
)


class Replay(DemoProvider):
    def __init__(self, case: Case) -> None:
        self.case = case
        self.plan = iter(case.plan)

    def _decide(self, request: Request) -> Answer | ToolCall:
        first_user = next((m.content for m in request.messages if m.role == "user"), "")
        if first_user == QUEUE:
            return Answer(queue_answer())
        if action := next(self.plan, None):
            return action
        if "Навык director-brief." in request.instructions:
            return Answer("Сводка для директора")
        return super()._decide(request)


def evaluate(case: Case) -> Result:
    profile = demo_profile() if case.profile == "default" else load_profile()
    with (
        TemporaryDirectory() as home,
        patch.dict(os.environ, AGENT_HOME=home),
        patch("agent.web._tavily", return_value=[REPORT]),
        open_session(profile) as session,
    ):
        if case.profile != "default":
            note = Path(home) / "profiles" / profile.profile_id / "memory" / "maya.md"
            note.write_text("Отгрузка заказа Маяк запланирована в пятницу.\n")
        return run_task(case.question, session, Replay(case))


def run_all() -> tuple[list[tuple[Case, Result, bool]], int]:
    results = []
    for case in CASES:
        result = evaluate(case)
        ok = (
            result.status == case.status
            and result.steps == case.steps
            and result.tool_calls == case.calls
            and (not case.contains or case.contains in (result.answer or ""))
        )
        results.append((case, result, ok))
    return results, sum(ok for _, _, ok in results)


class BaselineTests(unittest.TestCase):
    def test_baseline(self) -> None:
        results, passed = run_all()
        for case, result, ok in results:
            with self.subTest(case=case.name):
                self.assertTrue(ok, result)
        self.assertEqual(passed, len(CASES))


if __name__ == "__main__":
    with logging_session(json_mode=False, chat=True):
        results, passed = run_all()
        steps = sum(r.steps for _, r, _ in results)
        calls = sum(r.tool_calls for _, r, _ in results)
        ms = sum(r.duration_ms for _, r, _ in results)
        LOG.info("eval_finished", extra={"rows": passed, "steps": steps, "tool_calls": calls})
        print(f"{'Задача':<26} {'Статус':<20} Ш  И")
        for case, result, _ in results:
            print(f"{case.name:<26} {result.status:<20} {result.steps:<2} {result.tool_calls}")
        print(f"Пройдено {passed}/{len(CASES)} · шагов {steps} · вызовов {calls} · {ms} мс")
    if passed != len(CASES):
        raise SystemExit(1)
