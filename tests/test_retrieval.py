"""Compare offline retrieval strategies on the same questions with a fixed reader."""

import re
import unittest
from collections import Counter
from dataclasses import replace
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.config import demo_profile
from agent.core import run_task
from agent.observability import logging_session
from agent.providers import Answer, ModelResponse, Request
from agent.runtime import open_session
from agent.storage import isolated_home, profile_path, write_md
from agent.tools import ToolCall

NOTES = {
    "a": ("Маяк отгрузка заказа", "пятница"),
    "b": ("Маяк отгрузка образцов", "вторник"),
    "c": ("Полюс отгрузка заказа", "четверг"),
    "d": ("Полюс ответственный за доставку", "Елена"),
    "e": ("Маяк ответственный за доставку", "Игорь"),
    "f": ("Остаток лампы Берег", "42"),
}
QUESTIONS = {
    "Маяк отгрузка заказа": "a",
    "отгрузка образцов": "b",
    "заказа Полюс": "c",
    "доставку Полюс": "d",
    "ответствен Маяк": "e",
    "Берег остат": "f",
    "Маяк сроки образцов": "b",
    "сколько сейчас лампы Берег": "f",
    "Полюс отгрузка": "c",
    "день отправки партии на маяк": "a",
}


def vector(text: str) -> Counter[str]:
    return Counter(re.findall(r"\w+", text.casefold()))


def cosine(query: str, text: str) -> float:
    a, b = vector(query), vector(text)
    return sum(v * b[k] for k, v in a.items()) / (hypot(*a.values()) * hypot(*b.values()))


class Reader:
    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        if request.messages[-1].role != "tool":
            return ModelResponse(ToolCall("memory_search", {"query": request.messages[-1].content}))
        hit = request.messages[-1].content.split("\n\n")[0]
        return ModelResponse(Answer(hit.partition("\nЗначение = ")[2] or "нет"))


def measure() -> dict[str, int]:
    profile = replace(demo_profile(), toolsets=("memory",))
    scores = {"literal": 0, "fts_rag": 0, "cosine": 0}
    with TemporaryDirectory() as home, isolated_home(Path(home)), open_session(profile) as session:
        notes = profile_path(profile.profile_id) / "memory"
        for code, (title, value) in NOTES.items():
            write_md(notes / f"{code}.md", f"{title}\nЗначение = {value}")
        for query, code in QUESTIONS.items():
            expected = NOTES[code][1]
            literal = next(
                (v for title, v in NOTES.values() if query.casefold() in title.casefold()), ""
            )
            scores["literal"] += int(literal == expected)
            scores["fts_rag"] += int(run_task(query, session, Reader()).answer == expected)
            ranked = sorted((cosine(query, t), v) for t, v in NOTES.values())
            similarity, value = ranked[-1]
            scores["cosine"] += int(similarity > ranked[-2][0] and value == expected)
            session.reset()
    return scores


class RetrievalTests(unittest.TestCase):
    def test_offline_comparison(self) -> None:
        scores = measure()
        self.assertGreater(scores["fts_rag"], scores["literal"])
        self.assertGreater(scores["cosine"], scores["literal"])
        self.assertLess(scores["fts_rag"], len(QUESTIONS))


if __name__ == "__main__":
    with logging_session(json_mode=False, chat=True):
        for method, score in measure().items():
            print(f"{method:<12} {score}/{len(QUESTIONS)}")
