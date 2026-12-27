"""Measured strategy selection, scoped caching and optional escalation."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .config import Profile
from .observability import LOG
from .probe import contains_term
from .storage import SECRET, read_md

if TYPE_CHECKING:
    from .study import Outcome, Study


def complexity(question: str) -> str:
    if len(question) > 2000:
        return "long"
    if (
        len(question) > 100
        or question.count("?") > 1
        or re.search(r"сравни|проверь|разбер|план ", question, re.I)
    ):
        return "compound"
    return "short"


def choose(path: Path, question: str, remaining: int) -> str:
    from .study import STRATEGIES

    data = json.loads(read_md(path, 4000000))
    group = complexity(question)
    ranked = []
    if not isinstance(data, dict) or not isinstance(data.get("results"), dict):
        raise ValueError("Expected a benchmark report")
    for name, summary in data["results"].items():
        if name not in STRATEGIES or name == "document" or not isinstance(summary, dict):
            continue
        runs = summary.get("runs")
        if not isinstance(runs, list):
            continue
        rows = [
            r
            for r in runs
            if isinstance(r, dict)
            and r.get("complexity") == group
            and type(r.get("passed")) is bool
            and type(r.get("steps")) is int
            and type(r.get("duration_ms")) is int
        ]
        if not rows or max(r["steps"] for r in rows) > remaining:
            continue
        score = -sum(r["passed"] for r in rows) / len(rows)
        steps = sum(r["steps"] for r in rows) / len(rows)
        latency = sum(r["duration_ms"] for r in rows) / len(rows)
        ranked.append((score, steps, latency, name))
    return min(ranked)[-1] if ranked else "direct"


@dataclass
class Router:
    study: "Study"
    require: tuple[str, ...] = ()
    stronger: Profile | None = None
    cache: bool = False
    _answers: dict[tuple[str, str], str] = field(default_factory=dict, init=False, repr=False)

    def run(self, question: str, strategy: str) -> "Outcome":
        from .study import Outcome, Study

        key = (strategy, question)
        if self.cache and key in self._answers:
            LOG.info("route_cache_hit")
            return Outcome("ok", self._answers[key], [], 0)

        def verified(text: str) -> bool:
            folded = text.casefold()
            return all(contains_term(folded, item.casefold()) for item in self.require)

        result = self.study.run(question, strategy, verify=verified if self.require else None)
        if (
            self.stronger
            and self.study.budget.steps
            and result.status
            in {"no_consensus", "verification_failed", "invalid_response", "output_limit"}
        ):
            LOG.info("route_escalated")
            fallback = Study([self.stronger], self.study.budget, executor=self.study.executor)
            other = fallback.run(question, "direct", verify=verified)
            result = Outcome(
                other.status,
                other.answer,
                result.stages + [(len(self.study.profiles), stage) for _, stage in other.stages],
                result.duration_ms + other.duration_ms,
                result.candidate_passed,
            )
        if (
            self.cache
            and result.answer
            and len(self._answers) < 32
            and not SECRET.search(question)
            and not SECRET.search(result.answer)
        ):
            self._answers[key] = result.answer
        return result
